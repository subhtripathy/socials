"""
Usage:

python aa00_always_labeling.py \
  --labels_table_name select * from P_Consight_T.helphub_summaries_mki where etl_insert > '2025-10-22' \
  --clusters_table_name P_Consight_T.alwayson_clusters_mki \
  --save_folder /mnt/gcx-cscience/alwayson/backups/ \
  --env prod \
  --krylov_labels mki_prod_15rps \
  --limiter_max_rate 15
"""

from pathlib import Path
from collections import defaultdict, Counter
import datetime as dt
import logging
import asyncio
import pyodbc
import torch
import pykrylov as krylov
from tqdm import tqdm
from pychomsky.chchat import AzureOpenAIChatWrapper
from sentence_transformers import SentenceTransformer
from aiolimiter import AsyncLimiter
from utils import (
    PYODBC_KWARGS_BATCH_ACC,
    throttled_invoke,
    sample_dict,
    find_closest_label,
    save_json
)
from prompts import transcript_label_parser, LABELLING_PROMPT_V2


logger = logging.getLogger(__name__)

def sql_get_unlabelled_transcripts():
    return f"""
    SELECT response_id as contact_id, contact_reason as summary_value
    FROM P_Consight_T.alwayson_summaries_mki
    where 1=1
    and response_id not in (select distinct responseid from P_Consight_T.alwayson_labeled_mki)
    --LIMIT 100
    """

def sql_get_cluster_summaries(clusters_table_name: str):
    return f"""
    SELECT cluster_name, 'all' as cluster
    FROM {clusters_table_name}
    """

def get_rows_from_dw(sql: str, chunksize: int) -> tuple[list[tuple], list[str]]:
    all_rows = list()
    with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchmany(chunksize)
        while rows:
            logger.info(f"Got {len(rows)} rows...")
            all_rows.extend(rows)
            rows = cursor.fetchmany(chunksize)
    return all_rows, columns


def prep_labels_for_dw(
    labelling_results,
    contact_id_2_clustering_id,
    clustering_id_2_cluster_names,
    cluster_name_2_cluster,
    report_low_score = True,
    report_low_score_threshold = 0.7,
    other_label = "Other"
) -> list[dict]:
    now = dt.datetime.now().isoformat()
    labelling_results_matched = list()
    print(labelling_results)
    for contact_id, label_raw in labelling_results.items():
        clustering_id = contact_id_2_clustering_id[contact_id]
        cluster_names = clustering_id_2_cluster_names[clustering_id]
        if label_raw not in cluster_names:
            _, label_closest, score = find_closest_label([label_raw], cluster_names + [other_label])[0]
            
            if report_low_score and score < report_low_score_threshold:
                logger.warning(f"Low matching score {round(score, 3)} for: {label_raw} -> {label_closest}")

            # if (clustering_id, label_closest) not in cluster_name_2_cluster:
            #     logger.warning(f"No cluster corresponding to pair ({clustering_id}, {label_closest})")
            #     continue
            
            # cluster = cluster_name_2_cluster[(clustering_id, label_closest)]
            labelling_results_matched.append({
                "contact_id": contact_id,
            #    "cluster": cluster,
                "label_raw": label_raw,
                "label_closest": label_closest,
                "score": score,
                "etl_insert": now,
            })
        else:
            cluster = cluster_name_2_cluster[(clustering_id, label_raw)]
            labelling_results_matched.append({
                "contact_id": contact_id,
                "cluster": cluster,
                "label_raw": label_raw,
                "label_closest": label_raw,
                "score": 1.0,
                "etl_insert": now,
            })
    return labelling_results_matched

    
def insert_rows_to_dw(
    labels,
    labels_table_name,
    batch_sz = 10_000
) -> None:
    def escape_sql_string(s):
        return str(s).replace("'", "''")

    sql_prefix = f"""
    INSERT INTO {labels_table_name}
    (responseid, label_raw, label_closest, score, etl_insert)
    VALUES
    """

    rows = []
    logger.info(f"Starting DW insert to table {labels_table_name}...")
    with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:
        batched_sql_statements = []
        
        for label in labels:
            responseid = label["contact_id"]
            label_raw = escape_sql_string(label["label_raw"])
            label_closest = escape_sql_string(label["label_closest"])
            score = label["score"]
            etl_insert = label["etl_insert"]
        
            row = f"('{responseid}', '{label_raw}', '{label_closest}', '{score}', '{etl_insert}')"
            rows.append(row)
        
            if len(rows) >= batch_sz:
                sql = sql_prefix + ",\n".join(rows)
                batched_sql_statements.append(sql)
                rows.clear()
    
        if rows:
            sql = sql_prefix + ",\n".join(rows)
            batched_sql_statements.append(sql)
        
        for i, sql in enumerate(tqdm(batched_sql_statements, desc="Executing batches", unit="batch")):
            with conn.cursor() as cursor:
                cursor.execute(sql)
            logger.info(f"Executed batch {i + 1}/{len(batched_sql_statements)} with {sql.count('),') + 1} rows.")
    logger.info("Finished DW insert.")


async def etl_task(
    labels_table_name: str,
    clusters_table_name: str,
    save_folder: str,
    env: str,
    model_name_sandbox: str,
    model_name_prod: str,
    chgw_endpoint: str,
    temperature: str,
    max_tokens: str,
    limiter_max_rate: str,
    stop_after_attempt: str,
    chunksize: str,
    record_exc: str,
    log_samples: str,
):
    save_folder = Path(save_folder)
    temperature = float(temperature)
    max_tokens = int(max_tokens)
    limiter_max_rate = int(limiter_max_rate)
    stop_after_attempt = int(stop_after_attempt)
    chunksize = int(chunksize)
    record_exc = True if record_exc == "True" else False
    log_samples = int(log_samples)
    
    if env == "sandbox":
        model_args = {"model_name": model_name_sandbox}
    elif env == "prod":
        model_args = {"model_name": model_name_prod, "chgw_endpoint": chgw_endpoint}
    else:
        raise ValueError(f"Unknown option for `env`: {env}")

    ############################################
    # GET THE UNLABELLED TRANSCRIPTS FROM THE DW
    ############################################
    logger.info("Getting the unlabelled transcripts from the DW...")
    sql = sql_get_unlabelled_transcripts()
    res_unlabelled, _ = get_rows_from_dw(sql, chunksize)
    logger.info(f"Done, got {len(res_unlabelled)} rows.")
    clustering_id = 'all'
    # cluster = 'all'
    summary_key = 'contact_reason'
    contact_id_2_clustering_id = dict()
    summaries = defaultdict(dict)
    for contact_id, summary_value in res_unlabelled:
        contact_id_2_clustering_id[contact_id] = clustering_id
        summaries[contact_id][summary_key] = summary_value
    #######################################
    # GET THE CLUSTER SUMMARIES FROM THE DW
    #######################################
    logger.info("Getting the cluster summaries from the DW...")
    sql = sql_get_cluster_summaries(clusters_table_name=clusters_table_name)
    res_cluster_summaries, _ = get_rows_from_dw(sql, chunksize)
    logger.info(f"Done, got {len(res_cluster_summaries)} rows.")
    
    clustering_id_2_cluster_names = defaultdict(list)
    cluster_name_2_cluster = defaultdict()
    for cluster_name, cluster in res_cluster_summaries:
        clustering_id_2_cluster_names[clustering_id].append(cluster_name)
        cluster_name_2_cluster[(clustering_id, cluster_name)] = cluster

    ##########################
    # LOAD THE EMBEDDING MODEL
    ##########################
    device = torch.device("cuda")
    sent_transformer_model = SentenceTransformer(
        "all-mpnet-base-v2",
        cache_folder="/mnt/gcx-cscience/models/",
        device=device,
        local_files_only=True
    )
    
    ########################################
    # PREPARE THE CLUSTER LABELS FOR THE LLM
    ########################################
    logger.info("Embedding the labels...")
    cluster_id_2_cluster_names_emb = dict()
    for clustering_id, names in tqdm(clustering_id_2_cluster_names.items()):
        cluster_id_2_cluster_names_emb[clustering_id] = sent_transformer_model.encode(names)
    logger.info("Done.")

    #########################
    # PREPARE THE PROMPT DATA
    #########################
    logger.info("Preparing prompts...")
    input_for_llm = dict()
    cluster_counts = Counter()
    for contact_id in tqdm(summaries):
        if None in summaries[contact_id].values() or "contact_reason" not in summaries[contact_id].keys():
            continue
        if summaries[contact_id]["contact_reason"].lower().startswith("unable to summarise"):
            continue

        contact_reason = summaries[contact_id]["contact_reason"]
        clustering_id = contact_id_2_clustering_id[contact_id]
        cluster_counts[clustering_id] += 1

        cluster_names = clustering_id_2_cluster_names[clustering_id]
        #cluster_names = res_cluster_summaries.tolist()
        cluster_names_emb = cluster_id_2_cluster_names_emb[clustering_id]

        print('cluster_names', cluster_names)
        print('cluster_names_emb', cluster_names_emb)
        
        contact_reason_embedded = sent_transformer_model.encode(contact_reason, show_progress_bar=False)
        similarity_scores = sent_transformer_model.similarity(contact_reason_embedded, cluster_names_emb)[0]
        scores, indices = torch.topk(similarity_scores, k=10)
        relevant_labels = [cluster_names[idx] for idx in indices]
        
        input_for_llm[contact_id] = {
            "contact_reason": contact_reason,
            "label_choices": "\n".join(relevant_labels)
        }


    for clustering_id, count in cluster_counts.items():
        logger.info(f"Cluster {clustering_id} has {count} contact ids.")
    
    ###########################################
    # CREATE THE MODEL WRAPPER, CHAIN + LIMITER
    ###########################################
    logger.info("Creating model + chain + limiter...")
    model = AzureOpenAIChatWrapper(
        **model_args, temperature=temperature, max_tokens=max_tokens
    )
    chain_labelling = LABELLING_PROMPT_V2 | model.with_retry(
        retry_if_exception_type=(ValueError,),
        wait_exponential_jitter=True,
        stop_after_attempt=stop_after_attempt,
    ) | transcript_label_parser
    limiter = AsyncLimiter(max_rate=limiter_max_rate, time_period=1)

    ###################
    # RUN THE INFERENCE
    ###################
    logger.info("Starting invoke to LLM...")
    labelling_results = await throttled_invoke(chain_labelling, limiter, input_for_llm)
    labelling_results = {
        contact_id: v["label"]
        for contact_id, v in labelling_results.items()
    }

    ##############################
    # PREP DATA FOR INSERT INTO DW
    ##############################
    logger.info("Preparing the data for insert to DW...")
    labelling_results_matched = prep_labels_for_dw(
        labelling_results,
        contact_id_2_clustering_id,
        clustering_id_2_cluster_names,
        cluster_name_2_cluster
    )
    for dat in labelling_results_matched[:log_samples]:
        logger.debug(dat)
    
    #####################
    # SAVE RESULTS TO PVC
    #####################
    now = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    save_file = save_folder / f"labelling-v2-{now}.json"
    logger.info(f"Saving local copy to {save_file}.")
    save_json(labelling_results_matched, save_file)

    #################
    # BACKUP DW TABLE
    #################
    sql_drop_backup_table = f"""
    DROP TABLE IF EXISTS {labels_table_name}_BAK;
    """
    sql_backup_table = f"""
    CREATE TABLE {labels_table_name}_BAK AS
    SELECT * FROM {labels_table_name};
    """
    with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:
        logger.info(f"Drop backup table {labels_table_name}_BAK if exists...")
        conn.execute(sql_drop_backup_table)
        logger.info(f"Create backup table {labels_table_name}_BAK from {labels_table_name}...")
        conn.execute(sql_backup_table)

    #####################
    # INSERT DATA INTO DW
    #####################
    insert_rows_to_dw(
        labels=labelling_results_matched,
        labels_table_name=labels_table_name
    )

    # ########################
    # # COMPUTE STATS ON TABLE
    # ########################
    # sql_stats = f"""
    # SELECT COUNT(*) AS ROW_COUNT,
    #        COUNT(DISTINCT contact_id) AS DISTINCT_CONTACT_ID,
    #        MAX(etl_insert) AS MAX_ETL,
    #        MIN(etl_insert) AS MIN_ETL
    # FROM {labels_table_name}
    # """
    
    # with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:
    #     logger.info(f"Getting stats on {labels_table_name}...")
        
    #     cursor = conn.cursor()
    #     cursor.execute(sql_stats)
    #     res = cursor.fetchall()
        
    #     columns = [column[0] for column in cursor.description]
    #     data = res[0] if res else None
        
    #     if data:
    #         stats = dict(zip(columns, data))
    #         logger.info(f"Stats for {labels_table_name}: {stats}")
    #     else:
    #         logger.warning(f"No results found for {labels_table_name}")

def main(            
    labels_table_name,
    clusters_table_name,
    save_folder,
    env,
    model_name_sandbox,
    model_name_prod,
    chgw_endpoint,
    temperature,
    max_tokens,
    limiter_max_rate,
    stop_after_attempt,
    chunksize,
    record_exc,
    log_samples,
):
    logging.basicConfig(
        format="[%(asctime)s] [%(levelname)s] -- %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    asyncio.run(
        etl_task(
            labels_table_name,
            clusters_table_name,
            save_folder,
            env,
            model_name_sandbox,
            model_name_prod,
            chgw_endpoint,
            temperature,
            max_tokens,
            limiter_max_rate,
            stop_after_attempt,
            chunksize,
            record_exc,
            log_samples,
        )
    )


def generate_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Load the transcripts summaries from the DW, label them, then load the nexus tables."
    )
    parser.add_argument(
        "-t", "--labels_table_name",
        type=str,
        required=True,
        help="Hermes table to load the labels into.",
    )
    parser.add_argument(
        "-c", "--clusters_table_name",
        type=str,
        required=True,
        help="Hermes table to get the cluster summaries from.",
    )
    parser.add_argument(
        "-s", "--save_folder",
        type=str,
        required=True,
        help="Path to save the local backup to.",
    )
    parser.add_argument(
        "--stop_after_attempt",
        type=int,
        help="Chain retry handler attempts",
        default=5,
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        help="Rows to get at a time from the DW",
        default=500_000,
    )
    parser.add_argument("--cpu", type=int, default=16)
    parser.add_argument("--memory", type=int, default=64)
    parser.add_argument(
        "--env", type=str, choices=["prod", "sandbox"], default="sandbox"
    )
    parser.add_argument(
        "--model_name_sandbox",
        type=str,
        default="azure-chat-completions-gpt-4-1-mini-2025-04-14-sandbox",
    )
    parser.add_argument(
        "--model_name_prod",
        type=str,
        default="azure-chat-completions-gpt-4-1-nano-2025-04-14",
    )
    parser.add_argument(
        "--chgw_endpoint",
        type=str,
        default="https://chomskygw78.vip.ebay.com/api/v1/genai",
        help="Endpoint assigned by the capacity team",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=500)
    parser.add_argument(
        "--limiter_max_rate",
        type=int,
        default=5,
        help="Requests per second to endpoint",
    )
    parser.add_argument("--project", type=str, default="helphub-ctr-analysis")
    parser.add_argument("--namespace", type=str, default="ebay")
    parser.add_argument("--cluster", type=str, default="tess94")
    parser.add_argument("--krylov_labels", type=str, nargs="*")
    parser.add_argument(
        "--record_exc",
        action="store_true",
        default=True,
        help="Create a row even if the LLM raises an error.",
    )
    parser.add_argument(
        "--log_samples",
        type=int,
        default=3,
        help="Number of rows of the data objects to log.",
    )
    parser.add_argument(
        "--service_account",
        type=str,
        default="s_gcx_analytics_consight"
    )
    return parser


def create_krylov_task(args):
    task = krylov.Task(
        task_object=main,
        args=[
            args.labels_table_name,
            args.clusters_table_name,
            args.save_folder,
            args.env,
            args.model_name_sandbox,
            args.model_name_prod,
            args.chgw_endpoint,
            args.temperature,
            args.max_tokens,
            args.limiter_max_rate,
            args.stop_after_attempt,
            args.chunksize,
            args.record_exc,
            args.log_samples,
        ],
        docker_image="hub.tess.io/sfordham/chomsky:2025.09.fixes",
    )
    task.add_file("./utils.py")
    task.add_file("./prompts.py")
    task.add_cpu(args.cpu)
    task.add_memory(args.memory)
    task.run_on_gpu(quantity=1, model="v100")
    task.mount_pvc(
        mount_name="gcx-cscience", claim_name="gcx-cscience-pvc", cluster="tess94"
    )
    task.run_on_hadoop(cluster="apollo-rno", batch_user="b_gcx_analytics")
    return task


if __name__ == "__main__":
    import os

    KRYLOV_PRINCIPAL = os.environ.get("KRYLOV_PRINCIPAL")

    parser = generate_arg_parser()
    args = parser.parse_args()

    session = krylov.Session(namespace=args.namespace)
    task = create_krylov_task(args)

    krylov.use_account(account_name=KRYLOV_PRINCIPAL, yubikey_required=True)
    session.generate_service_account_token(args.service_account)
    krylov.use_account(
        account_name=args.service_account,
        namespace=args.namespace,
        yubikey_required=False,
    )

    session.submit_experiment(
        obj=task,
        project=args.project,
        labels=args.krylov_labels,
        experiment_name="always_on_cluster_labels",
        parameters=vars(args)
    )
    logger.info(task.get_working_directory())
