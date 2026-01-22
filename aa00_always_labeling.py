"""
Usage:

python aa00_always_labeling.py \
  --labels_table_name P_Consight_T.alwayson_labeled_mki \
  --clusters_table_name P_Consight_T.alwayson_clusters_mki \
  --save_folder /mnt/gcx-cscience/alwayson/backups/ \
  --env prod \
  --krylov_labels mki_prod_12rps \
  --limiter_max_rate 12
"""
# python aa00_always_labeling.py \
#   --labels_table_name P_subhtrip_T.socials_labeled \
#   --clusters_table_name P_subhtrip_T.socials_clusters_v2 \
#   --save_folder /mnt/gcx-cscience/socials/backups/ \
#   --env prod \
#   --krylov_labels mki_prod_7rps \
#   --limiter_max_rate 7

from pathlib import Path
from collections import defaultdict, Counter
import datetime as dt
import numpy as np
import logging
import json
import time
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

def sql_get_unlabelled_transcripts(labels_table_name:str):
    return f"""
    SELECT response_id as contact_id, contact_reason as summary_value
    FROM P_subhtrip_T.social_summaries
    where 1=1
    and response_id not in (select distinct response_id from {labels_table_name})
    --LIMIT 100
    """

def sql_get_cluster_summaries(clusters_table_name: str):
    return f"""
    SELECT cluster_name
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
    labels,
    report_low_score = True,
    report_low_score_threshold = 0.7,
    other_label = "Other"
) -> list[dict]:
    start_time = time.time()
    now = dt.datetime.now().isoformat()
    labelling_results_matched = list()
    for contact_id, label_raw in labelling_results.items():
        cluster_names = labels
        if label_raw not in cluster_names:
            _, label_closest, score = find_closest_label([label_raw], cluster_names + [other_label])[0]
            
            if report_low_score and score < report_low_score_threshold:
                logger.warning(f"Low matching score {round(score, 3)} for: {label_raw} -> {label_closest}")


            labelling_results_matched.append({
                "contact_id": contact_id,
                "label_raw": label_raw,
                "label_closest": label_closest,
                "score": score,
                "etl_insert": now,
            })
        else:
            labelling_results_matched.append({
                "contact_id": contact_id,
                "label_raw": label_raw,
                "label_closest": label_raw,
                "score": 1.0,
                "etl_insert": now,
            })
    time.sleep(2)
    elapsed = time.time() - start_time
    logger.info(f"prep_labels_for_dw_fast took {elapsed:.2f} seconds")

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
    (response_id, label_raw, label_closest, score, etl_insert)
    VALUES
    """

    rows = []
    logger.info(f"Starting DW insert to table {labels_table_name}...")
    with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:
        batched_sql_statements = []
        
        for label in labels:
            response_id = label["contact_id"]
            label_raw = escape_sql_string(label["label_raw"])
            label_closest = escape_sql_string(label["label_closest"])
            score = label["score"]
            etl_insert = label["etl_insert"]
        
            row = f"('{response_id}', '{label_raw}', '{label_closest}', '{score}', '{etl_insert}')"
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
    sql = sql_get_unlabelled_transcripts(labels_table_name=labels_table_name)
    res_unlabelled, _ = get_rows_from_dw(sql, chunksize)
    logger.info(f"Done, got {len(res_unlabelled)} rows.")
    summaries = defaultdict(dict)
    for contact_id, summary_value in res_unlabelled:
        summaries[contact_id] = summary_value
    #######################################
    # GET THE CLUSTER SUMMARIES FROM THE DW
    #######################################
    logger.info("Getting the cluster summaries from the DW...")
    sql = sql_get_cluster_summaries(clusters_table_name=clusters_table_name)
    res_cluster_summaries, _ = get_rows_from_dw(sql, chunksize)
    logger.info(f"Done, got {len(res_cluster_summaries)} rows.")
    
    cluster_name_2_cluster = []
    for (cluster_name,) in res_cluster_summaries:
        cluster_name_2_cluster.append(cluster_name)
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
    labels = [v for v in cluster_name_2_cluster if v is not None]
    cluster_emb = sent_transformer_model.encode(labels, convert_to_tensor = True, normalize_embeddings = True)
    logger.info("Done.")

    #########################
    # PREPARE THE PROMPT DATA
    #########################
    logger.info("Preparing prompts...")
    input_for_llm = dict()

    for contact_id in tqdm(summaries):
        if summaries[contact_id] is None:
            continue
        if summaries[contact_id].lower().startswith("unable to summarise"):
            continue

        contact_reason = summaries[contact_id]

        
        contact_reason_embedded = sent_transformer_model.encode(contact_reason, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
        similarity_scores = sent_transformer_model.similarity(contact_reason_embedded, cluster_emb)[0]
        scores, indices = torch.topk(similarity_scores, k=10)
        idx_list = indices.tolist()
        relevant_labels = [labels[idx] for idx in idx_list]
        
        input_for_llm[contact_id] = {
            "contact_reason": contact_reason,
            "label_choices": "\n".join(relevant_labels)
        }



    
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
    now = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    save_file = save_folder / f"pre_labelling-v2-{now}.json"
    logger.info(f"Saving local copy to {save_file}.")
    save_json(labelling_results, save_file)

    ##############################
    # PREP DATA FOR INSERT INTO DW
    ##############################
    logger.info("Preparing the data for insert to DW...")
    labelling_results_matched = prep_labels_for_dw(
        labelling_results,
        labels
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
        default=15,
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
        docker_image="hub.tess.io/mirving/chomsky_transformer:2025.11.11",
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
    # session.generate_service_account_token(args.service_account)
    # krylov.use_account(
    #     account_name=args.service_account,
    #     namespace=args.namespace,
    #     yubikey_required=False,
    # )

    session.submit_experiment(
        obj=task,
        project=args.project,
        labels=args.krylov_labels,
        experiment_name="social_cluster_labels",
        parameters=vars(args)
    )
    logger.info(task.get_working_directory())
