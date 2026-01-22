"""
Example usage:

python a01_always_summaries.py \
       --save_folder /mnt/gcx-cscience/alwayson/summaries_backup \
       --save_table P_Consight_T.alwayson_summaries_mki \
       --env sandbox \
       --krylov_labels 'mki_alwayson_sandbox_3rps' \
       --max_rate 3
"""
# python a01_always_summaries.py \
#        --save_folder /mnt/gcx-cscience/st_socials/summaries_backup \
#        --save_table P_subhtrip_T.social_summaries \
#        --env prod \
#        --krylov_labels 'st_social_summaries_sandbox_3rps' \
#        --max_rate 3
from pathlib import Path
from ast import literal_eval
import logging
import datetime as dt
import pandas as pd
import pyodbc
import asyncio
import pickle
from tqdm import tqdm
import pykrylov as krylov
from langchain.prompts import PromptTemplate
from aiolimiter import AsyncLimiter
from langchain_core.output_parsers import JsonOutputParser
from pychomsky.chchat import AzureOpenAIChatWrapper
from pydantic import BaseModel, Field
from utils import PYODBC_KWARGS_BATCH_ACC, throttled_invoke, load_pickle #, PYODBC_KWARGS_SOLO_ACC


logger = logging.getLogger(__name__)

class SummaryLabel(BaseModel):
    contact_reason: str
    emotion: str
    sentiment: int
    buyerseller:str
    churnintent: str

summary_parser = JsonOutputParser(pydantic_object=SummaryLabel)

summary_prompt = PromptTemplate.from_template(
    """
    Pretend that you are a customer service analyst for an E-commerce platform. Customers are asked to answer a question about their experience with digital customer service. You will be shown these natural language responses. Your task is to summaries the customer's response in five different ways. 

    First you should provide a summary of the customer's response. This response should be a string. If unable to summarize, return the string "unable to summarize". 
    Second you will be provided a list of emotions. From this list, select the emotion that most accurately describes the emotion that the customer is expressing. This response should be an exact match to an emotion on the list. Do not create new options. If unable to identify an emotion return the string "none". 
    Third you should describe the customer's sentiment. On a scale of 1 to 5 where 1 is the most negative sentiment and 5 is the most positive sentiment. This response should be an int. If unable to identify a sentiment, return the int 0. 
    Fourth you should describe if the customer is a buyer or seller on the e-commerce platform. Your response should be a string "buyer" or "seller". If unable to identify buyer or seller return the string "other". 
    Fifth you should indicate if the customer is likely to churn or has intent to leave the platform. Your response should be a string "yes" or "no". If unable to identify churn intent return the string "no".
    The customers' responses may be in different languages, but you should always respond in English.
    On this platform, customers are referred to as members and customer service agents are referred to as teammates.
    You should return a valid json with four keys "contact_reason" which contains the summary of the customer's response. "emotion" which contains the one word description of the customer's emotion. "sentiment" which contains the int description of the customer's sentiment. "buyerseller" which contains the one of the strings "buyer", "seller", "other" indicating which of those three options best describes the customer. "churnintent" which contains the one of the strings "yes" or "no" indicating if the customer is likely to churn or has intent to leave the platform. Nothing else should be included in your response.

    Here is the customer's response:
    {answer1}
    Here is the list of emotions:
    {emotions}
    """,
    partial_variables={
        "format_instructions": summary_parser.get_format_instructions()
    },
)

def insert_rows_to_dw(
    summaries,
    save_table_name,
    batch_sz = 10_000
) -> None:
    def escape_sql_string(s):
        return str(s).replace("'", "''")

    sql_prefix = f"""
    INSERT INTO {save_table_name}
    (response_id, contact_reason, emotion, sentiment, etl_insert, buyerseller, churnintent)
    VALUES
    """

    rows = []
    logger.info(f"Starting DW insert to table {save_table_name}...")
    with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:
        batched_sql_statements = []
        
        for summary in summaries.values():
            response_object_id = escape_sql_string(summary["response_object_id"])
            contact_reason = escape_sql_string(summary["contact_reason"])
            emotion = escape_sql_string(summary["emotion"].lower())
            sentiment = summary["sentiment"]
            etl_insert = dt.datetime.now().isoformat()
            buyerseller = escape_sql_string(summary['buyerseller'].lower())
            churnintent = escape_sql_string(summary['churnintent'].lower())

            row = f"('{response_object_id}', '{contact_reason}', '{emotion}', '{sentiment}', '{etl_insert}', '{buyerseller}','{churnintent}')"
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

async def label_sample(
    save_folder: str,
    save_table: str,
    env,
    model_name_sandbox,
    model_name_prod,
    chgw_endpoint: str,
    temperature: str,
    max_tokens: str,
    max_rate: str,
    stop_after_attempt: str,
):
    temperature = float(temperature)
    max_tokens = int(max_tokens)
    max_rate = int(max_rate)
    stop_after_attempt = int(stop_after_attempt)
    
    
    with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:
        sql = f"""
            SELECT
        record_id,
        combined_text
    FROM (
        SELECT
            thread_url AS record_id,
            first_post_text AS combined_text,
            ROW_NUMBER() OVER (
                PARTITION BY thread_url
                ORDER BY thread_url
            ) AS rn
        FROM P_SS_IAC_T.Community_pages_dec2025
        WHERE thread_url IS NOT NULL
    ) t
    WHERE rn = 1
      AND record_id NOT IN (
          SELECT DISTINCT response_id
          FROM {save_table}
          WHERE response_id IS NOT NULL
      )
        """
        cursor = conn.cursor()
        logger.info(f"Executing SQL: {sql}")
        cursor.execute(sql)
        summaries = cursor.fetchall()

    with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:
        sql = """
            select distinct emotion_real 
            from P_Consight_T.emotion_list_mki
        """
        cursor = conn.cursor()
        logger.info(f"Executing SQL: {sql}")
        cursor.execute(sql)
        
        # Extract each value into a simple Python list
        emotions = [row[0] for row in cursor.fetchall()]

    emotions_str = ", ".join(emotions)

    if env == "sandbox":
        model_args = {"model_name": model_name_sandbox}
    elif env == "prod":
        model_args = {"model_name": model_name_prod, "chgw_endpoint": chgw_endpoint}
    else:
        raise ValueError(f"Unknown option for `env`: {env}")

    model = AzureOpenAIChatWrapper(**model_args, temperature=temperature, max_tokens=max_tokens)
    limiter = AsyncLimiter(max_rate=max_rate, time_period=1)

    label_chain = (
        summary_prompt
        | model.with_retry(
            retry_if_exception_type=(ValueError,),
            wait_exponential_jitter=True,
            stop_after_attempt=stop_after_attempt,
        )
        | summary_parser
    )

    inputs_for_llm = dict()
    for contact_id, answer1 in summaries:
        inputs_for_llm[contact_id] = {"answer1": answer1, 'emotions': emotions_str}

    logger.info("Starting invoke to LLM...")
    res = await throttled_invoke(
        chain=label_chain, limiter=limiter, inputs=inputs_for_llm, record_exc=True
    )

    now = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    save_path = Path(save_folder) / f"social_summaries_{now}.pkl"
    with open(save_path, "wb") as F:
        pickle.dump(res, F)
        logger.info(f"Results saved to file: {save_path}")
    
    data=load_pickle(save_path)

    summaries={}
    bad_rows = []
    for response_object_id, v in data.items():
        if v is None or not isinstance(v, dict):
            bad_rows.append((response_object_id, "v is None or not a dict"))
            print(f"Skipping {response_object_id}: v is None or not a dict")
            continue
        summaries[response_object_id] = {
            'response_object_id': response_object_id,
            'contact_reason': (v or {}).get('contact_reason', 'UNKNOWN'),
            'emotion': (v or {}).get('emotion', 'UNKNOWN'),
            'sentiment': (v or {}).get('sentiment', 'UNKNOWN'),
            'buyerseller': (v or {}).get('buyerseller', 'UNKNOWN'),
            'churnintent': (v or {}).get('churnintent', 'UNKNOWN'),
        }

    insert_rows_to_dw(
        summaries=summaries,
        save_table_name=save_table
    )


def main(
    save_folder: str,
    save_table: str,
    env: str,
    model_name_sandbox: str,
    model_name_prod: str,
    chgw_endpoint: str,
    temperature: str,
    max_tokens: str,
    max_rate: str,
    stop_after_attempt: str,
):
    logging.basicConfig(
        format="[%(asctime)s] [%(levelname)s] -- %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    asyncio.run(
        label_sample(
            save_folder=save_folder,
            save_table=save_table,
            env=env,
            model_name_sandbox=model_name_sandbox,
            model_name_prod=model_name_prod,
            chgw_endpoint=chgw_endpoint,
            temperature=temperature,
            max_tokens=max_tokens,
            max_rate=max_rate,
            stop_after_attempt=stop_after_attempt,
        )
    )

def generate_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Load a sample of summaries from the DW and get the LLM to label them."
    )
    parser.add_argument(
        "-s",
        "--save_folder",
        type=str,
        required=True,
        help="Path to save the labelling results to.",
    )
    parser.add_argument(
        "--save_table",
        type=str,
        required=True,
        help="DW table for saving results.",
    )
    parser.add_argument(
        "--stop_after_attempt",
        type=int,
        help="Chain retry handler attempts",
        default=5,
    )
    parser.add_argument("--cpu", type=int, default=16, help="# of CPU to use.")
    parser.add_argument("--memory", type=int, default=64, help="Memory to use in GB.")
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
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="LLM temperature."
    )
    parser.add_argument(
        "--max_tokens", type=int, default=100, help="LLM max output tokens."
    )
    parser.add_argument(
        "--max_rate",
        type=int,
        default=5,
        help="Requests per second to LLM endpoint.",
    )
    parser.add_argument("--project", type=str, default="helphub-ctr-analysis")
    parser.add_argument("--namespace", type=str, default="ebay")
    parser.add_argument("--cluster", type=str, default="tess94")
    parser.add_argument("--krylov_labels", type=str, nargs="*", default=None)
    parser.add_argument(
        "--service_account", type=str, default="s_gcx_analytics_consight"
    )
    return parser

def create_krylov_task(args):
    task = krylov.Task(
        task_object=main,
        args=[
            args.save_folder,
            args.save_table,
            args.env,
            args.model_name_sandbox,
            args.model_name_prod,
            args.chgw_endpoint,
            args.temperature,
            args.max_tokens,
            args.max_rate,
            args.stop_after_attempt,
        ],
        docker_image="hub.tess.io/sfordham/chomsky:latest",
    )
    task.add_file("./utils.py")
    task.add_cpu(args.cpu)
    task.add_memory(args.memory)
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

    if not Path(args.save_folder).exists():
        raise ValueError(f"Folder doesn't exist: {args.save_folder}")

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
        experiment_name="social_summaries",
        parameters=vars(args),
        labels=args.krylov_labels,
    )
    print(task.get_working_directory())
