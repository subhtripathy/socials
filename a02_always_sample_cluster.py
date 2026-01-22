"""
- Usage:

python a02_always_sample_cluster.py \
    --save_folder /mnt/gcx-cscience/alwayson/ \
    --sample_size 10000 \
    --max_rate 5 \
    --krylov_labels mki-prod-5rps
"""
# python a02_always_sample_cluster.py \
#     --save_folder /mnt/gcx-cscience/st_socials/ \
#     --sample_size 2156 \
#     --max_rate 5 \
#     --krylov_labels mki-prod-5rps

from pathlib import Path
from ast import literal_eval
import logging
import datetime as dt
import pandas as pd
import pyodbc
import asyncio
import pickle
import pykrylov as krylov
from langchain.prompts import PromptTemplate
from aiolimiter import AsyncLimiter
from langchain_core.output_parsers import JsonOutputParser
from pychomsky.chchat import AzureOpenAIChatWrapper
from pydantic import BaseModel, Field
from utils import PYODBC_KWARGS_BATCH_ACC, throttled_invoke


logger = logging.getLogger(__name__)

class ClusterLabel(BaseModel):
    cluster: str

label_parser = JsonOutputParser(pydantic_object=ClusterLabel)


label_prompt = PromptTemplate.from_template(
    """You will be given a summary of a customer service interaction on an E-commerce platform.
    The summary will describe the customer's response to a survey question. I want you to read the summary and generate a suitable short and succinct label for the customer's message. On this platform, customers are referred to as members. If unable to label, then you should return the string "Unable to label".
    You should return your label in valid json with one key "cluster".
    
    Here are some examples of summaries and suitable labels that should be used as guidance.
    
    - Summary: Customer found it difficult to respond to the seller.
    - ("cluster": "member to member conflict")

    - Summary: Unable to reach eBay representative on a distressing matter
    - ("cluster": "issue contacting customer service")

    - Customer wants representatives to be readily available
    - ("cluster": "issue contacting customer service")

    Here is the summary of the customer service interaction:
    {summary}
    """,
    partial_variables={
        "format_instructions": label_parser.get_format_instructions()
    },
)

async def label_sample(
    save_folder: str,
    sample_size: str,
    model_name: str,
    chgw_endpoint: str,
    temperature: str,
    max_tokens: str,
    max_rate: str,
    stop_after_attempt: str,
):
    sample_size = int(sample_size)
    temperature = float(temperature)
    max_tokens = int(max_tokens)
    max_rate = int(max_rate)
    stop_after_attempt = int(stop_after_attempt)

    with pyodbc.connect(**PYODBC_KWARGS_BATCH_ACC) as conn:

        sql = f"""
        SELECT response_id, contact_reason
        FROM P_subhtrip_T.social_summaries
        LIMIT {sample_size}
        """
        cursor = conn.cursor()
        logger.info(f"Executing SQL: {sql}")
        cursor.execute(sql)
        summaries = cursor.fetchall()

    if len(summaries) != sample_size:
        err = f"Failed to get {sample_size} rows from the DW, actually got {len(summaries)} rows."
        logger.error(err)
        raise ValueError(err)

    model = AzureOpenAIChatWrapper(
        model_name=model_name,
        chgw_endpoint=chgw_endpoint,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    limiter = AsyncLimiter(max_rate=max_rate, time_period=1)

    label_chain = (
        label_prompt
        | model.with_retry(
            retry_if_exception_type=(ValueError,),
            wait_exponential_jitter=True,
            stop_after_attempt=stop_after_attempt,
        )
        | label_parser
    )

    inputs_for_llm = dict()
    for contact_id, contact_reason in summaries:
        inputs_for_llm[contact_id] = {"summary": contact_reason}

    logger.info("Starting invoke to LLM...")
    res = await throttled_invoke(
        chain=label_chain, limiter=limiter, inputs=inputs_for_llm, record_exc=True
    )

    now = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    save_path = Path(save_folder) / f"label_samples_{now}.pkl"
    with open(save_path, "wb") as F:
        pickle.dump(res, F)
        logger.info(f"Results saved to file: {save_path}")
    
def main(
    save_folder: str,
    sample_size: str,
    model_name: str,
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
            sample_size=sample_size,
            model_name=model_name,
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
        "--sample_size",
        type=int,
        help="How many transcripts to label",
        default=10_000,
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
        "--model_name",
        type=str,
        default="azure-chat-completions-gpt-4-1-nano-2025-04-14",
        help="LLM model name.",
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
            args.sample_size,
            args.model_name,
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
        experiment_name="social_comm_summaries",
        parameters=vars(args),
        labels=args.krylov_labels,
    )
    print(task.get_working_directory())