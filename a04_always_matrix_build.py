"""
Usage:

python a04_always_matrix_build.py \
    --labels_path /mnt/gcx-cscience/alwayson/always_on_clusters_to_reconcile_v2.json \
    --save_folder /mnt/gcx-cscience/alwayson/ \
    --krylov_labels alwayson_matrix_build_prod_12 \
    --max_rate 12
"""

# python a04_always_matrix_build.py \
#     --labels_path /mnt/gcx-cscience/st_socials/socials_comm_clusters_to_reconcile_v2.json \
#     --save_folder /mnt/gcx-cscience/st_socials/ \
#     --krylov_labels socials_comm_matrix_build_prod_7 \
#     --max_rate 7

from pathlib import Path
import logging
import datetime as dt
from utils import load_json
import asyncio
import pykrylov as krylov
from langchain_core.output_parsers import JsonOutputParser
from pychomsky.chchat import AzureOpenAIChatWrapper
from langchain.prompts import PromptTemplate
from aiolimiter import AsyncLimiter
from pydantic import BaseModel, Field
import pickle
from utils import load_json, throttled_invoke, sample_dict


logger = logging.getLogger(__name__)

class ReconciliationResult(BaseModel):
    reconciliation: str


reconciliation_parser = JsonOutputParser(pydantic_object=ReconciliationResult)

reconciliation_prompt = PromptTemplate.from_template(
    """Labels have been generated for an exercise that will label customer service interaction
    transcripts from an E-commerce platform. The labels will be used to cluster the interactions
    for insights generations by product managers and service delivery specialists.
    
    The labels were generated in an automatic way and there may some redundancy in the labels,
    namely there may be two labels that actually have the same meaning but use different words.
    Two labels that have the same effective meaning from the point of view of a product manager
    should be regarded as synonyms e.g. "International Shipping" and "Global Shipping" are examples
    of labels that should be treated as synonymous.
    
    Furthermore it is possible that the labels may be supersets/subsets of one another, in that
    any interaction that is labelled with one may be instead labelled with the other (but not vice
    versa) e.g. a label "Postage Label Charges" is a superset of  "Postage Label Overcharges"
    because any interaction labelled with "Postage Label Overcharges" may be replaced by the label
    "Postage Label Charges". A similar description applies (in the opposite direction) where the label
    is regarded as a subset of the other label.

    I will show you two labels (Label 1 and Label 2) and your objective is to determine which of the
    following applies:
    1. Label 1 and Label 2 are synonyms.
    2. Label 1 is a superset of Label 2.
    3. Label 1 is a subset of Label 2.
    2. Label 1 and Label 2 are distinct.

    Return one of the strings "synonyms", "is_superset_of", "is_subset_of", "distinct". You should return
    in valid json with one key "reconciliation", e.g. ("reconciliation": "is_subset_of") only and nothing
    else. E.g. if you are given Label 1 as "International Shipping" and Label 2 as "Global Shipping" then
    you should return ("reconciliation": "synonyms") and if you are given Label 1 as "Postage Label Charges"
    and Label 2 as "Postage Label Overcharges" then you should return ("reconciliation": "is_superset_of").

    Here are the labels:
    Label 1: {label_1}
    Label 2: {label_2}
    """,
    partial_variables={
        "format_instructions": reconciliation_parser.get_format_instructions()
    },
)

async def reconciliation(
    labels_path: str,
    save_folder: str,
    model_name: str,
    chgw_endpoint: str,
    temperature: str,
    max_tokens: str,
    max_rate: str,
    stop_after_attempt: str,
    **kwargs,
):
    temperature = float(temperature)
    max_tokens = int(max_tokens)
    max_rate = int(max_rate)
    stop_after_attempt = int(stop_after_attempt)

    logger.info(f"Loading labels from {labels_path}.")
    labels = load_json(labels_path)

    model = AzureOpenAIChatWrapper(
        model_name=model_name,
        chgw_endpoint=chgw_endpoint,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    
    limiter = AsyncLimiter(max_rate=max_rate, time_period=1)
    
    chain = reconciliation_prompt | model.with_retry(
        retry_if_exception_type=(ValueError,),
        wait_exponential_jitter=True,
        stop_after_attempt=stop_after_attempt,
    ) | reconciliation_parser

    for_llm = dict()
    for cluster_1_id, label_1 in labels.items():
        for cluster_2_id, label_2 in labels.items():
            if cluster_1_id == cluster_2_id:
                continue
            for_llm[(cluster_1_id, cluster_2_id)] = {
                "label_1": label_1["label"],
                "label_2": label_2["label"],
            }

    logger.info("Starting invoke to LLM...")
    res = await throttled_invoke(
        chain=chain,
        limiter=limiter,
        inputs=for_llm,
    )

    now = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    save_path = Path(save_folder) / f"socials_comm_reconciliation_{now}.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(res, f)
        logger.info(f"Saving reconciliation results to {save_path}.")

def main(
    labels_path: str,
    save_folder: str,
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
        reconciliation(
            labels_path=labels_path,
            save_folder=save_folder,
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
        description="Generate label reconciliation results using the LLM."
    )
    parser.add_argument(
        "-l",
        "--labels_path",
        type=str,
        required=True,
        help="JSON file with the labels.",
    )
    parser.add_argument(
        "-s",
        "--save_folder",
        type=str,
        required=True,
        help="Path to save the reconciliation results to.",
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
            args.labels_path,
            args.save_folder,
            args.model_name,
            args.chgw_endpoint,
            args.temperature,
            args.max_tokens,
            args.max_rate,
            args.stop_after_attempt,
        ],
        docker_image="hub.tess.io/mirving/chomsky_transformer:2025.12",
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
        experiment_name="socials_comm_reconciliation",
        labels=args.krylov_labels,
    )
    print(task.get_working_directory())