from typing import Any
from collections import OrderedDict
import argparse
import pykrylov as krylov
from a01_always_summaries import create_krylov_task as create_summarisation_task
from aa00_always_labeling import create_krylov_task as create_labelling_task


NS_SUMMARISATION_ETL = argparse.Namespace(
    save_table="P_Consight_T.alwayson_summaries_mki",
    save_folder="/mnt/gcx-cscience/alwayson/summaries_backup",
    env='sandbox', 
    model_name_sandbox="azure-chat-completions-gpt-4-1-nano-2025-04-14-sandbox",
    model_name_prod="azure-chat-completions-gpt-4-1-nano-2025-04-14",
    chgw_endpoint="https://chomskygw78.vip.ebay.com/api/v1/genai",
    temperature=0.0,
    max_tokens=1200,
    max_rate=3,
    stop_after_attempt=15,
    record_exc=True,
    cpu=16,
    memory=64,
)


NS_LABELLING_ETL = argparse.Namespace(
    labels_table_name="P_Consight_T.alwayson_labeled_mki",
    clusters_table_name="P_Consight_T.alwayson_clusters_mki",
    save_folder="/mnt/gcx-cscience/alwayson/backups/",
    env="sandbox",
    model_name_sandbox="azure-chat-completions-gpt-4-1-nano-2025-04-14-sandbox",
    model_name_prod="azure-chat-completions-gpt-4-1-nano-2025-04-14",
    chgw_endpoint="https://chomskygw78.vip.ebay.com/api/v1/genai",
    temperature=0.0,
    max_tokens=1200,
    limiter_max_rate=3,
    stop_after_attempt=15,
    chunksize=500_000,
    record_exc=True,
    log_samples=3,
    cpu=16,
    memory=64,
)



def generate_workflow():
    workflow = OrderedDict()

    summarisation_task = create_summarisation_task(NS_SUMMARISATION_ETL)
    summarisation_task.set_name(f"summarize_transcripts_task")
    summarisation_task.add_task_parameters(vars(NS_SUMMARISATION_ETL))

    labelling_task = create_labelling_task(NS_LABELLING_ETL)
    labelling_task.set_name(f"label_transcripts_task")
    labelling_task.add_task_parameters(vars(NS_LABELLING_ETL))

    workflow[summarisation_task] = [labelling_task]
    
    return workflow


if __name__ == "__main__":
    session_args = argparse.Namespace(
        experiment_name="always_on_daily_etl",
        account_name="mirving",
        service_account="s_gcx_analytics_consight",
        namespace="ebay",
        project="helphub-ctr-analysis",
    )

    session = krylov.Session(namespace=session_args.namespace)

    krylov.use_account(account_name=session_args.account_name, yubikey_required=True)
    # session.generate_service_account_token(session_args.service_account)
    # krylov.use_account(
    #     account_name=session_args.service_account,
    #     namespace=session_args.namespace,
    #     yubikey_required=False,
    # )

    workflow = generate_workflow()

    session.submit_experiment(
        obj=workflow,
        experiment_name=session_args.experiment_name,
        project=session_args.project,
        labels = ['mki_sandbox_3rps']
    )
