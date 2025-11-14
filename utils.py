import random
from collections import OrderedDict
import asyncio
from tqdm import tqdm
import argparse
import pykrylov as krylov
from difflib import SequenceMatcher
import linecache
import os
import tracemalloc
import logging
import time
import json
from getpass import getpass
from typing import Literal, Union, Any, TypeVar, Optional, Sequence
import re
import pickle
from pathlib import Path
import time

import pyodbc
import numpy as np
import pandas as pd

from filters import REGEXS_INTERACTIVE, TranscriptScrubber


PYODBC_KWARGS_BATCH_ACC = {
    "driver": "/opt/simba/carmel/libSparkODBC64.so",
    "host": "hermes.prod.vip.ebay.com",
    "port": 10001,
    "autocommit": True,
    "ssl": 1,
    "authmech": 1,
    "krbrealm": "prod.ebay.com",
    "krbhostfqdn": "hermes.prod.vip.ebay.com",
    "krbservicename": "b_carmel",
    "delegatekrbcreds": 1,
}

# PYODBC_KWARGS_SOLO_ACC ={
#     "driver": "/opt/simba/carmel/libSparkODBC64.so",
#     "host": "hermes.prod.vip.ebay.com",
#     "port": 10001,
#     "ssl": 1,
#     "authmech": 3,
#     "uid": "mirving",
#     "pwd": getpass(),
# }


def load_json(filepath):
    with open(filepath, "r") as J:
        return json.load(J)


def save_json(obj, filepath):
    with open(filepath, "w") as J:
        json.dump(obj, J)


def load_pickle(filepath):
    with open(filepath, "rb") as F:
        return pickle.load(F)


def save_pickle(obj, filepath):
    with open(filepath, "wb") as F:
        pickle.dump(obj, F)


def load_transcripts_parquet(
    path: Union[str, Path], ignore_contact_ids: list[int] = None
) -> pd.DataFrame:
    """Load the transcripts parquet into a pandas dataframe ignoring some
    contact ids if they are supplied.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.compute as pc

    table = pq.read_table(path)
    if ignore_contact_ids:
        mask_new_contact_ids = pc.invert(
            pc.is_in(
                pc.cast(table.column("CONTCT_ID"), pa.int64()),
                pa.array(ignore_contact_ids),
            )
        )
        table = pc.filter(table, mask_new_contact_ids)
    return table.to_pandas()


def filter_transcripts_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Filter out the interactive artifacts in the transcripts"""
    transcript_filter = TranscriptScrubber(REGEXS_INTERACTIVE)
    return transcript_filter.filter_(df)


def process_chat_transcripts_dataframe(
    df: pd.DataFrame,
    skip_min_rows: bool = True,
    min_rows: int = 1,
    verbose: bool = False,
) -> dict[int, str]:
    """Process a dataframe of contacts, where each row is an utterance by a member/teammate/AA
    into a dict where the key is the contact id and the value is the total transcript
    joined together into a string of the form:

    [Automated Assistant]: foo bar baz.
    [Member]: foo bar.
    [Automated Assistant]: foo.
    [Teammate]: baz.
    ...
    """
    if df["CHANNEL"].nunique() != 1:
        raise ValueError("Multiple channels in dataframe.")
    for column in ("START", "CONTCT_ID", "SPEAKER_NAME", "TRANSCRIPT"):
        if column not in df.columns:
            raise ValueError(f"Column {column} not in transcripts dataframe.")

    transcripts_grouped = dict()
    for contact_id, group_by in df.sort_values(by="START").groupby("CONTCT_ID"):
        num_rows = group_by.shape[0]
        if skip_min_rows and num_rows <= min_rows:
            if verbose:
                print(
                    f"Skipped Contact ID {group_by.CONTCT_ID.item()} ({num_rows} row(s))"
                )
            continue
        transcript_string = ""
        for row in group_by.itertuples():
            transcript_string += f"[{row.SPEAKER_NAME}]: {row.TRANSCRIPT}\n"
        transcripts_grouped[int(contact_id)] = transcript_string
    return transcripts_grouped


def strip_end_zero(start_time):
    """Remove the trailing zeroes from the timestamps"""
    match_ = re.match("(\d+:\d+:\d+.[1-9]+)[0]+", start_time)
    if match_:
        return match_.group(1)
    else:
        return start_time


def process_call_transcripts_dataframe(
    df: pd.DataFrame,
    skip_min_rows: bool = True,
    min_rows: int = 1,
    verbose: bool = False,
) -> dict[int, str]:
    """Process a dataframe of contacts, where each row is an utterance by a member/teammate/AA
    into a dict where the key is the contact id and the value is the total transcript
    joined together into a string of the form:

    (0:0:3.3) [Automated Assistant]: foo bar baz.
    (0:0:7.1) [Member]: foo bar.
    (0:0:10.5) [Automated Assistant]: foo.
    (0:0:12.3) [Teammate]: baz.
    ...
    """
    if df["CHANNEL"].nunique() != 1:
        raise ValueError("Multiple channels in dataframe.")
    for column in ("START", "CONTCT_ID", "SPEAKER_NAME", "TRANSCRIPT"):
        if column not in df.columns:
            raise ValueError(f"Column {column} not in transcripts dataframe.")

    transcripts_grouped = dict()
    for contact_id, group_by in df.sort_values(by="START").groupby("CONTCT_ID"):
        num_rows = group_by.shape[0]
        if skip_min_rows and num_rows <= min_rows:
            if verbose:
                print(
                    f"Skipped Contact ID {group_by.CONTCT_ID.item()} ({num_rows} row(s))"
                )
            continue
        transcript_string = ""
        for row in group_by.itertuples():
            transcript_string += f"({strip_end_zero(row.START)}) [{row.SPEAKER_NAME}]: {row.TRANSCRIPT}\n"
        transcripts_grouped[int(contact_id)] = transcript_string
    return transcripts_grouped


def get_hermes_data(uid: str, sql: str, dsn: str = "Hermes") -> pd.DataFrame:
    """Get data from the DW"""
    with pyodbc.connect(uid=uid, pwd=getpass(), dsn=dsn) as conn:
        df = pd.read_sql(sql, conn)
    return df


def stringify_parser_args(args: argparse.Namespace):
    return {k: str(v) for k, v in vars(args).items()}


def sample_dict(data: dict, n: int = 250) -> dict:
    """Randomly sample from a dict"""
    k = min(n, len(data))
    sampled_items = random.sample(list(data.items()), k)
    return dict(sampled_items)


def log_package_versions(packages):
    """Log pip package versions"""
    import subprocess

    logger = logging.getLogger(__name__)

    result = subprocess.run(
        ["python", "-m", "pip", "show", *packages], capture_output=True, text=True
    )
    pattern = r"Name:\s*(\S+)\s+Version:\s*([^\s]+)"
    matches = re.findall(pattern, result.stdout)
    if matches:
        for package, version in matches:
            logger.info(f"Package {package} has version={version}")


def display_top(snapshot, key_type="lineno", limit=5):
    """Display the top memory allocations from a tracemalloc snapshot."""
    snapshot = snapshot.filter_traces(
        (
            tracemalloc.Filter(False, "<frozen importlib._bootstrap>"),
            tracemalloc.Filter(False, "<unknown>"),
        )
    )
    top_stats = snapshot.statistics(key_type)

    print("Top %s lines" % limit)
    for index, stat in enumerate(top_stats[:limit], 1):
        frame = stat.traceback[0]
        # replace "/path/to/module/file.py" with "module/file.py"
        filename = os.sep.join(frame.filename.split(os.sep)[-2:])
        print(
            "#%s: %s:%s: %.1f KiB" % (index, filename, frame.lineno, stat.size / 1024)
        )
        line = linecache.getline(frame.filename, frame.lineno).strip()
        if line:
            print("    %s" % line)

    other = top_stats[limit:]
    if other:
        size = sum(stat.size for stat in other)
        print("%s other: %.1f KiB" % (len(other), size / 1024))
    total = sum(stat.size for stat in top_stats)
    print("Total allocated size: %.1f KiB" % (total / 1024))


id_t = TypeVar("id_t")


async def throttled_invoke(
    chain, limiter, inputs: dict[id_t, dict[str, str]], track_mem=False, record_exc=False
) -> dict[id_t, Any]:
    """Async throttled langchain chain invocation using leaky bucket via aiolimiter."""

    async def _throttled_invoke(
        id_: id_t, input_: dict[str, str]
    ) -> tuple[id_t, Optional[dict], Optional[Exception]]:
        try:
            async with limiter:
                answer = await asyncio.to_thread(chain.invoke, input_)
            return id_, answer, None
        except Exception as exc:
            return id_, None, exc

    tasks = [
        asyncio.create_task(_throttled_invoke(id_, input_))
        for id_, input_ in inputs.items()
    ]

    if track_mem:
        tracemalloc.start()

    results = dict()
    for idx, coro in tqdm(enumerate(asyncio.as_completed(tasks)), total=len(tasks)):
        if track_mem and idx % 1000 == 0:
            snapshot = tracemalloc.take_snapshot()
            display_top(snapshot)

        id_, answer, exc = await coro
        if exc:
            print(f"Problem with id {id_}: {exc}")
            if record_exc:
                results[id_] = answer
        else:
            results[id_] = answer
    return results


def find_closest_label(
    fake_labels: Sequence[str],
    real_labels: Sequence[str],
) -> list[tuple[str, str, float]]:
    """
    For each label in `fake_labels` find the closest matching string
    in `real_labels` using gestalt.
    """
    results = []
    for fake_label in fake_labels:
        best_match = None
        best_ratio = 0.0
        for real_label in real_labels:
            ratio = SequenceMatcher(None, fake_label, real_label).ratio()
            if ratio > best_ratio:
                best_match = real_label
                best_ratio = ratio
        results.append((fake_label, best_match, best_ratio))
    return results


def visualize_workflow_dag(workflow: OrderedDict[krylov.Task, list[krylov.Task]]) -> None:
    import matplotlib.pyplot as plt
    import networkx as nx

    G = nx.DiGraph()
    
    task_names = set([
        task.name for task_children in workflow.values() for task in task_children
    ]).union(
        task.name for task in workflow.keys()
    )

    for name in task_names:
        G.add_node(name)
    
    for task_parent, task_children in workflow.items():
        for task in task_children:
            G.add_edge(task_parent.name, task.name)

    plt.figure(figsize=(12, 8))
    pos = nx.arf_layout(G)
    nx.draw(G, pos, with_labels=True, arrows=True)
    plt.title("Workflow DAG")
    plt.savefig("workflow_dag.png")
    plt.show()


def filter_bad_transcript_summaries(transcripts: dict[Any, dict[str, str]]) -> dict[Any, dict[str, str]]:
    return {contact_id: summaries
        for contact_id, summaries in transcripts.items()
        if (
            None not in summaries.values()
            and "contact_reason" in summaries
            and not summaries["contact_reason"].lower().startswith("unable to summarise")
        )
    }