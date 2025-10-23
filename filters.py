from abc import ABCMeta, abstractmethod
import enum
import re

# import spacy
import numpy as np
import pandas as pd


class REGEXS_INTERACTIVE(enum.Enum):
    """Interactive artifacts in chat transcripts"""

    RESOLUTION = re.compile("(resolution_end )*\| (chatId|rule_path) : \w+")
    EVENT = re.compile(
        "Event -( \$event_item_select)*( \| (ItemId|OrderId|TransId|Return Id|Case Id|ReturnClaim Id) (-|:) [-\w]+)*"
    )
    CONTINUE = re.compile(
        "Continue (\| (countryCode|phoneNumber) : (redactphone-number|callme_submit|x|X|\ )+)+"
    )


class TranscriptFilter(metaclass=ABCMeta):
    def __init__(self, *args, **kwargs):
        pass

    @abstractmethod
    def filter_(self, transcripts):
        raise NotImplementedError


class TranscriptScrubber(TranscriptFilter):
    ##############################################################
    # Remove the interactive messages appearing in the transcripts
    ##############################################################
    def __init__(self, regexs: enum.Enum):
        self.regexs = regexs

    def filter_(self, transcripts: pd.DataFrame) -> pd.DataFrame:
        start_cols = transcripts.columns
        for col in ("TRANSCRIPT",):
            if col not in start_cols:
                raise ValueError(f"Column {col} not found in dataframe.")

        df = transcripts.copy()
        for regex in self.regexs:
            df.loc[:, "TRANSCRIPT"] = df["TRANSCRIPT"].apply(
                lambda x: re.sub(pattern=regex.value, repl="", string=x)
            )

        mask_empty_transcript = df["TRANSCRIPT"] == ""
        return df[~mask_empty_transcript][start_cols]


class TranscriptFilterNoAA(TranscriptFilter):
    #####################################################################
    ## Remove the interactions with the Automated Assistant
    ## In practice: remove the AA utterances and the member utterances
    ## before the final AA utterance unless the final utterance of the
    ## transcript was AA in which case defer to the penultimate utterance
    #####################################################################
    @classmethod
    def filter_(self, transcripts: pd.DataFrame) -> pd.DataFrame:
        start_cols = transcripts.columns
        for col in ("SPEAKER_NAME", "CONTCT_ID", "START"):
            if col not in start_cols:
                raise ValueError(f"Column {col} not found in dataframe.")

        df = transcripts.copy()
        for fn in (
            self._add_max_start_column,
            self._add_max_aa_start_column,
            self._add_penum_aa_start_column,
            self._add_start_lim_column,
        ):
            df = fn(df)

        mask_member_time = df["START"] > df["MEMBER_START_LIMIT"]
        mask_aa = df["SPEAKER_NAME"] == "Automated Assistant"
        dff = df[mask_member_time & ~mask_aa][start_cols]
        return dff

    @staticmethod
    def _add_max_start_column(df):
        max_start = df.groupby("CONTCT_ID")["START"].max()

        return pd.merge(
            df,
            (max_start.reset_index().rename(columns={"START": "MAX_START"})),
            on="CONTCT_ID",
            how="left",
        )

    @staticmethod
    def _add_max_aa_start_column(df):
        max_aa_start = (
            df[df["SPEAKER_NAME"] == "Automated Assistant"]
            .groupby("CONTCT_ID")["START"]
            .max()
        )

        return pd.merge(
            df,
            (max_aa_start.reset_index().rename(columns={"START": "MAX_AA_START"})),
            on="CONTCT_ID",
            how="left",
        )

    @staticmethod
    def _add_penum_aa_start_column(df):
        penum_aa_start = (
            df[df["SPEAKER_NAME"] == "Automated Assistant"]
            .sort_values(by="START")
            .groupby("CONTCT_ID", as_index=True)["START"]
            .nth(-2)
        )

        return pd.merge(
            df,
            (
                df.loc[penum_aa_start.index][["CONTCT_ID", "START"]].rename(
                    columns={"START": "PENUM_AA_START"}
                )
            ),
            on="CONTCT_ID",
            how="left",
        )

    @staticmethod
    def _add_start_lim_column(df):
        for col in ("MAX_START", "MAX_AA_START", "PENUM_AA_START"):
            if col not in df.columns:
                raise ValueError(f"Column {col} not in dataframe.")

        df.loc[:, "MEMBER_START_LIMIT"] = np.where(
            df["MAX_START"] == df["MAX_AA_START"],
            df["PENUM_AA_START"],
            df["MAX_AA_START"],
        )
        return df


class TranscriptFilterNoTM(TranscriptFilter):
    ############################
    # Remove Teammate utterances
    ############################
    @classmethod
    def filter_(self, transcripts: pd.DataFrame) -> pd.DataFrame:
        start_cols = transcripts.columns
        for col in ("SPEAKER_NAME",):
            if col not in start_cols:
                raise ValueError(f"Column {col} not found in dataframe.")

        mask_teammate = transcripts["SPEAKER_NAME"] == "Teammate"
        dff = transcripts[~mask_teammate][start_cols]
        return dff


class TranscriptFilterSentenceLength(TranscriptFilter):
    ###########################################
    # Remove sentences shorter than some length
    ###########################################
    def __init__(self, length: int, model: str = "en_core_web_sm"):
        self.length = length
        self.nlp = spacy.load(model)

    def _filter_length(self, utterance: str, threshold: int) -> str:
        len_filtered = []
        for sent in self.nlp(utterance).sents:
            if len(sent) > threshold:
                sent_str = " ".join([tok.text for tok in sent])
                len_filtered.append(sent_str)
        return " ".join(len_filtered)

    def filter_(self, transcripts: pd.DataFrame) -> pd.DataFrame:
        start_cols = transcripts.columns
        for col in ("TRANSCRIPT",):
            if col not in start_cols:
                raise ValueError(f"Column {col} not found in dataframe.")

        df = transcripts.copy()
        df.loc[:, "TRANSCRIPT"] = df["TRANSCRIPT"].apply(
            lambda x: self._filter_length(x, self.length)
        )
        mask_empty_transcript = df["TRANSCRIPT"] == ""
        return df[~mask_empty_transcript][start_cols]
