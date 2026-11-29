"""
Task event handling utilities for fMRI datasets.
"""

import numpy as np
import pandas as pd

from task_latent.constants import MULTITASK_MERGED_TASKS, MULTITASK_TASK_TYPES


def multitask_block_grouper(event_df: pd.DataFrame) -> pd.DataFrame:
    """
    Group events in the multitask battery fMRI dataset by task blocks.

    Parameters
    ----------
    event_df : pd.DataFrame
        The event dataframe containing task events.

    Returns
    -------
    pd.DataFrame
        The event dataframe with task events grouped into blocks and block groups.
    """
    event_df = event_df.copy()
    # categorize tasks as block, event, or block_group
    event_df["task_type"] = event_df["taskName"].map(MULTITASK_TASK_TYPES)
    # map merged tasks to their canonical task names
    # NOTE: this must come after the mapping of task types to ensure correct categorization
    event_df["taskName"] = event_df["taskName"].replace(MULTITASK_MERGED_TASKS)
    # Identify boundaries before splitting by task type, so intervening tasks
    # cannot cause separate blocks to be collapsed together.
    event_df["block"] = (event_df["taskName"] != event_df["taskName"].shift()).cumsum()
    event_df["block_group"] = (
        (event_df["taskName"] != event_df["taskName"].shift())
        | (event_df["trial_type"] != event_df["trial_type"].shift())
    ).cumsum()
    # filter to event tasks only
    event_df_event = event_df[event_df["task_type"] == "event"].copy()
    event_df_event["task"] = event_df_event["taskName"].copy()
    # collapse block task types into contiguous blocks
    event_df_block = multitask_collapse_blocks(
        event_df[event_df["task_type"] == "block"].copy()
    )
    # collapse block groups into contiguous groups
    event_df_block_group = multitask_collapse_block_groups(
        event_df[event_df["task_type"] == "block_group"].copy()
    )
    event_df_all = pd.concat(
        [event_df_event, event_df_block, event_df_block_group], ignore_index=True
    )
    # event_df_all should be sorted by onset to maintain chronological order
    event_df_all = event_df_all.sort_values(by="onset").reset_index(drop=True)
    return event_df_all


def multitask_collapse_blocks(event_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse events within each task block into a single row per block for
    the multitask battery dataset.

    Parameters
    ----------
    event_df : pd.DataFrame
        The event dataframe containing task events with block information.

    Returns
    -------
    pd.DataFrame
        The collapsed event dataframe with one row per block.
    """
    event_df = event_df.copy()
    if "block" not in event_df:
        event_df["block"] = (
            event_df["taskName"] != event_df["taskName"].shift()
        ).cumsum()
    event_df["end"] = event_df["onset"] + event_df["duration"]

    collapsed_df = (
        event_df.groupby("block")
        .agg(
            block_onset=("onset", "first"),
            block_end=("end", "max"),
            block_task=("taskName", "first"),
            block_session=("session", "first"),
            block_run=("run", "first"),
        )
        .reset_index()
    )

    collapsed_df["duration"] = (
        collapsed_df.pop("block_end") - collapsed_df["block_onset"]
    )

    collapsed_df = collapsed_df.rename(
        columns={
            "block_onset": "onset",
            "block_task": "trial_type",
            "block_session": "session",
            "block_run": "run",
        }
    )
    # insert task column
    collapsed_df.insert(1, "task", collapsed_df["trial_type"].copy())
    return collapsed_df


def multitask_collapse_block_groups(event_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse blocks with inter-block consecutive trials of the same type into a
    single row per block group for the multitask battery dataset.

    Parameters
    ----------
    event_df : pd.DataFrame
        The event dataframe containing task events with block group information.

    Returns
    -------
    pd.DataFrame
        The collapsed event dataframe with one row per block group.
    """
    event_df = event_df.copy()
    if "block_group" not in event_df:
        event_df["block_group"] = (
            (event_df["taskName"] != event_df["taskName"].shift())
            | (event_df["trial_type"] != event_df["trial_type"].shift())
        ).cumsum()
    event_df["end"] = event_df["onset"] + event_df["duration"]

    collapsed_df = (
        event_df.groupby("block_group")
        .agg(
            block_onset=("onset", "first"),
            block_end=("end", "max"),
            block_task=("taskName", "first"),
            block_trial_type=("trial_type", "first"),
            block_session=("session", "first"),
            block_run=("run", "first"),
        )
        .reset_index()
    )

    collapsed_df["duration"] = (
        collapsed_df.pop("block_end") - collapsed_df["block_onset"]
    )

    collapsed_df = collapsed_df.rename(
        columns={
            "block_onset": "onset",
            "block_task": "task",
            "block_trial_type": "trial_type",
            "block_session": "session",
            "block_run": "run",
        }
    )
    return collapsed_df


def get_condition_onset_offsets(
    event_df: pd.DataFrame,
    task_grouper_cols: list[str],
    tr: float,
    task_col: str = "task",
    offset_pad: float = 5.0,
) -> dict[str, tuple[float, float]]:
    """
    Get the condition onset & offset in sample (TR units) for each condition based on the specified task grouper columns.

    Parameters
    ----------
    event_df : pd.DataFrame
        The event dataframe containing task events.
    task_grouper_cols : list[str]
        The columns to group by when calculating onset offsets for each condition.
    tr : float
        The repetition time (TR) of the fMRI acquisition.
    task_col : str, optional
        The column name representing the condition, by default "task".
    offset_pad : float, optional
        The padding to add to the offsets, by default 5.0.

    Returns
    -------
    dict[str, tuple[float, float]]
        A dictionary mapping each condition to its onset and offset in TR units.
    """
    onset_offsets = {}
    grouped = event_df.groupby(task_grouper_cols)
    for name, group in grouped:
        condition = group[task_col].iloc[0]
        onset_offsets[condition] = (
            np.floor(group["onset"].min() / tr),
            np.ceil(((group["onset"] + group["duration"]).max() + offset_pad) / tr),
        )
    return onset_offsets
