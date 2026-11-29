"""
Constants for the task_latent repo.
"""

from typing import Literal

# FMRIPREP Slice timing reference value (needed for appropriate HRF timing)
SLICE_TIMING_REF: float = 0.5  # reference slice timing as a fraction of TR

# data directory for IBC dataset
MULTITASK_RAW_DIR: str = "data/multitask_battery"
MULTITASK_DERIVATIVES_DIR: str = "data/multitask_battery_derivatives"
LANGUAGE_RAW_DIR: str = "data/languagetask_battery"
LANGUAGE_DERIVATIVES_DIR: str = "data/languagetask_battery_derivatives"

# 3mm MNI152 Brain mask
MASK: str = "templates/MNI152NLin2009cAsym_res-03_desc-brain_mask.nii.gz"

# Rest task labels for each dataset/task
MULTITASK_REST_LABEL_TASK_A: str = "rest"
MULTITASK_REST_LABEL_TASK_B: str = "rest2"
LANGUAGE_REST_LABEL_TASK: str = "rest"

# category of each task in multitask battery by experimental design: block, event, or block_group
MULTITASK_TASK_TYPES: dict[str, Literal["block", "event", "block_group"]] = {
    "spatialNavigation": "block",
    "instruct": "block",
    "stroop": "event",
    "arithmetic": "block_group",
    "motorSequence": "block_group",
    "nBack": "block",
    "visualSearch": "block_group",
    "checkerBoard": "block",
    "affective": "event",
    "ToM": "block",
    "GoNoGo": "event",
    "emotional": "event",
    "verbGeneration": "block_group",
    "actionObservation": "block_group",
    "motorImagery": "block",
    "nBackPic": "block",
    "intervalTiming": "block",
    "CPRO": "block",
    "spatialNavigation2": "block",
    "instruct2": "block",
    "prediction": "event",
    "motorSequence2": "block_group",
    "romanceMovie": "block",
    "spatialMap": "block_group",
    "emotionProcess": "block_group",
    "mentalRotation": "block_group",
    "natureMovie": "block",
    "verbGeneration2": "block_group",
    "actionObservation2": "block_group",
    "respAlt": "block_group",
    "visualSearch2": "block_group",
    "nBackPic2": "block",
    "landscapeMovie": "block",
    "ToM2": "block",
}

# Merging of repeated task conditions repeated across tasks
MULTITASK_MERGED_TASKS: dict[str, str] = {
    "instruct2": "instruct",
    "spatialNavigation2": "spatialNavigation",
    "motorSequence2": "motorSequence",
    "verbGeneration2": "verbGeneration",
    "actionObservation2": "actionObservation",
    "visualSearch2": "visualSearch",
    "nBackPic2": "nBackPic",
    "ToM2": "ToM",
}
