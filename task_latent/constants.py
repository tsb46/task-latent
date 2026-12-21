"""
Constants for the task_latent repo.
"""

from typing import Literal

# FMRIPREP Slice timing reference value (needed for appropriate HRF timing)
SLICE_TIMING_REF: float = 0.5  # reference slice timing as a fraction of TR

# given the idiosyncratic BIDS organization of the Euskalibur dataset, we define its TR separately
# this is OK because the TR is consistent across all sessions and runs in the dataset
# TODO: Re-organize TR definitions for all datasets in a consistent manner
TR_EUSKALIBUR: float = 1.5  # repetition time for Euskalibur dataset

# data directory for datasets
EUSKALIBUR_RAW_DIR: str = "data/euskalibur"
EUSKALIBUR_DERIVATIVES_DIR: str = "data/euskalibur_derivatives"
MULTITASK_RAW_DIR: str = "data/multitask_battery"
MULTITASK_DERIVATIVES_DIR: str = "data/multitask_battery_derivatives"
LANGUAGE_RAW_DIR: str = "data/languagetask_battery"
LANGUAGE_DERIVATIVES_DIR: str = "data/languagetask_battery_derivatives"


# 3mm MNI152 brain masks
MASKS: dict[str, str] = {
    "multitask": "templates/MNI152_T1_3mm_brain_mask.nii.gz",
    "language": "templates/MNI152_T1_3mm_brain_mask.nii.gz",
    "euskalibur": "templates/MNI152_T1_3mm_brain_mask_euskalibur.nii.gz",
}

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

# Euskalibur condition labels
EUSKALIBUR_CONDITION_LABELS: dict[str, list[str]] = {
    "motor": ["toe_left", "toe_right", "finger_left", "finger_right", "tongue", "star"],
    "simon": [
        "left_congruent",
        "right_congruent",
        "left_incongruent",
        "right_incongruent",
    ],
    "pinel": [
        "acalc",
        "amot_left",
        "amot_right",
        "asent",
        "chbh",
        "chbv",
        "vcalc",
        "vmot_left",
        "vmot_right",
        "vsent",
    ],
}
