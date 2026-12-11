"""
Class for managing and loading preprocessed dataset files
"""

from dataclasses import dataclass
from typing import Literal

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.masking import apply_mask, unmask
from scipy.stats import zscore

from task_latent.constants import (
    LANGUAGE_REST_LABEL_TASK,
    MASK,
    MULTITASK_REST_LABEL_TASK_A,
    MULTITASK_REST_LABEL_TASK_B,
)
from task_latent.dataset.events import (
    get_condition_onset_offsets,
    multitask_block_grouper,
)
from task_latent.io.file import FileMapper


@dataclass(frozen=True)
class ScanMetadata:
    """
    Metadata for each fMRI task scan.

    Attributes
    ----------
    label: str
        Task label
    conditions: str
        Task conditions
    tr: float
        Repetition time of the fMRI scan in seconds
    n_frames: int
        Number of frames in the fMRI scan
    session: str
        Session label for task
    run: str, optional
        Run label, if multiple runs for task
    scan_index: int
        Index of the scan within the dataset.
    condition_onset_offsets: dict[str, tuple[float, float]]
        Onset and offset of each condition in TR units.

    """

    label: str
    conditions: list[str]
    tr: float
    n_frames: int
    session: str
    run: str | None
    scan_index: int
    condition_onset_offsets: dict[str, tuple[float, float]]


# Dataset class
@dataclass(frozen=True)
class Dataset:
    """
    Loaded data for a given subject in the IBC dataset.

    Attributes
    -----------
    fmri: list[np.ndarray]
        List of 2D (time, voxel) matrices of fMRI scans
    events: list[pd.DataFrame]
        List of BIDs-formatted event Pandas dataframes. Order of dataframes matches
        the scans in the fMRI list.
    scan_metadata: list[ScanMetadata]
        List of scan metadata. Order of metadata objects matches the scans in the
        fMRI list.
    task_conditions: list[str]
        List of unique task conditions across all scans.
    subject: str
        Subject label
    normalize: bool
        Whether the fMRI scans have been z-score normalized (along the time dimension)

    """

    # data
    fmri: list[np.ndarray]
    events: list[pd.DataFrame]
    scan_metadata: list[ScanMetadata]
    # conditions metadata
    task_conditions: list[str]
    # load parameters
    subject: str
    normalize: bool


class DataLoader:
    """
    Class for managing and loading preprocessed dataset files for a given subject.
    FMRI data is returned as a list of 2D arrays and event data is returned as a list of
    pandas Dataframes (one per run).

    Parameters
    ----------
    dataset : str
        The dataset name. Currently only 'multitask' and 'language' are supported.
    subject : str
        The subject identifier.
    exclude_rest: bool
        Whether to exclude rest runs from the dataset. Default is True.

    Attributes
    ----------
    file_mapper : FileMapper
        An instance of the FileMapper class for mapping file paths associated with the subject.
    tasks : list[str]
        A list of available tasks for the subject.
    sessions : list[str]
        A list of available sessions for the subject.
    mask : nib.Nifti1Image
        A brain mask in the same space as the fMRI data, loaded from a NIfTI file. Defined in `task_latent.constants.MASK`.

    Methods
    -------
    load(task: list[str] | None = None, normalize: bool = True, verbose: bool = True) -> Dataset
        Load the preprocessed dataset files for the subject, returning a Dataset object.
    events_to_df(fp_event: str, ped: str, session: str, drop_time: float | None = None, condition_grouper: dict | None = None, condition_ignore: list[str] | None = None) -> tuple[pd.DataFrame, list[str], dict[str, tuple[float, float]]]
        Load bids-formatted event file to a pandas DataFrame, returning the dataframe, list of conditions, and condition onset offsets.
    load_fmri(fp: str, normalize: bool = False, convert_to_2d: bool = True, verbose: bool = True) -> np.ndarray
        Load the preprocessed fMRI data from a NIfTI file.
    to_4d(fmri_data: np.ndarray) -> nib.Nifti1Image
        Convert a 2D fMRI array (time x voxels) back to a 4D NIfTI image using the provided mask.

    """

    def __init__(
        self,
        dataset: Literal["multitask", "language"],
        subject: str,
        exclude_rest: bool = True,
    ):
        """
        Initialize the DataLoader class for a specific subject in the dataset.

        Parameters
        ----------
        dataset : str
            The dataset name. Currently only 'multitask' and 'language' are supported.
        subject : str
            The subject identifier.
        exclude_rest : bool, optional
            Whether to exclude rest runs from the dataset. Default is True.
        """
        # ensure dataset is 'multitask' or 'language'
        if dataset not in ["multitask", "language"]:
            raise ValueError(f"Dataset '{dataset}' is not supported for DataLoader.")
        # ensure subject is passed
        if not subject:
            raise ValueError("Subject label must be provided for DataLoader.")
        self.subject = subject
        self.dataset = dataset
        # map file paths associated to subject
        self.file_mapper = FileMapper(dataset=dataset, subject=subject)
        # get available sessions from mapper
        self.sessions = self.file_mapper.sessions
        self.exclude_rest = exclude_rest
        # get available tasks from mapper
        self.tasks = [
            t for t in self.file_mapper.tasks if not (self.exclude_rest and t == "rest")
        ]
        # attach mask to instance
        self.mask = nib.load(MASK)

    def load(
        self,
        tasks: list[str] | None = None,
        normalize: bool = True,
        verbose: bool = True,
    ) -> Dataset:
        """
        Load the preprocessed dataset files for the subject.

        Parameters
        ----------
        tasks : list[str] | None, optional
            The task identifier(s) to load. If None, all tasks will be loaded. Default is None
        normalize : bool, optional
            Whether to normalize (z-score) the fMRI data along the time dimension. Default is True.
        verbose : bool, optional
            Whether to print progress messages. Default is True.
        """
        # if task is not None, ensure it's an available task
        if tasks is not None:
            if isinstance(tasks, str):
                tasks = [tasks]
            for t in tasks:
                if t not in self.tasks:
                    raise ValueError(
                        f"Task '{t}' is not available for subject '{self.subject}'."
                    )
        else:
            tasks = self.tasks

        # initialize data list/dicts for tasks
        fmri = []
        events = []
        scan_metadata = []
        scan_indx = 0
        # iterate through tasks to load data
        for task in tasks:
            if verbose:
                print(f"Loading data for task '{task}'...")

            # get runs available for task
            runs = self.file_mapper.tasks_iter[task]

            # Only sessions with final preprocessed BOLD data can be loaded.
            task_sessions = list(runs)

            # check if sessions are available for task
            if len(task_sessions) == 0:
                raise ValueError(
                    f"No sessions found with preprocfinal BOLD files for task '{task}' "
                    f"and subject '{self.subject}'."
                )

            # get tr for task
            tr = self.file_mapper.get_tr(task)

            # load files for each session
            for session in task_sessions:
                if verbose:
                    print(f"  Loading session '{session}'...")
                # loop through runs for this session
                for run in runs[session]:
                    if verbose:
                        print(f"    Loading run '{run}'...")
                    fmri_files = self.file_mapper.get_session_fmri_files(
                        session, task, run=run, desc="preprocfinal"
                    )
                    # if no fMRI file is found, raise error
                    if len(fmri_files) == 0:
                        raise ValueError(
                            f"No fMRI file found for session '{session}' "
                            f"and task '{task}' "
                            f"and run {run}."
                        )
                    elif len(fmri_files) > 1:
                        # raise error if multiple fMRI files are found
                        raise ValueError(
                            f"Multiple fMRI files found for session '{session}' "
                            f"and task '{task}' and run {run}."
                        )
                    # load fMRI file into 2D array or 4D image
                    fmri_data = self.load_fmri(
                        fmri_files[0],
                        normalize=normalize,
                        verbose=verbose,
                    )
                    # append data to dataset
                    fmri.append(fmri_data)

                    # load event files
                    if not self.exclude_rest and task == "rest":
                        # if excluding rest session, create an empty event dataframe for rest runs
                        event_df = pd.DataFrame()
                        conditions = []
                        condition_onset_offsets = {}
                    else:
                        event_file = self.file_mapper.get_session_event_files(
                            session, task, run=run, exact_run=True
                        )
                        if len(event_file) == 0:
                            raise ValueError(
                                f"Warning: No event file found for session '{session}' "
                                f"and task '{task}' and run {run}."
                            )
                        elif len(event_file) > 1:
                            raise ValueError(
                                f"Multiple event files found for session '{session}' "
                                f"and task '{task}' "
                                f"and run {run}."
                            )
                        # convert event file to dataframe
                        event_df, conditions, condition_onset_offsets = (
                            self.events_to_df(
                                fp_event=event_file[0],
                                task=task,
                                session=session,
                                run=run,
                                tr=tr,
                            )
                        )
                    events.append(event_df)

                    # create scan metadata object
                    metadata = ScanMetadata(
                        label=task,
                        conditions=conditions,
                        tr=tr,
                        n_frames=fmri_data.shape[0],
                        session=session,
                        run=run,
                        scan_index=scan_indx,
                        condition_onset_offsets=condition_onset_offsets,
                    )
                    scan_metadata.append(metadata)

                    # increment scan index for next run
                    scan_indx += 1

        if verbose:
            print(f"Data loading complete for subject '{self.subject}'")

        # get unique conditions across all scans
        unique_conditions: list[str] = list(
            {cond for scan in scan_metadata for cond in scan.conditions}
        )
        return Dataset(
            fmri=fmri,
            events=events,
            scan_metadata=scan_metadata,
            subject=self.subject,
            normalize=normalize,
            task_conditions=unique_conditions,
        )

    def events_to_df(
        self, fp_event: str, task: str, session: str, run: int, tr: float
    ) -> tuple[pd.DataFrame, list[str], dict[str, tuple[float, float]]]:
        """
        Load BIDS-formatted event files as a pandas DataFrame.

        Parameters
        ----------
        fp_event : str
            The path to the event file.
        task: str
            Task label
        session : str
            The session identifier.
        run : int
            The run number.
        tr : float
            The repetition time (TR) of the fMRI acquisition.

        Returns
        -------
        pd.DataFrame
            The event data as a pandas DataFrame.
        list of str
            The list of conditions present in the event file.
        dict[str, tuple[float, float]]
            The onset and offset of each condition in TR units.
        """
        event_df = pd.read_csv(fp_event, delimiter="\t")
        event_df = event_df.sort_values(by="onset")
        # insert session column
        event_df.insert(0, "session", session)
        # insert task column
        event_df.insert(1, "task", task)
        # insert run column
        event_df.insert(2, "run", run)
        # handle multitask block grouping
        if self.dataset == "multitask":
            event_df = multitask_block_grouper(event_df)
            condition_onset_offsets = get_condition_onset_offsets(
                event_df,
                task_grouper_cols=["task"],
                tr=tr,
                task_col="task",
                offset_pad=5.0,
            )
        elif self.dataset == "language":
            # The BIDS task is the whole battery; trial types identify its blocks.
            condition_onset_offsets = get_condition_onset_offsets(
                event_df,
                task_grouper_cols=["trial_type"],
                tr=tr,
                task_col="trial_type",
                offset_pad=5.0,
            )
        else:
            raise ValueError(f"Unsupported dataset type: {self.dataset}")

        # filter out rest trials
        if self.dataset == "multitask":
            event_df = event_df[
                ~event_df["trial_type"].isin(
                    [MULTITASK_REST_LABEL_TASK_A, MULTITASK_REST_LABEL_TASK_B]
                )
            ]
        elif self.dataset == "language":
            event_df = event_df[event_df["trial_type"] != LANGUAGE_REST_LABEL_TASK]

        # Rest is not modeled or included in the condition-level score summary.
        for rest_label in (MULTITASK_REST_LABEL_TASK_A, MULTITASK_REST_LABEL_TASK_B):
            condition_onset_offsets.pop(rest_label, None)

        # get unique conditions from the event dataframe
        conditions = event_df["trial_type"].unique()

        return event_df, list(conditions), condition_onset_offsets

    def load_fmri(
        self,
        fp: str,
        normalize: bool = False,
        verbose: bool = True,
    ) -> np.ndarray:
        """
        Load the preprocessed fMRI data from a NIfTI file and return as a 2D numpy
        array (time by voxels).

        Parameters
        ----------
        fp : str
            NIfTI file path.
        normalize : bool, optional
            Whether to z-score the fMRI data across time, by default False.
        verbose : bool, optional
            Whether to print warnings during loading, by default True.

        Returns
        ---------
        np.ndarray

        """
        img = nib.load(fp)
        # check img type
        if not isinstance(img, nib.Nifti1Image):
            raise TypeError(
                f"Expected Nifti1Image for fMRI data. Got {type(img)} instead."
            )
        img_affine = img.affine
        mask_affine = getattr(self.mask, "affine", None)
        if (
            img_affine is None
            or mask_affine is None
            or not np.isfinite(img_affine).all()
            or not np.isfinite(mask_affine).all()
        ):
            raise ValueError(f"fMRI file {fp} or mask has a non-finite affine.")

        # Nilearn checks the mask grid; don't let it silently replace nonfinite data.
        data_2d = apply_mask(img, self.mask, ensure_finite=False)  # time x voxels

        if not np.isfinite(data_2d).all():
            raise ValueError(
                f"fMRI file {fp} contains non-finite values. Check mask or preprocessing outputs"
            )

        if normalize:
            data_2d = zscore(data_2d, axis=0)
            data_2d = np.array(data_2d)
            # check for the introduction of NaNs
            nan_mask = np.isnan(data_2d).any(axis=0)
            n_nan_voxels = nan_mask.sum()
            # print out any nulls
            if n_nan_voxels > 0 and verbose:
                print(
                    f"     Warning: z-scoring introduced {n_nan_voxels} NaN voxels. Will be filled with zero"
                )
            data_2d[np.isnan(data_2d)] = 0.0

        return data_2d

    def to_4d(self, fmri_data: np.ndarray) -> nib.Nifti1Image:
        """
        Unmask a 2D fMRI array (time x voxels) back to a 4D NIfTI using the provided mask.
        """
        fmri_4d_img = unmask(fmri_data, mask_img=self.mask)  # type: ignore
        assert isinstance(fmri_4d_img, nib.Nifti1Image), (
            "to_4d did not return a Nifti1Image."
        )
        return fmri_4d_img
