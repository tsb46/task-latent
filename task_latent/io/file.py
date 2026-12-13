"""
Class for iterating over fMRI data files in BIDS format.
"""

import re
from pathlib import Path
from typing import Literal

from bids import BIDSLayout, BIDSLayoutIndexer
from bids.layout import Query

from task_latent.constants import (
    EUSKALIBUR_DERIVATIVES_DIR,
    EUSKALIBUR_RAW_DIR,
    LANGUAGE_DERIVATIVES_DIR,
    LANGUAGE_RAW_DIR,
    MULTITASK_DERIVATIVES_DIR,
    MULTITASK_RAW_DIR,
    TR_EUSKALIBUR,
)


class FileMapper:
    """
    Maps file paths for a specific subject's fMRI data in BIDS dataset.
    """

    def __init__(
        self, dataset: Literal["multitask", "language", "euskalibur"], subject: str
    ):
        """
        Initialize the FileMapper for a specific subject.

        Parameters
        ----------
        dataset : {'multitask', 'language', 'euskalibur'}
            The dataset name.
        subject : str
            The subject identifier.
        """
        self.dataset = dataset
        self.subject = subject
        self._initialize_layout()

    def _initialize_layout(self) -> None:
        """Initialize or refresh the BIDS layout and cached subject metadata."""
        # initialize BIDS layout
        print("Initializing BIDS layout for subject:", self.subject)
        """
        Note, for IBC dataset: the filemapper class assumes that fmri and event files 
        are in a single BIDS directory structure.
        """
        # create ignore pattern for other subjects to speed up layout initialization
        indexer = BIDSLayoutIndexer(ignore=[re.compile(f"(sub-(?!{self.subject}).*/)")])
        # get data directories
        if self.dataset == "multitask":
            raw_dir = MULTITASK_RAW_DIR
            deriv_dir = MULTITASK_DERIVATIVES_DIR
        elif self.dataset == "language":
            raw_dir = LANGUAGE_RAW_DIR
            deriv_dir = LANGUAGE_DERIVATIVES_DIR
        elif self.dataset == "euskalibur":
            raw_dir = EUSKALIBUR_RAW_DIR
            deriv_dir = EUSKALIBUR_DERIVATIVES_DIR
        else:
            raise ValueError(
                "Dataset must be 'multitask', 'language', or 'euskalibur' for FileMapper."
            )
        # The BIDSLayout initialization can be slow, especially for large datasets, use the ignore pattern to speed it up
        self.layout = BIDSLayout(
            raw_dir,
            indexer=indexer,
            derivatives=deriv_dir,  # type: ignore
        )

        # get available subjects in the dataset
        self.available_subjects = self.layout.get_subjects()
        # check whether any subjects are found
        if not self.available_subjects:
            raise RuntimeError(
                f"No subjects found in BIDS directory: {raw_dir} or {deriv_dir}"
            )

        # check if subject is valid
        if self.subject not in self.available_subjects:
            raise ValueError(f"Subject '{self.subject}' not found in dataset.")
        # get the sessions for the subject
        self.sessions = self.layout.get_sessions(
            scope="derivatives", subject=self.subject
        )
        # get the tasks for the subject
        self.tasks = self.layout.get_tasks(scope="derivatives", subject=self.subject)
        # for the euskalbur dataset, we exclude the breath-hold task
        if self.dataset == "euskalibur" and "breathhold" in self.tasks:
            self.tasks.remove("breathhold")
        # create a nested dictionary to store iterations over tasks, sessions, and runs
        self._create_task_session_run_iter()

    def refresh_layout(self) -> None:
        """Rebuild the BIDS layout so newly created files can be discovered."""
        self._initialize_layout()

    def get_fmri_files(
        self,
        task: str,
        sessions: list[str] | None = None,
        preproc_type: Literal["orig", "final"] = "orig",
    ) -> list[str]:
        """
        Get the fMRI files from all sessions for a specific task. All fMRI files for the specified task
        and sessions will be returned, including all runs and phase encoding directions.

        Parameters
        ----------
        task : str
            The task identifier.
        sessions : list of str, optional
            The sessions to include. If None, all sessions are included.
        preproc_type : {'orig', 'final'}
            The type of fMRI files to retrieve. 'orig' returns files
            with the 'preproc' description (output of fMRIPrep preprocessing).
            'final' returns files with the 'preprocfinal' description
            (output of additional final preprocessing steps).

        Returns
        -------
        list of str
            A list of fMRI file paths.
        """
        # set description and extension based on preprocessing type
        extension = ".nii.gz"
        # set desc based on preproc_type
        if preproc_type == "orig":
            desc = "preproc"
        elif preproc_type == "final":
            desc = "preprocfinal"
        # if session is selected, ensure that it's valid
        if sessions is not None:
            for session in sessions:
                if session not in self.sessions:
                    raise ValueError(
                        f"Session '{session}' is not valid for subject '{self.subject}'."
                    )

        fmri_files = []
        for session in sessions if sessions is not None else self.sessions:
            files = self.get_session_fmri_files(
                session, task, desc=desc, extension=extension
            )
            fmri_files.extend(files)
        return fmri_files

    def get_event_files(
        self, task: str, sessions: list[str] | None = None
    ) -> list[list[tuple[str, str]]]:
        """
        Get the event files from all sessions for a specific task. All event files for the specified task
        and sessions will be returned, including all runs and phase encoding directions.

        Parameters
        ----------
        task : str
            The task identifier.
        sessions : list of str, optional
            The sessions to include. If None, all sessions are included.

        Returns
        -------
        list of list of tuple of str
            A nested list of onset and duration file path tuples (onset, duration) by session.
        """
        # if session is selected, ensure that it's valid
        if sessions is not None:
            for session in sessions:
                if session not in self.sessions:
                    raise ValueError(
                        f"Session '{session}' is not valid for subject '{self.subject}'."
                    )

        event_files = []
        for session in sessions if sessions is not None else self.sessions:
            files = self.get_session_event_files(session, task)
            event_files.append(files)
        return event_files

    def get_confound_files(
        self, task: str, sessions: list[str] | None = None
    ) -> list[str]:
        """
        Get the confound time series fMRIPrep output from all sessions for a specific task. For
        each session, all confound files for the specified task will be returned, including all
        runs and phase encoding directions.

        Parameters
        ----------
        task : str
            The task identifier.
        sessions : list of str, optional
            The sessions to include. If None, all sessions are included.

        Returns
        -------
        list of str
            A list of confound file paths.
        """
        # if session is selected, ensure that it's valid
        if sessions is not None:
            for session in sessions:
                if session not in self.sessions:
                    raise ValueError(
                        f"Session '{session}' is not valid for subject '{self.subject}'."
                    )

        confound_files = []
        for session in sessions if sessions is not None else self.sessions:
            files = self.get_session_confound_files(session, task)
            confound_files.extend(files)
        return confound_files

    def get_physio_files(
        self,
        task: str,
        sessions: list[str] | None = None,
    ) -> list[str]:
        """
        Get the physiological files from all sessions for a specific task.
        Physiological files are only available for the euskalibur dataset.

        Parameters
        ----------
        task : str
            The task identifier.
        sessions : list of str, optional
            The sessions to include. If None, all sessions are included.

        Returns
        -------
        list of str
            A list of physiological file paths.
        """
        # if session is selected, ensure that it's valid
        if sessions is not None:
            for session in sessions:
                if session not in self.sessions:
                    raise ValueError(
                        f"Session '{session}' is not valid for subject '{self.subject}'."
                    )

        physio_files = []
        for session in sessions if sessions is not None else self.sessions:
            files = self.get_session_physio_files(session, task)
            physio_files.extend(files)
        return physio_files

    @staticmethod
    def get_out_directory(fp: str) -> str:
        """
        Get the output directory for a specific file path.

        Parameters
        ----------
        fp : str
            The file path.

        Returns
        -------
        str
            The output directory path.
        """
        return str(Path(fp).parent)

    def get_sessions_task(self, task: str) -> list[str]:
        """
        Get the sessions available for a specific task.

        Parameters
        ----------
        task : str
            The task identifier.

        Returns
        -------
        list of str
            A list of session identifiers.
        """
        sessions = self.layout.get_sessions(subject=self.subject, task=task)
        return sessions

    def get_session_event_files(
        self,
        session: str,
        task: str,
        run: str | None = None,
        *,
        exact_run: bool = False,
    ) -> list[str] | list[list[tuple[str, str]]]:
        """
        Get the event files for a specific session and task.

        Parameters
        ----------
        session : str
            The session identifier.
        task : str
            The task identifier.
        run : str, optional
            The run identifier. If provided, only files for this run will be returned.
        exact_run : bool, optional
            If True and run is None, only return events without a run entity.
            Otherwise a None run returns events for all runs.

        Returns
        -------
        list of str | list of list[tuple[str, str]]
            List of event file paths or list of onset-duration file path tuples for AFNI events.
            For AFNI events, this will be a list of lists of onset-duration file path tuples:
            There is only one run for each session-task combination in the Euskalibur dataset, so the
            outer list will contain a single element:
            [[("onset_file", "duration_file"), ...]]

        """
        if self.dataset == "euskalibur":
            return [self._get_event_files_afni(session, task, run, exact_run=exact_run)]

        # .get() doesn't return files if run is None, so we handle both cases
        if run is None and not exact_run:
            bids_files = self.layout.get(
                scope="raw",
                subject=self.subject,
                session=session,
                task=task,
                suffix="events",
                extension=".tsv",
            )
        else:
            bids_files = self.layout.get(
                scope="raw",
                subject=self.subject,
                session=session,
                task=task,
                suffix="events",
                extension=".tsv",
                run=Query.NONE if run is None else run,
            )
        filenames = [f.path for f in bids_files]

        return filenames

    def _get_event_files_afni(
        self,
        session: str,
        task: str,
        run: str | None = None,
        *,
        exact_run: bool = False,
    ) -> list[tuple[str, str]]:
        """
        Get the onset and duration AFNI event files for a specific session and task.
        Euskalibur dataset event files are stored as AFNI-compatible onset and duration files.

        Onset and duration files are separated by task conditions, so multiple files may be returned
        for a single session and task combination.

        Parameters
        ----------
        session : str
            The session identifier.
        task : str
            The task identifier.
        run : str, optional
            The run identifier. If provided, only files for this run will be returned.
        exact_run : bool, optional
            If True and run is None, only return events without a run entity.
            Otherwise a None run returns events for all runs.

        Returns
        -------
        list of tuple of str
            List of AFNI event file paths, each represented as a tuple of (onset_file, duration_file).
        """
        if exact_run and run is None:
            bids_files_onset = self.layout.get(
                subject=self.subject,
                session=session,
                task=task,
                suffix="onset",
                extension=".1D",
            )
        else:
            bids_files_onset = self.layout.get(
                subject=self.subject,
                session=session,
                task=task,
                suffix="onset",
                extension=".1D",
                run=Query.NONE if run is None else run,
            )
        fp_onsets = [f.path for f in bids_files_onset]
        # for the simon task, no duration files are provided for congruent/incongruent events
        # so we will return None for duration files
        if task == "simon":
            fp_durations = [""] * len(bids_files_onset)
        else:
            if exact_run and run is None:
                bids_files_duration = self.layout.get(
                    subject=self.subject,
                    session=session,
                    task=task,
                    suffix="duration",
                    extension=".1D",
                )
            else:
                bids_files_duration = self.layout.get(
                    subject=self.subject,
                    session=session,
                    task=task,
                    suffix="duration",
                    extension=".1D",
                    run=Query.NONE if run is None else run,
                )
            fp_durations = [f.path for f in bids_files_duration]

        return list(zip(fp_onsets, fp_durations))

    def get_session_fmri_files(
        self,
        session: str,
        task: str,
        run: str | None = None,
        desc: Literal["preproc", "preprocfinal"] | None = "preproc",
        extension: str = ".nii.gz",
    ) -> list[str]:
        """
        Get the fMRI files for a specific session and task.

        Parameters
        ----------
        session : str
            The session identifier.
        task : str
            The task identifier.
        run : str, optional
            The run identifier. If provided, only files for this run will be returned.
        desc : Literal['preproc', 'preprocfinal'] | None, optional
            The description entity to filter files. Defaults to 'preproc' for
            the output of fMRIPrep preprocessing. Use 'preprocfinal' for
            files that have undergone additional (final) preprocessing steps. Note,
            surface files do not have a description entity in fMRIPrep output,
        extension : str
            The file extension to filter files. Defaults to '.nii.gz' for
            volumetric fMRI files.

        Returns
        -------
        list of str
            A list of fMRI file paths.
        """
        # .get() doesn't return files if run is None
        if run is None:
            bids_files = self.layout.get(
                scope="derivatives",
                subject=self.subject,
                session=session,
                task=task,
                suffix="bold",
                extension=extension,
                desc=desc,
            )
        else:
            bids_files = self.layout.get(
                scope="derivatives",
                subject=self.subject,
                session=session,
                task=task,
                suffix="bold",
                extension=extension,
                run=run,
                desc=desc,
            )

        filenames = [f.path for f in bids_files]

        return filenames

    def get_session_confound_files(
        self,
        session: str,
        task: str,
        run: str | None = None,
    ) -> list[str]:
        """
        Get the confound time series fMRIPrep output file paths for a specific session and task.

        Parameters
        ----------
        session : str
            The session identifier.
        task : str
            The task identifier.
        run : str, optional
            The run identifier. If provided, only files for this run will be returned.

        Returns
        -------
        list of str
            A list of confound file paths.
        """
        # .get() doesn't return files if run is None, so we handle both cases
        if run is None:
            bids_files = self.layout.get(
                scope="derivatives",
                subject=self.subject,
                session=session,
                task=task,
                suffix="timeseries",
                desc="confounds",
                extension=".tsv",
            )
        else:
            bids_files = self.layout.get(
                scope="derivatives",
                subject=self.subject,
                session=session,
                task=task,
                suffix="timeseries",
                desc="confounds",
                extension=".tsv",
                run=run,
            )

        filenames = [f.path for f in bids_files]

        return filenames

    def get_session_physio_files(
        self,
        session: str,
        task: str,
        run: str | None = None,
    ) -> list[str]:
        """
        Get the physiological file paths for a specific session and task.
        Physiological files are only available for the euskalibur dataset.

        Parameters
        ----------
        session : str
            The session identifier.
        task : str
            The task identifier.
        run : str, optional
            The run identifier. If provided, only files for this run will be returned.

        Returns
        -------
        list of str
            A list of physiological file paths.
        """
        bids_files = self.layout.get(
            scope="derivatives",
            subject=self.subject,
            session=session,
            task=task,
            suffix="physio",
            extension=".tsv.gz",
            run=run,
        )
        filenames = [f.path for f in bids_files]
        return filenames

    def get_tr(self, task: str) -> float:
        """
        Get the repetition time (TR) for a specific task.

        Parameters
        ----------
        task : str
            The task identifier.

        Returns
        -------
        float
            The repetition time (TR) in seconds.
        """
        # TODO: Reorganize Euskalbir bids directory structure to make TR retrieval consistent with other datasets
        if self.dataset == "euskalibur":
            return TR_EUSKALIBUR

        tr = self.layout.get_tr(
            derivatives=True,
            subject=self.subject,
            task=task,
            desc="preproc",
        )
        return tr

    def _create_task_session_run_iter(self) -> None:
        """
        Create a nested dictionary to store iterations over tasks, sessions, and runs.
        The structure is: {task: {session: [run, ...]}}
        """
        self.tasks_iter = {}
        for task in self.tasks:
            self.tasks_iter[task] = {}
            # get sessions for task
            task_sessions = self.layout.get_sessions(
                scope="derivatives", subject=self.subject, task=task
            )
            for session in task_sessions:
                found_files = self.layout.get(
                    scope="derivatives",
                    subject=self.subject,
                    session=session,
                    task=task,
                    suffix="bold",
                    desc="preprocfinal",
                    extension=".nii.gz",
                )
                if not found_files:
                    continue
                runs = [f.get_entities().get("run") for f in found_files]
                if None in runs and len(runs) != 1:
                    raise ValueError(
                        f"Ambiguous runless preprocfinal BOLD files for subject "
                        f"'{self.subject}', session '{session}', task '{task}'."
                    )
                self.tasks_iter[task][session] = sorted(set(runs), key=str)
