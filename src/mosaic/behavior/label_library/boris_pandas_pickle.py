"""
BORIS Pandas DataFrame pickle label converter.

BORIS (Behavioral Observation Research Interactive Software) can export
behavioral observations as a Pandas DataFrame saved with pickle. This format
preserves all data types and structure from the aggregated events export.

The pickle format contains the same data as the aggregated CSV/TSV export,
but with proper Python data types (datetime, float, etc.) already applied.

A pickle loads by unpickling, which can run code, so this converter reads one only
when ``MOSAIC_TRUST_PICKLED_FILES=1`` says the files are trusted. Otherwise export
the aggregated CSV/TSV from BORIS and convert it with ``boris_aggregated_csv``.

Expected structure:
    DataFrame with columns including:
    - Observation id (str)
    - Observation date (datetime or str)
    - Description (str)
    - Media file (str)
    - Total length (float)
    - FPS (float)
    - Subject (str)
    - Behavior (str)
    - Behavioral category (str)
    - Modifiers (empty if none) (str)
    - Behavior type (str): "STATE" or "POINT"
    - Start (s) (float)
    - Stop (s) (float)
    - Duration (s) (float or NaN for point events)
    - Comment start (str)
    - Comment stop (str)
    - [Independent variables columns]

References:
    BORIS User Guide: http://www.boris.unito.it/user_guide/export_events/
    GitHub: https://github.com/olivierfriard/BORIS
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd

from mosaic.behavior.label_library._boris_descriptions import (
    BACKGROUND_LABEL_DESCRIPTION,
    BEHAVIOR_COL_DESCRIPTION,
    BEHAVIOR_TYPE_COL_DESCRIPTION,
    CATEGORY_COL_DESCRIPTION,
    CATEGORY_COL_UNWIRED,
    FPS_COL_DESCRIPTION,
    FPS_DESCRIPTION,
    INCLUDE_POINT_EVENTS_DESCRIPTION,
    MODIFIERS_COL_DESCRIPTION,
    NO_FOCAL_SUBJECT_NAME_DESCRIPTION,
    OBSERVATION_COL_DESCRIPTION,
    PAIR_BEHAVIORS_DESCRIPTION,
    START_COL_DESCRIPTION,
    STOP_COL_DESCRIPTION,
    SUBJECT_COL_DESCRIPTION,
    SUBJECT_ID_MAP_DESCRIPTION,
)
from mosaic.core.annotations.readers.scored_events import NO_FOCAL_SUBJECT
from mosaic.core.helpers import to_safe_name
from mosaic.behavior.label_library._boris_events import (
    BORIS_COLUMNS,
    boris_records_by_sequence,
    boris_sparse_events,
    name_missing_subjects,
)
from mosaic.behavior.label_library._event_frames import EventFrames
from mosaic.core.label_converter import (
    ClockedLabelConverter,
    TrackClock,
    LabelConvertParams,
    LabelEntry,
    entry_group,
)
from mosaic.core.params import Declared
from mosaic.core.track_library.safe_load import (
    PickledFormatNotTrustedError,
    load_pickled_dataframe,
)


class BorisPandasPickleParams(LabelConvertParams):
    """Parameters for the BORIS Pandas pickle converter.

    Every field but ``category_col`` changes the parsed labels -- the frame
    rate, the subject to individual-ID mapping, which behaviors are treated as
    symmetric pairs, the background label, and the column names read from the
    export. ``category_col`` is read by no converter and changes nothing, and it
    is hashed with the rest. ``group_from`` (on the base) is entry policy and is
    excluded from identity.
    """

    fps: Annotated[
        float | None, Declared(FPS_DESCRIPTION, descriptive_name="Frame rate")
    ] = None
    subject_id_map: Annotated[
        dict[str, int] | None,
        Declared(
            SUBJECT_ID_MAP_DESCRIPTION, descriptive_name="Numeric ID of each subject"
        ),
    ] = None
    pair_behaviors: Annotated[
        list[str] | None,
        Declared(
            PAIR_BEHAVIORS_DESCRIPTION,
            descriptive_name="Behaviors with two individuals",
        ),
    ] = None
    background_label: Annotated[
        str,
        Declared(
            BACKGROUND_LABEL_DESCRIPTION, descriptive_name="Label for no behavior"
        ),
    ] = "none"
    no_focal_subject_name: Annotated[
        str,
        Declared(
            NO_FOCAL_SUBJECT_NAME_DESCRIPTION,
            descriptive_name="Name for no focal subject",
        ),
    ] = NO_FOCAL_SUBJECT
    include_point_events: Annotated[
        bool,
        Declared(
            INCLUDE_POINT_EVENTS_DESCRIPTION, descriptive_name="Include point events"
        ),
    ] = True
    observation_col: Annotated[
        str,
        Declared(OBSERVATION_COL_DESCRIPTION, descriptive_name="Observation column"),
    ] = BORIS_COLUMNS.observation
    subject_col: Annotated[
        str, Declared(SUBJECT_COL_DESCRIPTION, descriptive_name="Subject column")
    ] = BORIS_COLUMNS.subject
    behavior_col: Annotated[
        str, Declared(BEHAVIOR_COL_DESCRIPTION, descriptive_name="Behavior column")
    ] = BORIS_COLUMNS.behavior
    start_col: Annotated[
        str, Declared(START_COL_DESCRIPTION, descriptive_name="Start time column")
    ] = BORIS_COLUMNS.start
    stop_col: Annotated[
        str, Declared(STOP_COL_DESCRIPTION, descriptive_name="Stop time column")
    ] = BORIS_COLUMNS.stop
    behavior_type_col: Annotated[
        str,
        Declared(
            BEHAVIOR_TYPE_COL_DESCRIPTION, descriptive_name="Behavior type column"
        ),
    ] = BORIS_COLUMNS.behavior_type
    fps_col: Annotated[
        str, Declared(FPS_COL_DESCRIPTION, descriptive_name="Frame rate column")
    ] = "FPS"
    category_col: Annotated[
        str,
        Declared(
            CATEGORY_COL_DESCRIPTION,
            unwired=CATEGORY_COL_UNWIRED,
            descriptive_name="Behavioral category column",
        ),
    ] = "Behavioral category"
    modifiers_col: Annotated[
        str, Declared(MODIFIERS_COL_DESCRIPTION, descriptive_name="Modifiers column")
    ] = BORIS_COLUMNS.modifiers


class BorisPandasPickleConverter(ClockedLabelConverter[BorisPandasPickleParams]):
    """
    Convert BORIS Pandas DataFrame pickle to behavior dataset format.

    This converter processes BORIS pickle exports created with:
        df.to_pickle('filename.pkl')

    The pickle format contains the same aggregated event data as CSV/TSV
    exports but with preserved data types (datetime, float, etc.). A pickle
    loads by unpickling, which can run code, so the converter reads one only
    when ``MOSAIC_TRUST_PICKLED_FILES=1`` is set; without it the file is
    refused, and the aggregated CSV/TSV export loads through
    ``boris_aggregated_csv`` instead.
    Outputs individual_pair_v1 format with explicit individual IDs.

    The converter:
    1. Loads the Pandas DataFrame from pickle
    2. Auto-detects FPS from the DataFrame or uses provided parameter
    3. Groups events by observation and subject
    4. Converts time-based events to sparse event format
    5. Creates one sequence per (observation, subject) combination
    6. Assigns individual IDs based on subject_id_map

    BORIS Subject Handling:
    - If subject_id_map provided: Maps subject names to numeric IDs
    - Individual behaviors: [subject_id, -1]
    - Pair behaviors (in pair_behaviors list): [id1, id2] and [id2, id1] (symmetric),
      where id2 is the subject that the event's modifiers name. An event whose
      modifiers name no other subject of the observation, or several, is refused,
      as is one whose subject or partner is missing from subject_id_map.
    - "No focal subject": [-1, -1] (scene-level labels)

    Usage
    -----
    >>> # Individual behaviors with subject mapping; a trophallaxis event's
    >>> # Modifiers column names the partner, such as "bee_1"
    >>> dataset.convert_all_labels(
    ...     kind="behavior",
    ...     source_format="boris_pandas_pickle",
    ...     subject_id_map={"bee_0": 0, "bee_1": 1, "bee_2": 2},
    ...     pair_behaviors=["trophallaxis"],  # Written to both partners
    ... )
    >>>
    >>> # Scene-level labels (no focal subject)
    >>> dataset.convert_all_labels(
    ...     kind="behavior",
    ...     source_format="boris_pandas_pickle",
    ...     # No subject_id_map: treats all as scene-level
    ... )
    """

    # ============ REGISTRATION ATTRIBUTES ============
    src_format = "boris_pandas_pickle"
    label_kind = "behavior"
    label_format = "individual_pair_v1"
    # 0.2: the background is id 0 even when it occurs in the data, and the file
    # records it as ``background_id``, so a frame without an event reads as it.
    # 0.6: an event of a ``pair_behaviors`` behavior is written as ``[s, p]`` and
    # ``[p, s]``, its partner read from the modifiers.
    version = "0.6"
    Params = BorisPandasPickleParams

    def convert(
        self,
        src_path: Path,
        params: BorisPandasPickleParams,
        raw_row: Mapping[str, object],
        clock: TrackClock | None = None,
    ) -> list[LabelEntry]:
        """
        Convert BORIS Pandas pickle to per-sequence behavior labels.

        Args:
            src_path: Path to the BORIS pickle file (.pkl).
            params: Typed conversion parameters.
            raw_row: The ``labels_raw/index.csv`` row, carrying the group hint
                and the source md5.

        Returns:
            One :class:`LabelEntry` per (observation, subject) sequence.

        Raises:
            PickledFormatNotTrustedError: If pickled files are not trusted.
            ValueError: If the file is not a BORIS DataFrame pickle.
        """
        # Load BORIS DataFrame from pickle
        try:
            df = load_pickled_dataframe(
                src_path, "BORIS pickle", "the BORIS aggregated CSV/TSV export"
            )
        except PickledFormatNotTrustedError:
            raise
        except Exception as e:
            raise ValueError(f"Failed to load BORIS pickle file: {e}")

        if not isinstance(df, pd.DataFrame):
            raise ValueError(
                f"Expected DataFrame in pickle file, got {type(df)}. "
                f"File may not be a BORIS export."
            )

        # Validate required columns
        required_cols = [
            params.observation_col,
            params.subject_col,
            params.behavior_col,
            params.start_col,
            params.stop_col,
        ]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"BORIS DataFrame missing required columns: {missing}\n"
                f"Available columns: {list(df.columns)}"
            )

        # Auto-detect FPS if not provided
        fps = params.fps
        if fps is None:
            if params.fps_col in df.columns:
                fps_values = df[params.fps_col].dropna().unique()
                if len(fps_values) == 0:
                    raise ValueError("FPS column exists but contains no valid values")
                elif len(fps_values) > 1:
                    print(
                        f"Warning: Multiple FPS values found: {fps_values}. Using first: {fps_values[0]}"
                    )
                fps = float(fps_values[0])
            else:
                raise ValueError(
                    f"FPS not provided and '{params.fps_col}' column not found in DataFrame. "
                    f"Please specify fps parameter."
                )

        print(f"Using FPS: {fps}")

        # Build label map from unique behaviors. The background is always id 0,
        # whether or not it occurs in the data: sorted among the behaviors it took
        # an alphabetical id, which a reader assuming 0 read as a behavior.
        background = params.background_label
        unique_behaviors = [background] + [
            b
            for b in sorted(df[params.behavior_col].dropna().unique())
            if b != background
        ]

        label_map = {i: name for i, name in enumerate(unique_behaviors)}
        label_name_to_id = {name: i for i, name in label_map.items()}

        # Determine group name
        group_val = entry_group(params.group_from, raw_row, "")

        # Group by observation and subject
        obs_col = params.observation_col
        subj_col = params.subject_col

        # Handle NaN in subject column (treat as no focal subject)
        df[subj_col] = name_missing_subjects(df[subj_col], params.no_focal_subject_name)

        records = boris_records_by_sequence(df, params)

        entries: list[LabelEntry] = []

        # Process each (observation, subject) combination as a sequence
        for (obs_id, subject), _ in df.groupby([obs_col, subj_col]):
            # Create sequence identifier
            # Format: observation_id__subject_name
            obs_safe = to_safe_name(str(obs_id))
            subj_safe = to_safe_name(str(subject))
            seq_val = f"{obs_safe}__{subj_safe}"

            # Convert events to sparse individual_pair_v1 format
            event_frames, event_labels, individual_ids = boris_sparse_events(
                records.get((str(obs_id), str(subject)), []),
                label_name_to_id,
                EventFrames(fps, clock, group_val, seq_val),
                params,
            )

            # Build npz payload
            label_ids = np.array(list(label_map.keys()), dtype=np.int32)
            label_names = np.array(list(label_map.values()), dtype=object)

            payload: dict[str, object] = {
                "group": group_val,
                "sequence": seq_val,
                "sequence_key": seq_val,
                "label_format": "individual_pair_v1",
                "frames": event_frames,
                "labels": event_labels,
                "individual_ids": individual_ids,
                "label_ids": label_ids,
                "label_names": label_names,
                "background_id": np.int32(label_name_to_id[background]),
                "source_observation": str(obs_id),
                "source_subject": str(subject),
                "fps": float(fps),
            }

            n_frames = int(np.max(event_frames) + 1) if len(event_frames) > 0 else 0

            entries.append(
                LabelEntry(
                    group=group_val,
                    sequence=seq_val,
                    payload=payload,
                    n_frames=n_frames,
                    label_ids=tuple(int(i) for i in label_map.keys()),
                    label_names=tuple(str(n) for n in label_map.values()),
                )
            )

        return entries

    def get_metadata(self) -> dict[str, object]:
        """Return metadata for dataset.meta."""
        return {
            "source_format": "BORIS Pandas Pickle",
        }
