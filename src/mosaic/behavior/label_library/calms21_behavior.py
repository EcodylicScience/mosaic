"""CalMS21 behavior label converter."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from mosaic.core.helpers import UNLABELED
from mosaic.core.label_converter import (
    LabelConvertParams,
    LabelConverter,
    LabelEntry,
    entry_group,
)
from mosaic.core.params import Declared
from mosaic.core.track_library.calms21 import calms21_entry_name

# The CalMS21 behavior vocabulary. Lived in ``dataset.py`` and was imported back
# here across the converter/dataset boundary; it is CalMS21-specific data, so it
# lives with the converter that owns it, and nothing imports ``dataset`` to read
# it any more.
BEHAVIOR_LABEL_MAP = {
    0: "attack",
    1: "investigation",
    2: "mount",
    3: "other_interaction",
}

# The ``metadata.vocab`` of a Task 1 sequence, which BEHAVIOR_LABEL_MAP names.
_TASK1_VOCABULARY = {"attack": 0, "investigation": 1, "mount": 2, "other": 3}

# A Task 3 sequence records the one behavior it labels beside this background,
# for example ``{"approach": 1, "other": 0}``.
_BACKGROUND_NAME = "other"
_BEHAVIOR_KIND = "behavior"


class _SequenceMetadata(BaseModel):
    """The part of a sequence's ``metadata`` that names its behaviors."""

    model_config = ConfigDict(extra="ignore")

    vocab: dict[str, int] | None = None


def _vocabulary(seq_key: str, seq_dict: Mapping[str, object]) -> dict[str, int] | None:
    """The ``metadata.vocab`` of one sequence, ``None`` when it records none.

    Raises:
        ValueError: The vocabulary is not a mapping of names to integer ids.
    """
    metadata = seq_dict.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    try:
        return _SequenceMetadata.model_validate(metadata).vocab
    except ValidationError as error:
        msg = (
            f"CalMS21 sequence {seq_key!r} records a metadata.vocab that does not "
            f"map behavior names to integer ids: {error.errors()[0]['msg']}."
        )
        raise ValueError(msg) from error


def _one_behavior(vocab: Mapping[str, int]) -> str | None:
    """The behavior that *vocab* names beside the background, ``None`` when it is not one."""
    others = [name for name in vocab if name != _BACKGROUND_NAME]
    if len(vocab) != 2 or vocab.get(_BACKGROUND_NAME) != 0 or len(others) != 1:
        return None
    [name] = others
    if vocab[name] != 1 or name.lower() == _BEHAVIOR_KIND:
        return None
    return name.lower()


def _sequence_kind(seq_key: str, seq_dict: Mapping[str, object]) -> str:
    """The label kind that the sequence *seq_key* belongs to.

    A sequence that records no vocabulary, or the Task 1 one, is a ``behavior``
    sequence. A sequence that labels one behavior beside the background belongs
    to the kind that the behavior names.

    Raises:
        ValueError: The vocabulary is neither, so no kind names it.
    """
    vocab = _vocabulary(seq_key, seq_dict)
    if vocab is None or vocab == _TASK1_VOCABULARY:
        return _BEHAVIOR_KIND
    behavior = _one_behavior(vocab)
    if behavior is None:
        msg = (
            f"CalMS21 sequence {seq_key!r} records the vocabulary {vocab}, which "
            "is neither one behavior beside 'other' (ids 1 and 0) nor the Task 1 "
            f"vocabulary {_TASK1_VOCABULARY}. Name its ids in a converter of "
            "their own rather than guessing them."
        )
        raise ValueError(msg)
    return behavior


def _kind_vocabulary(kind: str) -> dict[int, str]:
    """The class ids of *kind*, each with its name."""
    if kind == _BEHAVIOR_KIND:
        return dict(BEHAVIOR_LABEL_MAP)
    return {0: _BACKGROUND_NAME, 1: kind}


def _load_calms21(path: Path):
    """Load a CalMS21 file (.npy or .json)."""
    from mosaic.core.track_library.helpers import load_calms21

    return load_calms21(path)


_RESIDENT_ID_DESCRIPTION = (
    "The individual ID assigned to the resident in each directed pair interaction."
)

_INTRUDER_ID_DESCRIPTION = (
    "The individual ID assigned to the intruder in each directed pair interaction."
)


class CalMS21BehaviorParams(LabelConvertParams):
    """Parameters for the CalMS21 behavior converter.

    Both fields change the labels, so both are hashed. ``group_from`` (on the
    base) is entry policy and is not.
    """

    resident_id: Annotated[
        int, Declared(_RESIDENT_ID_DESCRIPTION, descriptive_name="ID of the resident")
    ] = 0
    intruder_id: Annotated[
        int, Declared(_INTRUDER_ID_DESCRIPTION, descriptive_name="ID of the intruder")
    ] = 1


class CalMS21BehaviorConverter(LabelConverter[CalMS21BehaviorParams]):
    """Convert CalMS21 npy/json behavior annotations to the behavior format.

    CalMS21 files contain nested structure: group -> sequence -> annotations.
    This converter extracts per-frame behavior labels and converts them to
    ``individual_pair_v1`` format with explicit individual IDs. CalMS21 behaviors
    (attack, investigation, mount, other_interaction) are directed pair
    interactions between resident (ID=0) and intruder (ID=1), implicitly
    resident -> intruder.

    The ``behavior`` kind holds the sequences of Task 1 and Task 2, which record
    the Task 1 vocabulary or none, under the names of ``BEHAVIOR_LABEL_MAP``. A
    Task 3 sequence labels one behavior beside ``other``, in its
    ``metadata.vocab``, and converts under the kind that its behavior names, such
    as ``approach``, with the ids 0 (``other``) and 1 (the behavior). One kind
    therefore never holds two meanings of an id. A kind that no sequence of the
    selected files belongs to is refused while it holds no labels, and a sequence
    whose vocabulary is neither of the two is refused.

    A ``.npy`` source is a pickled dict and loads only with
    ``MOSAIC_TRUST_PICKLED_FILES=1``; a refused file fails the whole conversion.
    The original ``.json`` always loads.
    """

    # Reads a ``.json`` file too, for datasets that declared one under this name
    # before ``calms21_json`` existed. A new source names the format of its file.
    src_format = "calms21_npy"
    label_kind = "behavior"
    label_format = "individual_pair_v1"
    # 0.2: entry names are compound (``task1__test__m``) rather than slash paths,
    # matching what ``Calms21Converter`` has emitted since its own 0.2. The labels
    # are otherwise identical, but a variant's identity covers what it emits, and
    # this changed the entry keys and therefore the filenames.
    # 0.3: the file records ``background_id = -1``. Every CalMS21 class is a
    # behavior, so a row no event matches -- the intruder-focal row of a pair --
    # is unlabeled rather than class 0.
    # 0.4: the names come from each sequence's own vocabulary. A one-behavior
    # sequence leaves ``behavior`` for the kind of its behavior, so the labels of
    # a ``behavior`` variant change for a file that holds one.
    version = "0.4"
    Params = CalMS21BehaviorParams
    data_named_kinds = True

    def convert(
        self,
        src_path: Path,
        params: CalMS21BehaviorParams,
        raw_row: Mapping[str, object],
    ) -> list[LabelEntry]:
        """Read one CalMS21 file into one :class:`LabelEntry` per sequence."""
        nested = _load_calms21(src_path)
        entries: list[LabelEntry] = []

        vocabulary = _kind_vocabulary(self.produced_kind)
        label_ids = np.array(list(vocabulary.keys()), dtype=int)
        label_names = np.array(list(vocabulary.values()), dtype=object)

        group_from = params.group_from

        for group_name, seqs in nested.items():
            group_val_infile = str(group_name or "")
            group_val = entry_group(group_from, raw_row, group_val_infile)

            for seq_key, seq_dict in seqs.items():
                if "annotations" not in seq_dict:
                    continue
                sequence_kind = _sequence_kind(str(seq_key), seq_dict)
                self.found_kinds.add(sequence_kind)
                if sequence_kind != self.produced_kind:
                    continue

                dense_labels = np.asarray(seq_dict["annotations"])
                if dense_labels.ndim > 1:
                    # Multi-annotator case: take the first column.
                    dense_labels = dense_labels[:, 0]
                dense_labels = dense_labels.astype(int, copy=False)

                # All CalMS21 labels are meaningful behaviors -- there is no
                # background label to exclude -- so every frame is an event.
                event_frames = np.arange(len(dense_labels), dtype=np.int32)
                event_labels = dense_labels.astype(np.int32)

                # Each event is a directed pair [resident, intruder].
                n_events = len(event_frames)
                individual_ids = np.full(
                    (n_events, 2),
                    [params.resident_id, params.intruder_id],
                    dtype=np.int32,
                )

                # The same flattening ``Calms21Converter.enumerate_sequences``
                # applies. Two reasons it is not optional: ``write_labels_row``
                # runs an entry name through ``validate_entry_name``, which
                # rejects the ``/`` a raw CalMS21 id carries -- so the raw form
                # did not merely mismatch, it raised -- and the tracks side has
                # emitted the compound spelling since its 0.2, so anything else
                # here is a label that no track table can be joined to.
                # ``sequence_key`` keeps the raw id, which is still the key
                # inside the source file.
                seq_val = calms21_entry_name(str(seq_key))
                payload: dict[str, object] = {
                    "group": group_val,
                    "sequence": seq_val,
                    "sequence_key": str(seq_key),
                    "label_format": self.label_format,
                    "frames": event_frames,
                    "labels": event_labels,
                    "individual_ids": individual_ids,
                    "label_ids": label_ids,
                    "label_names": label_names,
                    "background_id": np.int32(UNLABELED),
                }
                if (
                    group_from == "filename"
                    and group_val_infile
                    and group_val_infile != group_val
                ):
                    payload["source_group"] = group_val_infile

                entries.append(
                    LabelEntry(
                        group=group_val,
                        sequence=seq_val,
                        payload=payload,
                        n_frames=int(dense_labels.shape[0]),
                        label_ids=tuple(vocabulary),
                        label_names=tuple(vocabulary.values()),
                    )
                )

        return entries

    def get_metadata(self) -> dict[str, object]:
        """CalMS21-specific metadata for ``dataset.meta['labels'][kind]``."""
        vocabulary = _kind_vocabulary(self.produced_kind)
        return {
            "label_ids": list(vocabulary.keys()),
            "label_names": list(vocabulary.values()),
        }


class CalMS21JsonBehaviorConverter(CalMS21BehaviorConverter):
    """The same conversion, declared for the ``.json`` spelling of a CalMS21 file.

    ``Calms21Converter`` and ``Calms21JsonConverter`` split the tracks of the two
    spellings the same way: a labels variant names the format it read, so the
    source of a ``.json`` file declares ``calms21_json`` in both registries.
    """

    src_format = "calms21_json"
