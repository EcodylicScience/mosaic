"""Model references that are not a single weights file.

A Lightning Pose model is a directory, a SLEAP top-down model is an ordered pair
of them, and TREx's visual-identification weights are an extensionless prefix for
a file that does have an extension. ``resolve_model`` understood exactly one of
those four shapes -- the file -- so the other three were either reimplemented
privately per tracker or, in the prefix case, simply broken.

These cover the shapes themselves. That no *existing* identifier moved while they
were added is a separate claim, pinned by value in ``test_model_digest.py`` and
by the frozen corpus in ``test_op_identity_golden.py``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.models import model_run_root
from mosaic.tracking.model_refs import (
    MODEL_KINDS,
    embedding_dim,
    model_id_for_ref,
    resolve_model,
    resolve_model_set,
    spec_for,
)

from mosaic.tracking.sleap.exports import SleapExportSidecar

from tests.helpers import (
    make_dataset,
    register_trained_model,
    write_litpose_model,
    write_sleap_export,
    write_sleap_model,
)


# --- directory-shaped artifacts ---------------------------------------------


def test_a_directory_resolves_to_its_declared_files(tmp_path: Path) -> None:
    model = write_litpose_model(tmp_path / "lp")
    resolved = resolve_model_set(None, [str(model)], "litpose")

    assert resolved.path == model, "a directory model is handed to the tool whole"
    assert [p.name for p in resolved.significant_files] == ["config.yaml", "best.ckpt"]
    assert resolved.model_type == "heatmap"


def test_a_directory_is_named_by_content_not_location(tmp_path: Path) -> None:
    here = write_litpose_model(tmp_path / "here")
    there = write_litpose_model(tmp_path / "there")
    other = write_litpose_model(tmp_path / "other", weights=b"different")

    assert (
        resolve_model_set(None, [str(here)], "litpose").model_id
        == resolve_model_set(None, [str(there)], "litpose").model_id
    )
    assert (
        resolve_model_set(None, [str(here)], "litpose").model_id
        != resolve_model_set(None, [str(other)], "litpose").model_id
    )


def test_what_a_tool_writes_back_is_not_part_of_the_model(tmp_path: Path) -> None:
    """The rule the whole spec exists to enforce.

    Lightning Pose writes ``video_preds/`` into the directory it was loaded from.
    Under a whole-tree digest the model would stop matching its own cached output
    the moment inference ran, which is the failure mode "identity reads only
    declared roles" is there to make impossible.
    """
    model = write_litpose_model(tmp_path / "lp")
    before = resolve_model_set(None, [str(model)], "litpose").model_id

    (model / "video_preds").mkdir()
    (model / "video_preds" / "clip.csv").write_text("scorer,bodypart,coord\n")
    (model / "predictions.csv").write_text("anything\n")
    version = next(model.rglob("version_0"))
    (version / "events.out.tfevents.1").write_bytes(b"\x00\x01")

    assert resolve_model_set(None, [str(model)], "litpose").model_id == before


def test_a_file_handed_to_a_directory_kind_is_refused(tmp_path: Path) -> None:
    weights = tmp_path / "best.ckpt"
    weights.write_bytes(b"w")
    with pytest.raises(NotADirectoryError):
        _ = resolve_model_set(None, [str(weights)], "litpose")


# --- ordered sets -----------------------------------------------------------


def test_an_ordered_pair_carries_both_artifacts(tmp_path: Path) -> None:
    centroid = write_sleap_model(tmp_path / "centroid", b"centroid", head="centroid")
    instance = write_sleap_model(
        tmp_path / "instance", b"instance", head="centered_instance"
    )

    resolved = resolve_model_set(None, [str(centroid), str(instance)], "sleap")
    assert resolved.paths == [centroid, instance], "order is the caller's, preserved"
    assert len(resolved.significant_files) == 2
    assert resolved.model_type == "centroid", "provenance from the first that has one"
    assert resolved.model_types == ("centroid", "centered_instance")


def test_each_artifact_of_a_set_reports_its_own_model_type(tmp_path: Path) -> None:
    unconfigured = write_sleap_model(tmp_path / "unconfigured", b"unconfigured")
    instance = write_sleap_model(
        tmp_path / "instance", b"instance", head="centered_instance"
    )

    resolved = resolve_model_set(None, [str(unconfigured), str(instance)], "sleap")

    assert resolved.model_types == ("", "centered_instance")
    assert resolved.model_type == "centered_instance"


def test_the_order_of_an_ordered_pair_is_identity(tmp_path: Path) -> None:
    """Centroid-then-instance is a different model from instance-then-centroid."""
    centroid = write_sleap_model(tmp_path / "centroid", b"centroid", head="centroid")
    instance = write_sleap_model(tmp_path / "instance", b"instance", head="centroid")

    forward = resolve_model_set(None, [str(centroid), str(instance)], "sleap")
    reverse = resolve_model_set(None, [str(instance), str(centroid)], "sleap")
    assert forward.model_id != reverse.model_id


def test_an_empty_reference_set_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        _ = resolve_model_set(None, [], "sleap")


def test_a_run_id_needs_a_dataset_to_resolve_against() -> None:
    """``ds=None`` is honest for an external model, so it must refuse a run_id."""
    with pytest.raises(FileNotFoundError):
        _ = resolve_model_set(None, ["sleap.0.1-abcdef0123"], "sleap")


# --- the prefix shape -------------------------------------------------------


def test_a_prefix_resolves_the_file_beside_it(tmp_path: Path) -> None:
    """TREx wants ``<root>/identity_model``; the file is ``identity_model.pth``.

    Before the shape was declared this raised: the stem fails ``Path.exists()``,
    so resolution fell through to the index branch and reported a missing
    ``models/train-identity/index.csv``.
    """
    run_root = tmp_path / "run"
    run_root.mkdir()
    weights = run_root / "identity_model.pth"
    weights.write_bytes(b"identity weights")

    resolved = resolve_model(
        make_dataset(tmp_path, roots=("models",)),
        str(run_root / "identity_model"),
        "train-identity",
    )

    assert resolved.path == run_root / "identity_model", "the stem, as TREx wants it"
    assert not resolved.path.exists(), "and it is a stem, not a file"
    assert resolved.significant_files == (weights,)
    assert resolved.digest == file_digest(weights)


def test_a_prefix_naming_nothing_still_raises(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    with pytest.raises(FileNotFoundError, match="names no file"):
        _ = resolve_model(
            make_dataset(tmp_path, roots=("models",)),
            str(run_root / "identity_model"),
            "train-identity",
        )


IDENTITY_RUN = "train-identity.0.1-abcdef0123"


def _register_identity_model(ds: Dataset) -> Path:
    """Register one ``train-identity`` run in *ds*. Returns the run's weights."""
    weights = model_run_root(ds, "train-identity", IDENTITY_RUN) / "identity_model.pth"
    weights.parent.mkdir(parents=True)
    _ = weights.write_bytes(b"identity weights")
    register_trained_model(ds, "train-identity", IDENTITY_RUN, weights)
    return weights


def _registered_identity_model(tmp_path: Path) -> tuple[Dataset, Path]:
    """A dataset registering one ``train-identity`` run, and that run's weights."""
    ds = make_dataset(tmp_path / "ds", roots=("models",))
    return ds, _register_identity_model(ds)


def test_a_registered_prefix_run_resolves_through_the_index(tmp_path: Path) -> None:
    """The run id names the model, and resolves to its weights' stem.

    Its digest is the one that resolving the stem as a path gives.
    """
    ds, weights = _registered_identity_model(tmp_path)

    by_run = resolve_model(ds, IDENTITY_RUN, "train-identity")
    by_path = resolve_model(ds, str(weights.with_suffix("")), "train-identity")

    assert by_run.model_id == IDENTITY_RUN
    assert by_run.members == (IDENTITY_RUN,)
    assert by_run.digest == by_path.digest == file_digest(weights)
    assert by_run.path == weights.with_suffix(""), "the stem, as TREx wants it"
    assert model_id_for_ref(ds, IDENTITY_RUN, "train-identity") == IDENTITY_RUN


def test_a_registered_prefix_run_resolves_through_a_link(tmp_path: Path) -> None:
    """A dataset that links the holder resolves the run to the holder's weights."""
    library = make_dataset(tmp_path / "library", name="library")
    weights = _register_identity_model(library)
    project = make_dataset(tmp_path / "project", name="project")
    _ = project.add_link(
        DatasetLink(id="group", path="../library", provides=("models",))
    )

    resolved = resolve_model(project, IDENTITY_RUN, "train-identity")

    assert resolved.path == weights.with_suffix("")
    assert resolved.digest == file_digest(weights)
    assert resolved.link_id == "group"
    assert library.uuid
    assert resolved.link_uuid == library.uuid


def test_a_registered_prefix_run_resolves_in_a_set(tmp_path: Path) -> None:
    ds, weights = _registered_identity_model(tmp_path)

    resolved = resolve_model_set(ds, [IDENTITY_RUN], "train-identity")

    assert resolved.model_id == IDENTITY_RUN
    assert resolved.path == weights.with_suffix("")


def test_a_prefix_run_id_is_never_probed_beside_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run id is relative, so probing it as a path reads the working directory."""
    ds, weights = _registered_identity_model(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _ = (elsewhere / "identity_model.pth").write_bytes(b"other weights")
    monkeypatch.chdir(elsewhere)

    resolved = resolve_model(ds, IDENTITY_RUN, "train-identity")

    assert resolved.digest == file_digest(weights)


def test_only_a_prefix_kind_probes_for_siblings(tmp_path: Path) -> None:
    """A run_id-shaped reference must not glob whatever directory it resembles.

    The probe is guarded by the spec rather than by inspection precisely so that
    an unregistered kind cannot accidentally acquire it.
    """
    assert spec_for("train-pose").shape == "file"
    assert spec_for("not-a-registered-kind").shape == "file"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _ = resolve_model(
            make_dataset(tmp_path, roots=("models",)), "train-pose.0.1-abcdef0123", "x"
        )


# --- role resolution --------------------------------------------------------


def test_a_missing_config_is_reported_before_a_missing_checkpoint(
    tmp_path: Path,
) -> None:
    """Role order is error order, and Lightning Pose reports its config first."""
    no_config = tmp_path / "no_config"
    checkpoint = no_config / "tb_logs" / "m" / "version_0" / "checkpoints" / "best.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"w")

    with pytest.raises(FileNotFoundError, match="config"):
        _ = resolve_model_set(None, [str(no_config)], "litpose")


def test_a_sleap_model_needs_no_config(tmp_path: Path) -> None:
    """SLEAP's config is provenance, so its absence is not an error."""
    model = write_sleap_model(tmp_path / "sleap", b"w")

    resolved = resolve_model_set(None, [str(model)], "sleap")
    assert resolved.model_type == "", "nothing to read, so nothing claimed"
    assert resolved.model_types == ("",)
    assert len(resolved.significant_files) == 1


# --- the model type of a merged config --------------------------------------


@pytest.mark.parametrize(
    "head",
    [
        "single_instance",
        "centroid",
        "centered_instance",
        "bottomup",
        "multi_class_bottomup",
        "multi_class_topdown",
        "embedding",
    ],
)
def test_a_merged_sleap_config_reads_as_the_head_it_configures(
    tmp_path: Path, head: str
) -> None:
    """sleap-nn saves a config that lists every head, null but the one trained."""
    model = write_sleap_model(tmp_path / head, head.encode(), head=head, merged=True)

    assert resolve_model_set(None, [str(model)], "sleap").model_types == (head,)


def test_a_bottomup_model_with_a_centroid_node_reads_as_bottomup(
    tmp_path: Path,
) -> None:
    """A node named like a head is a value of the config, and names no head."""
    model = write_sleap_model(tmp_path / "bottomup", head="bottomup", merged=True)
    assert "name: centroid" in (model / "training_config.yaml").read_text()

    assert resolve_model_set(None, [str(model)], "sleap").model_type == "bottomup"


@pytest.mark.parametrize(
    "head", ["", "bbox_centernet"], ids=["no-head", "unrecognised-head"]
)
def test_a_merged_sleap_config_without_a_known_head_names_none(
    tmp_path: Path, head: str
) -> None:
    """The heads mapping decides alone, so no other head is guessed from the rest."""
    model = write_sleap_model(tmp_path / "model", head=head, merged=True)

    assert resolve_model_set(None, [str(model)], "sleap").model_type == ""


# --- the vector length of an embedding model --------------------------------


@pytest.mark.parametrize("dim", [128, 64])
def test_the_vector_length_is_read_from_the_embedding_model(
    tmp_path: Path, dim: int
) -> None:
    detector = write_sleap_model(tmp_path / "bottomup", b"b", head="bottomup")
    reid = write_sleap_model(
        tmp_path / "reid", b"r", head="embedding", merged=True, embedding_dim=dim
    )

    resolved = resolve_model_set(None, [str(detector), str(reid)], "sleap")
    assert embedding_dim(resolved) == dim


@pytest.mark.parametrize("dim", [None, 0, -4, 1.5, "128", True], ids=repr)
def test_a_vector_length_that_is_not_a_positive_integer_is_refused(
    tmp_path: Path, dim: object
) -> None:
    reid = write_sleap_model(
        tmp_path / "reid", b"r", head="embedding", merged=True, embedding_dim=dim
    )

    resolved = resolve_model_set(None, [str(reid)], "sleap")
    with pytest.raises(ValueError, match="embedding_dim") as caught:
        _ = embedding_dim(resolved)
    assert str(reid) in str(caught.value), "names the model"


def test_a_model_set_without_an_embedding_model_has_no_vector_length(
    tmp_path: Path,
) -> None:
    detector = write_sleap_model(tmp_path / "bottomup", head="bottomup", merged=True)

    resolved = resolve_model_set(None, [str(detector)], "sleap")
    with pytest.raises(ValueError, match="no embedding model"):
        _ = embedding_dim(resolved)


def test_the_preferred_checkpoint_wins_over_a_later_sibling(tmp_path: Path) -> None:
    """Lightning Pose writes both ``best`` and ``last``; identity takes ``best``."""
    model = tmp_path / "lp"
    checkpoints = model / "tb_logs" / "run" / "version_0" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (model / "config.yaml").write_text("model: {}\n")
    (checkpoints / "best.ckpt").write_bytes(b"the good one")
    (checkpoints / "last.ckpt").write_bytes(b"the last one")

    resolved = resolve_model_set(None, [str(model)], "litpose")
    assert resolved.significant_files[-1].name == "best.ckpt"


def test_checkpoint_resolution_is_deterministic(tmp_path: Path) -> None:
    """Several candidates and no preference: the same one every time.

    Globs come back in filesystem order, which is not an order. Sorting is what
    makes a fixed directory resolve to fixed weights, and therefore to a fixed
    identifier.
    """
    model = tmp_path / "sleap"
    model.mkdir()
    for name in ("zeta.ckpt", "alpha.ckpt", "middle.ckpt"):
        (model / name).write_bytes(name.encode())

    chosen = {
        resolve_model_set(None, [str(model)], "sleap").significant_files[0].name
        for _ in range(5)
    }
    assert chosen == {"alpha.ckpt"}


# --- registered models ------------------------------------------------------


def test_a_training_kind_inherits_its_frameworks_shape() -> None:
    """``train-litpose`` writes exactly the directory ``litpose`` describes.

    The op kind and the spec kind are different things -- one says which
    ``models/<kind>/index.csv`` a row lives in, the other says what the artifact
    looks like -- so the relationship is derived rather than asked for twice.
    """
    assert spec_for("train-litpose") is spec_for("litpose")
    assert spec_for("train-sleap") is spec_for("sleap")


def test_the_training_prefix_rule_does_not_overreach() -> None:
    """No registered kind inherits a shape by accident of its name.

    ``train-<framework>`` resolving to ``<framework>``'s spec is a rule about
    names, and a rule about names collides. Today's training kinds strip to
    ``pose`` / ``points`` / ``localizer``, which no spec claims, so they land on
    the single-file default that Ultralytics and the localizer actually produce.

    Checked over the whole registry rather than those three, so a future kind
    whose stripped name happens to match a spec fails here -- at registration --
    instead of at its first run, where the symptom is a directory digested as a
    file.
    """
    from mosaic.core.pipeline.ops import OPS
    from mosaic.tracking import register_ops

    register_ops()
    for kind in sorted(OPS):
        if kind in MODEL_KINDS:
            continue  # declared outright, so the fallback never runs
        framework = kind.removeprefix("train-")
        assert framework not in MODEL_KINDS or framework == kind, (
            f"{kind} strips to {framework!r}, which declares a "
            f"{MODEL_KINDS[framework].shape} model it may not produce"
        )
        assert spec_for(kind).shape == "file", kind
        assert spec_for(kind).payload_prefix is None, kind


def test_an_unregistered_kind_is_a_single_weights_file(tmp_path: Path) -> None:
    """The default, and what every Ultralytics-backed training op produces."""
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"yolo weights")

    resolved = resolve_model(
        make_dataset(tmp_path, roots=("models",)), str(weights), "train-pose"
    )
    assert resolved.path == weights
    assert resolved.significant_files == (weights,)
    assert resolved.digest == file_digest(weights), "the plain file digest, unwrapped"
    assert "train-pose" not in MODEL_KINDS, "no spec needed for the common case"


# --- a SLEAP export ---------------------------------------------------------


def _sidecar(run_id: str) -> SleapExportSidecar:
    return SleapExportSidecar(
        input_height=480,
        input_width=640,
        input_scale=None,
        peak_threshold=0.2,
        max_instances=20,
        run_id=run_id,
        sleap_nn_version="0.3.5",
    )


def test_an_export_directory_resolves_to_its_three_files(tmp_path: Path) -> None:
    export = write_sleap_export(
        tmp_path / "export", sidecar=_sidecar("export-sleap.0.1-aaaaaaaaaa")
    )

    resolved = resolve_model_set(None, [str(export)], "export-sleap")

    assert resolved.path == export
    assert [path.name for path in resolved.significant_files] == [
        "model.onnx",
        "export_metadata.json",
        "mosaic_export.json",
    ]


def test_a_pairs_model_type_is_read_from_its_key_and_not_scanned(
    tmp_path: Path,
) -> None:
    """The metadata of a pair names both heads in its checkpoint paths."""
    export = write_sleap_export(
        tmp_path / "export", model_type="topdown", sidecar=_sidecar("a-run")
    )
    metadata = (export / "export_metadata.json").read_text()
    assert "centered_instance" in metadata and "centroid" in metadata

    assert (
        resolve_model_set(None, [str(export)], "export-sleap").model_type == "topdown"
    )


def test_a_single_models_export_reads_as_its_head(tmp_path: Path) -> None:
    export = write_sleap_export(
        tmp_path / "export", model_type="bottomup", sidecar=_sidecar("a-run")
    )

    assert (
        resolve_model_set(None, [str(export)], "export-sleap").model_type == "bottomup"
    )


def test_a_model_type_the_kind_does_not_list_reads_as_none(tmp_path: Path) -> None:
    """The key decides alone: a value outside the kind's types is not looked for in the text."""
    export = write_sleap_export(tmp_path / "export", sidecar=_sidecar("a-run"))
    _ = (export / "export_metadata.json").write_text(
        json.dumps(
            {
                "model_type": "multi_class_topdown_combined",
                "checkpoint_path": "centroid",
            }
        )
    )

    assert resolve_model_set(None, [str(export)], "export-sleap").model_type == ""


def test_a_bare_export_is_named_by_the_digest_of_its_model(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    export = write_sleap_export(tmp_path / "export", sidecar=_sidecar("a-run"))

    resolved = resolve_model(ds, str(export), "export-sleap")

    assert resolved.run_id == "", "a path names no run"
    assert resolved.model_id == hash_params(
        {"sleap_export_weights": file_digest(export / "model.onnx")}
    )


def test_two_copies_of_one_graph_with_different_sidecars_are_one_model(
    tmp_path: Path,
) -> None:
    """The sidecar's run id and release are provenance, so they name no model."""
    ds = make_dataset(tmp_path / "ds", save=False)
    first = write_sleap_export(
        tmp_path / "first",
        b"one graph",
        sidecar=_sidecar("export-sleap.0.1-aaaaaaaaaa"),
    )
    second = write_sleap_export(
        tmp_path / "second",
        b"one graph",
        sidecar=_sidecar("export-sleap.0.1-bbbbbbbbbb"),
    )
    other = write_sleap_export(
        tmp_path / "other",
        b"another graph",
        sidecar=_sidecar("export-sleap.0.1-aaaaaaaaaa"),
    )

    ids = [
        resolve_model(ds, str(path), "export-sleap").model_id
        for path in (first, second, other)
    ]

    assert ids[0] == ids[1]
    assert ids[0] != ids[2]


def test_a_copy_of_an_export_directory_keeps_its_identity(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    export = write_sleap_export(tmp_path / "export", sidecar=_sidecar("a-run"))
    copy = tmp_path / "copy"
    _ = shutil.copytree(export, copy)

    assert (
        resolve_model(ds, str(copy), "export-sleap").model_id
        == resolve_model(ds, str(export), "export-sleap").model_id
    )


def test_an_export_without_its_sidecar_is_refused_naming_the_op(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    export = write_sleap_export(tmp_path / "export")

    with pytest.raises(FileNotFoundError, match=r"mosaic_export\.json.*export-sleap"):
        _ = resolve_model(ds, str(export), "export-sleap")
