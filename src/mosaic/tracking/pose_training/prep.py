"""YOLO dataset preparation utilities.

Dataset-preparation utilities developed with Angela Albi, Max Planck Institute
of Animal Behavior
(https://github.com/albiangela/train-custom-YOLO-Colab, utils/prep.py);
mosaic's version has diverged.  See NOTICE.

Provides dataset
filtering, label simplification, train/val/test splitting, and data.yaml
generation — with extensions for pose (kpt_shape) and POLO (radii).

Also provides :func:`tracks_to_yolo_pose` for converting standardized mosaic
parquet tracks to YOLO pose labels.

Tiling and Colab-specific UI code has been removed.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Set
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.narrowing import is_object_list, is_str_mapping
from mosaic.core.pipeline.entry_cameras import unknown_camera_remedy
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.index_lock import LOCK_SUFFIX
from mosaic.core.pipeline.track_space import require_pixel_positions
from mosaic.core.pipeline.tracks_index import (
    TracksCameras,
    recorded_schema,
    refuse_source_rows,
    tracks_rows,
)
from mosaic.tracking.frame_extraction import get_frame_manifests
from mosaic.tracking.frame_extraction.frame_runs import frame_rows
from mosaic.core.annotations.split import default_group_key, split_filenames
from mosaic.core.annotations.yolo_layout import YOLO_IMAGE_SUFFIXES
from mosaic.user_paths import user_path


# --------------------------------------------------------------------------- #
# Label helpers
# --------------------------------------------------------------------------- #


def build_collapse_map(allowed_ids: set[int]) -> dict[int, int]:
    """Map original class IDs to contiguous indices (smallest → 0, etc.)."""
    return {old: new for new, old in enumerate(sorted(set(allowed_ids)))}


def filter_labels(pool_dir: str | Path, allowed_ids: set[int]) -> None:
    """Keep only annotations whose class ID is in *allowed_ids*."""
    pool_path = Path(pool_dir)
    lbl_dir = pool_path / "labels"
    if not lbl_dir.exists():
        return

    kept_files = dropped_files = 0
    for lp in lbl_dir.glob("*.txt"):
        lines = [ln.strip() for ln in lp.read_text().splitlines() if ln.strip()]
        new_lines = []
        for ln in lines:
            parts = ln.split()
            if not parts:
                continue
            try:
                cid = int(float(parts[0]))
            except Exception:
                continue
            if cid in allowed_ids:
                new_lines.append(ln)
        if new_lines:
            lp.write_text("\n".join(new_lines) + "\n")
            kept_files += 1
        else:
            lp.write_text("")
            dropped_files += 1
    print(f"[filter_labels] kept={kept_files}, emptied={dropped_files}")


def simplify_labels(
    dataset_root: str | Path,
    collapse_map: Mapping[int, str],
    new_class_ids: Mapping[str, int],
    drop_others: bool = False,
) -> None:
    """Collapse a YOLO dataset taxonomy to coarser groupings."""
    for subset in ("train", "valid", "test"):
        lbl_dir = Path(dataset_root) / subset / "labels"
        if not lbl_dir.is_dir():
            continue
        for path in lbl_dir.glob("*.txt"):
            out_lines: list[str] = []
            with path.open("r") as src:
                for ln in src:
                    if not ln.strip():
                        continue
                    tok0, *rest = ln.split()
                    if not tok0.replace(".", "", 1).isdigit():
                        if not drop_others:
                            out_lines.append(ln.rstrip())
                        continue
                    try:
                        orig_id = int(float(tok0))
                    except ValueError:
                        if not drop_others:
                            out_lines.append(ln.rstrip())
                        continue
                    if orig_id in collapse_map:
                        new_name = collapse_map[orig_id]
                        if new_name not in new_class_ids:
                            if not drop_others:
                                out_lines.append(ln.rstrip())
                            continue
                        new_id = new_class_ids[new_name]
                        out_lines.append(" ".join([str(int(new_id)), *rest]).strip())
                    elif not drop_others:
                        out_lines.append(ln.rstrip())
            path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""))


# --------------------------------------------------------------------------- #
# Dataset preparation pipeline
# --------------------------------------------------------------------------- #


def prepare_yolo_dataset(
    dataset_path: str,
    out_dir: str,
    *,
    do_change_labels: bool = True,
    allowed_ids: set[int] | None = None,
    collapse_map: dict[int, str] | None = None,
    new_class_ids: dict[str, int] | None = None,
    drop_others: bool = False,
    prune_empty_fraction: float = 1.0,
    do_rebalance: bool = False,
    split: tuple[float, float, float] = (0.7, 0.2, 0.1),
    remove_test: bool = False,
    seed: int = 0,
    clear_output: bool = True,
    split_by: str = "image",
    group_key: Callable[[str], str] | None = None,
) -> None:
    """End-to-end pipeline to prepare a YOLO dataset.

    Args:
        dataset_path: Input dataset root (must contain images/ and labels/ or split
            dirs).
        out_dir: Destination for the prepared dataset.
        collapse_map: Mapping from original class id -> group name.
        new_class_ids: Reverse mapping from group name -> new contiguous id.
        allowed_ids: Class IDs to keep before collapsing.
        prune_empty_fraction: Fraction of empty-label pairs to remove (1.0 = remove
            all).
        do_rebalance: If True, redistribute into train/valid/test splits.
        split: (train, valid, test) fractions.
        split_by: ``"image"`` or ``"group"``. When ``"group"``, all images sharing the
            same group key (e.g. frames from the same video) are kept together in one
            split.
        group_key: Function ``filename -> group_name``.  Defaults to splitting
            on ``__frame``.
    """
    # Canonicalise label-mapping parameters
    collapse_keys = set(collapse_map.keys()) if collapse_map else set()
    effective_allowed_ids: set[int] | None = (
        set(allowed_ids) if allowed_ids is not None else None
    )
    if collapse_keys:
        if effective_allowed_ids is None:
            effective_allowed_ids = set(collapse_keys)
        else:
            missing = collapse_keys - effective_allowed_ids
            if missing:
                print(
                    f"[warn] collapse_map references IDs not in allowed_ids; adding: {sorted(missing)}"
                )
                effective_allowed_ids |= missing
    if effective_allowed_ids is not None:
        effective_allowed_ids = set(sorted(int(x) for x in effective_allowed_ids))

    def _yolo_label_files(labels_dir: str):
        if not os.path.isdir(labels_dir):
            return []
        return [
            os.path.join(labels_dir, f)
            for f in os.listdir(labels_dir)
            if f.endswith(".txt")
        ]

    def _find_image_for_label(label_path: str, images_dir: str):
        stem = os.path.splitext(os.path.basename(label_path))[0]
        for ext in sorted(YOLO_IMAGE_SUFFIXES):
            candidate = os.path.join(images_dir, stem + ext)
            if os.path.exists(candidate):
                return candidate
        return None

    def _filter_labels(pool_dir: str, allowed: set[int]) -> None:
        labels_dir = os.path.join(pool_dir, "labels")
        kept, dropped, emptied = 0, 0, 0
        for lp in _yolo_label_files(labels_dir) or []:
            with open(lp, "r") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
            new_lines = []
            for ln in lines:
                parts = ln.split()
                try:
                    cid = int(float(parts[0]))
                except Exception:
                    continue
                if cid in allowed:
                    new_lines.append(ln)
                else:
                    dropped += 1
            kept += len(new_lines)
            with open(lp, "w") as fh:
                fh.write("\n".join(new_lines) + ("\n" if new_lines else ""))
            if not new_lines:
                emptied += 1
        print(
            f"  filter_labels: kept={kept}, dropped={dropped}, emptied_files={emptied}"
        )

    def _simplify_labels(
        pool_dir: str,
        collapse_mapping: dict[int, str],
        new_ids: dict[str, int],
        drop: bool,
    ) -> None:
        labels_dir = os.path.join(pool_dir, "labels")
        remapped, kept_as_is, dropped = 0, 0, 0
        missing_names: set[str] = set()
        for lp in _yolo_label_files(labels_dir) or []:
            with open(lp, "r") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
            out_lines: list[str] = []
            for ln in lines:
                parts = ln.split()
                try:
                    old_id = int(float(parts[0]))
                except Exception:
                    continue
                if old_id in collapse_mapping:
                    new_name = collapse_mapping[old_id]
                    if new_name not in new_ids:
                        missing_names.add(new_name)
                        if not drop:
                            out_lines.append(ln)
                            kept_as_is += 1
                        else:
                            dropped += 1
                        continue
                    new_id = new_ids[new_name]
                    parts[0] = str(int(new_id))
                    out_lines.append(" ".join(parts))
                    remapped += 1
                else:
                    if drop:
                        dropped += 1
                    else:
                        out_lines.append(ln)
                        kept_as_is += 1
            with open(lp, "w") as fh:
                fh.write("\n".join(out_lines) + ("\n" if out_lines else ""))
        if missing_names:
            print(f"[warn] Missing names in new_class_ids: {sorted(missing_names)}")
        print(
            f"  simplify_labels: remapped={remapped} kept_as_is={kept_as_is} dropped={dropped}"
        )

    def prune_empty_labels(
        pool_dir: str, fraction: float = 1.0, seed_: int = 0
    ) -> None:
        rng = random.Random(seed_)
        labels_dir = os.path.join(pool_dir, "labels")
        images_dir = os.path.join(pool_dir, "images")
        empties = []
        for lp in _yolo_label_files(labels_dir) or []:
            try:
                size = os.path.getsize(lp)
            except FileNotFoundError:
                size = 0
            if size == 0:
                empties.append(lp)
        n_drop = int(len(empties) * max(0.0, min(1.0, fraction)))
        rng.shuffle(empties)
        for lp in empties[:n_drop]:
            try:
                os.remove(lp)
            except FileNotFoundError:
                pass
            img = _find_image_for_label(lp, images_dir)
            if img:
                try:
                    os.remove(img)
                except FileNotFoundError:
                    pass
        print(f"  prune_empty_labels: removed {n_drop} empty label/image pairs")

    def rebalance_dataset(
        dataset_root: str,
        output_path: str,
        split_: tuple[float, float, float],
        remove_test_: bool,
        seed_: int,
        split_by_: str = "image",
        group_key_: Callable[[str], str] | None = None,
    ) -> None:
        assert math.isclose(sum(split_), 1.0, abs_tol=1e-6), "split must sum to 1.0"
        all_images: list[tuple[str, str]] = []
        for subset in ("train", "valid", "test"):
            img_dir = os.path.join(dataset_root, subset, "images")
            lbl_dir = os.path.join(dataset_root, subset, "labels")
            if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
                continue
            for fname in os.listdir(img_dir):
                stem, ext = os.path.splitext(fname)
                label = os.path.join(lbl_dir, stem + ".txt")
                if os.path.exists(label):
                    all_images.append((os.path.join(img_dir, fname), label))

        if remove_test_:
            split_ = (split_[0], split_[1], 0.0)

        total = len(all_images)
        if total == 0:
            raise RuntimeError(
                f"No paired image/label files found under {dataset_root}"
            )

        # Use split_filenames for consistent splitting logic
        filenames = [os.path.basename(img) for img, _ in all_images]
        assignment, n_train, n_valid = split_filenames(
            filenames,
            split_,
            seed_,
            split_by=split_by_,
            group_key=group_key_,
        )
        fname_to_pair = {os.path.basename(img): (img, lbl) for img, lbl in all_images}

        train_pairs = [fname_to_pair[f] for f, s in assignment.items() if s == "train"]
        valid_pairs = [fname_to_pair[f] for f, s in assignment.items() if s == "valid"]
        test_pairs = [fname_to_pair[f] for f, s in assignment.items() if s == "test"]

        def _copy(batch: list[tuple[str, str]], subset: str) -> None:
            img_out = os.path.join(output_path, subset, "images")
            lbl_out = os.path.join(output_path, subset, "labels")
            os.makedirs(img_out, exist_ok=True)
            os.makedirs(lbl_out, exist_ok=True)
            for src_img, src_lbl in batch:
                shutil.copy2(src_img, os.path.join(img_out, os.path.basename(src_img)))
                shutil.copy2(src_lbl, os.path.join(lbl_out, os.path.basename(src_lbl)))

        _copy(train_pairs, "train")
        _copy(valid_pairs, "valid")
        if split_[2] > 0:
            _copy(test_pairs, "test")

        key_fn = group_key_ or default_group_key
        if split_by_ == "group":
            groups_t = len({key_fn(f) for f, s in assignment.items() if s == "train"})
            groups_v = len({key_fn(f) for f, s in assignment.items() if s == "valid"})
            groups_te = len({key_fn(f) for f, s in assignment.items() if s == "test"})
            print(
                f"  split counts (by group): train={len(train_pairs)} ({groups_t} groups) "
                f"valid={len(valid_pairs)} ({groups_v} groups)"
                + (
                    f" test={len(test_pairs)} ({groups_te} groups)"
                    if split_[2] > 0
                    else ""
                )
            )
        else:
            print(
                f"  split counts: train={len(train_pairs)} valid={len(valid_pairs)}"
                + (f" test={len(test_pairs)}" if split_[2] > 0 else "")
            )

    # --- Main pipeline ---
    dataset_abs = os.path.abspath(dataset_path)
    if not os.path.isdir(dataset_abs):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    working_root = mkdtemp(prefix="yolo_prep_")
    shutil.copytree(
        dataset_abs,
        working_root,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(f"*{LOCK_SUFFIX}"),
    )
    working = working_root
    print(f"Working directory: {working}")

    # Merge all splits into a single pool under train/
    merged_images = os.path.join(working, "train", "images")
    merged_labels = os.path.join(working, "train", "labels")
    os.makedirs(merged_images, exist_ok=True)
    os.makedirs(merged_labels, exist_ok=True)

    for subset in ("train", "valid", "test"):
        src_img = os.path.join(working, subset, "images")
        src_lbl = os.path.join(working, subset, "labels")
        if not os.path.isdir(src_img):
            continue
        for f in os.listdir(src_img):
            shutil.move(os.path.join(src_img, f), os.path.join(merged_images, f))
        for f in os.listdir(src_lbl):
            shutil.move(os.path.join(src_lbl, f), os.path.join(merged_labels, f))
        if subset != "train":
            shutil.rmtree(os.path.join(working, subset), ignore_errors=True)

    pool_dir = os.path.join(working, "train")

    # Label filtering and simplification
    if do_change_labels:
        if effective_allowed_ids is not None:
            print("Filtering labels...")
            _filter_labels(pool_dir, effective_allowed_ids)
        if collapse_map and new_class_ids:
            print("Collapsing class taxonomy...")
            _simplify_labels(pool_dir, collapse_map, new_class_ids, drop_others)
    elif any([allowed_ids, collapse_map, new_class_ids]):
        print(
            "[info] do_change_labels=False; ignoring allowed_ids/collapse_map/new_class_ids"
        )

    prune_empty_labels(pool_dir, fraction=prune_empty_fraction, seed_=seed)

    # Output
    if clear_output:
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    if do_rebalance:
        print("Rebalancing into splits...")
        rebalance_dataset(
            dataset_root=os.path.dirname(pool_dir),
            output_path=out_dir,
            split_=split,
            remove_test_=remove_test,
            seed_=seed,
            split_by_=split_by,
            group_key_=group_key,
        )
    else:
        print("Exporting single unsplit pool...")
        shutil.copytree(
            os.path.join(pool_dir, "images"), os.path.join(out_dir, "images")
        )
        shutil.copytree(
            os.path.join(pool_dir, "labels"), os.path.join(out_dir, "labels")
        )

    print(f"Final dataset: {out_dir}")


# --------------------------------------------------------------------------- #
# Dataset inspection
# --------------------------------------------------------------------------- #


def _iter_label_files(root: str, splits: Sequence[str] = ("train", "valid", "test")):
    """Yield all label file paths from split or single-pool layouts."""
    root_path = Path(root)
    found_any = False
    for s in splits:
        lbl_dir = root_path / s / "labels"
        if lbl_dir.is_dir():
            found_any = True
            yield from (str(p) for p in lbl_dir.glob("*.txt"))
    if not found_any:
        single_pool = root_path / "labels"
        if single_pool.is_dir():
            yield from (str(p) for p in single_pool.glob("*.txt"))


def summarize_classes(dataset_root: str):
    """Return (instance_counts, file_counts, total_files, empty_files)."""
    instance_counts: Counter[int] = Counter()
    file_counts: Counter[int] = Counter()
    total_label_files = 0
    empty_files = 0

    for label_path in _iter_label_files(dataset_root):
        total_label_files += 1
        seen_in_file: set[int] = set()
        try:
            with open(label_path, "r") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
        except Exception:
            continue
        if not lines:
            empty_files += 1
            continue
        for ln in lines:
            parts = ln.split()
            if not parts:
                continue
            try:
                cid = int(float(parts[0]))
            except Exception:
                continue
            instance_counts[cid] += 1
            seen_in_file.add(cid)
        for cid in seen_in_file:
            file_counts[cid] += 1

    return instance_counts, file_counts, total_label_files, empty_files


def auto_select_allowed_ids(
    dataset_root: str,
    *,
    min_instances: int | None = 50,
    min_files: int | None = None,
    ensure_ids: set[int] | None = None,
) -> tuple[set[int], Counter, Counter]:
    """Suggest allowed_ids based on occurrence thresholds."""
    inst, files, total_files, empty = summarize_classes(dataset_root)

    print(f"Dataset: {dataset_root}")
    print(f"Label files: {total_files}  (empty: {empty})")
    if not inst:
        print("No annotations found.")
        return set(), inst, files

    print("\nPer-class summary:")
    print("class_id | instances | files_present_in")
    for cid in sorted(inst):
        print(f"{cid:7d} | {inst[cid]:9d} | {files.get(cid, 0):15d}")

    min_inst_threshold = min_instances if min_instances is not None else 0
    allowed = {
        cid
        for cid in inst
        if inst[cid] >= min_inst_threshold
        and (min_files is None or files.get(cid, 0) >= min_files)
    }

    if ensure_ids:
        missing = ensure_ids - allowed
        if missing:
            print(f"Including {sorted(missing)} via ensure_ids.")
        allowed |= ensure_ids

    print(f"\nallowed_ids = {sorted(allowed)}")
    return allowed, inst, files


def count_labels(label_dir: str) -> tuple[dict[int, int], int, int]:
    """Count labels per class inside *label_dir*."""
    class_counts: Counter[int] = Counter()
    empty_count = 0
    total_files = 0
    for path in Path(label_dir).glob("*.txt"):
        total_files += 1
        with path.open("r") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        if not lines:
            empty_count += 1
            continue
        for ln in lines:
            parts = ln.split()
            if not parts:
                continue
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue
            class_counts[class_id] += 1
    return dict(sorted(class_counts.items())), empty_count, total_files


def check_dataset(
    out_dir: str, splits: Sequence[str] = ("train", "valid", "test")
) -> None:
    """Print a summary of class counts for a prepared dataset."""
    out_path = user_path(out_dir).resolve()
    print(f"Dataset: {out_path}")

    found_any_split = False
    for s in splits:
        label_path = out_path / s / "labels"
        if label_path.is_dir():
            found_any_split = True
            counts, empty_count, total_files = count_labels(str(label_path))
            print(f"\n[{s}] labels: {label_path}")
            print(f"  Class counts: {counts}")
            print(f"  Empty: {empty_count} / {total_files}")
        else:
            print(f"[warn] Missing: {label_path}")

    if not found_any_split:
        single_labels = out_path / "labels"
        if single_labels.is_dir():
            print("\n[info] No split folders; single pool:")
            counts, empty_count, total_files = count_labels(str(single_labels))
            print(f"  Class counts: {counts}")
            print(f"  Empty: {empty_count} / {total_files}")
        else:
            print("\nNo labels found.")


# --------------------------------------------------------------------------- #
# YAML helpers
# --------------------------------------------------------------------------- #


def _load_yaml_names(src_yaml: str) -> list[str] | None:
    """Extract names array from a YOLO data.yaml file."""
    if not os.path.exists(src_yaml):
        return None
    with open(src_yaml, "r") as stream:
        data = yaml.safe_load(stream) or {}
    names = data.get("names")
    if names is None:
        return None
    if isinstance(names, dict):
        max_id = max(int(k) for k in names)
        out: list[str | None] = [None] * (max_id + 1)
        for k, v in names.items():
            out[int(k)] = str(v)
        for idx, val in enumerate(out):
            if val is None:
                out[idx] = f"class_{idx}"
        return [str(name) for name in out]
    if isinstance(names, list):
        return [str(n) for n in names]
    return None


def build_new_class_ids_from_yaml(
    src_yaml: str,
    allowed_ids: set[int],
    collapse_map: Mapping[int, int],
) -> dict[str, int]:
    """Create name -> new_id mapping from an existing data.yaml file."""
    sorted_ids = sorted(set(int(a) for a in allowed_ids))
    orig_names = _load_yaml_names(src_yaml)
    new_map: dict[str, int] = {}
    if orig_names is None:
        for old in sorted_ids:
            new_id = collapse_map[old]
            new_map[f"class_{new_id}"] = new_id
        return new_map

    for old in sorted_ids:
        new_id = collapse_map[old]
        cname = orig_names[old] if old < len(orig_names) else f"class_{old}"
        new_map[cname] = new_id
    return new_map


def make_data_yaml(
    dataset_root: str | Path,
    new_class_ids: Mapping[str, int],
    *,
    kpt_shape: list[int] | None = None,
    flip_idx: Sequence[int] | None = None,
    kpt_names: Sequence[str] | None = None,
    yaml_name: str = "data.yaml",
    has_test: bool | None = None,
    portable: bool = False,
) -> str:
    """Write a YOLO-style data.yaml, optionally with pose kpt_shape.

    *portable* leaves the ``path`` key out. Ultralytics then takes the
    directory the YAML is in as the dataset root, so the tree works wherever
    it is copied or mounted. A relative ``path`` is not the same thing: it is
    resolved against the process's working directory, or against the
    Ultralytics datasets folder, never against the YAML.

    Args:
        dataset_root: Root directory of the YOLO dataset.
        new_class_ids: Mapping from class name -> contiguous integer ID.
        kpt_shape: For pose models, ``[num_keypoints, dims]``, e.g. [27, 3] for 27
            keypoints with (x, y, vis).
        flip_idx: Each keypoint's left-right mirror, for pose models whose keypoints
            have mirror pairs. Ultralytics disables horizontal and vertical flips when a
            pose ``data.yaml`` declares none, so leaving it out is safe and giving an
            identity for a pose that has pairs is not: every flipped image would label a
            left keypoint on the right.
        kpt_names: The keypoint names in column order. Written as a list indexed by
            class id, each class holding the same names, which Ultralytics stores on
            the model it trains instead of the numbers ``"0"``, ``"1"``, ....
        has_test: Whether a test split exists.  Auto-detected if None.
    """
    max_id = max(new_class_ids.values())
    names: list[str | None] = [None] * (max_id + 1)
    for name, idx in new_class_ids.items():
        names[idx] = name
    if any(n is None for n in names):
        raise ValueError(
            "new_class_ids must cover a contiguous 0..N range without gaps."
        )

    if has_test is None:
        has_test = (Path(dataset_root) / "test" / "images").exists()

    data: dict = {
        "path": os.path.abspath(dataset_root),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(names),
        "names": names,
    }
    if portable:
        del data["path"]
    if has_test:
        data["test"] = "test/images"
    if kpt_shape is not None:
        data["kpt_shape"] = kpt_shape
    if flip_idx is not None:
        data["flip_idx"] = list(flip_idx)
    if kpt_names is not None:
        # One list per class: a shared list would dump as a YAML anchor and alias.
        data["kpt_names"] = [list(kpt_names) for _ in names]

    out_path = Path(dataset_root) / yaml_name
    with out_path.open("w") as stream:
        yaml.safe_dump(data, stream, sort_keys=False, allow_unicode=True)
    return str(out_path)


def make_polo_data_yaml(
    dataset_root: str | Path,
    class_names: Mapping[str, int] | list[str],
    radii: Mapping[int, float],
    *,
    yaml_name: str = "data.yaml",
    has_test: bool | None = None,
    portable: bool = False,
) -> str:
    """Write a POLO-style data.yaml with radii instead of kpt_shape.

    *portable* leaves the ``path`` key out; see :func:`make_data_yaml`.

    Args:
        dataset_root: Root directory of the POLO dataset.
        class_names: If dict: mapping from class name -> contiguous integer ID.
            If list: names in order (index = class ID).
        radii: Mapping from class_id (int) -> radius (float) in pixels.
        yaml_name: Output filename.
        has_test: Whether a test split exists.  Auto-detected if None.

    Returns:
        Path to the written YAML file.
    """
    # Build ordered name list
    if isinstance(class_names, dict):
        max_id = max(class_names.values())
        names_list: list[str | None] = [None] * (max_id + 1)
        for name, idx in class_names.items():
            names_list[idx] = name
        if any(n is None for n in names_list):
            raise ValueError("class_names must cover a contiguous 0..N range.")
    else:
        names_list = list(class_names)  # type: ignore[assignment]

    if has_test is None:
        has_test = (Path(dataset_root) / "test" / "images").exists()

    # Validate radii coverage
    for i in range(len(names_list)):
        if i not in radii:
            raise ValueError(f"Missing radius for class {i} ('{names_list[i]}')")

    data: dict = {
        "path": os.path.abspath(dataset_root),
        "train": "train/images",
        "val": "valid/images",
        "names": {i: name for i, name in enumerate(names_list)},
        "radii": {int(k): float(v) for k, v in radii.items()},
    }
    if portable:
        del data["path"]
    if has_test:
        data["test"] = "test/images"

    out_path = Path(dataset_root) / yaml_name
    with out_path.open("w") as stream:
        yaml.safe_dump(data, stream, sort_keys=False, allow_unicode=True)
    return str(out_path)


# --------------------------------------------------------------------------- #
# Track-to-YOLO-pose conversion
# --------------------------------------------------------------------------- #


def _keypoint_to_yolo_label(
    pose_x: np.ndarray,
    pose_y: np.ndarray,
    img_w: int,
    img_h: int,
    class_id: int = 0,
    bbox_padding: float = 0.15,
) -> str | None:
    """Convert one animal's keypoints to a YOLO pose label line.

    Args:
        pose_x, pose_y: Keypoint x, y coordinates in pixels for one animal, each of
            shape (K,).
        img_w, img_h: Image dimensions.
        class_id: Class index (default 0).
        bbox_padding: Fractional padding around the keypoint bounding box.

    Returns:
        YOLO pose label line, or None if the keypoints are invalid.
    """
    if np.allclose(pose_x, 0) and np.allclose(pose_y, 0):
        return None
    if not np.all(np.isfinite(pose_x)) or not np.all(np.isfinite(pose_y)):
        return None

    x_min, x_max = float(pose_x.min()), float(pose_x.max())
    y_min, y_max = float(pose_y.min()), float(pose_y.max())
    pad_x = (x_max - x_min) * bbox_padding
    pad_y = (y_max - y_min) * bbox_padding
    x_min_pad = max(0, x_min - pad_x)
    y_min_pad = max(0, y_min - pad_y)
    x_max_pad = min(img_w, x_max + pad_x)
    y_max_pad = min(img_h, y_max + pad_y)

    cx = (x_min_pad + x_max_pad) / 2 / img_w
    cy = (y_min_pad + y_max_pad) / 2 / img_h
    w_box = (x_max_pad - x_min_pad) / img_w
    h_box = (y_max_pad - y_min_pad) / img_h

    parts = [f"{class_id} {cx:.6f} {cy:.6f} {w_box:.6f} {h_box:.6f}"]
    for k in range(len(pose_x)):
        parts.append(f"{pose_x[k] / img_w:.6f} {pose_y[k] / img_h:.6f} 2")
    return " ".join(parts)


def _media_recordings(ds: "Dataset") -> dict[str, set[tuple[Entry, str, str]]]:
    """By link id, each ``(entry, file stem, camera)`` of a dataset's media index.

    The datasets are those whose frames or tracks *ds* reads, itself included.
    """
    return {
        linked.link_id: {
            (
                (row.get("group", ""), row.get("sequence", "")),
                Path(row["abs_path"]).stem,
                row.get("camera", ""),
            )
            for row in linked.dataset.read_media_index()
        }
        for kind in ("frames", "tracks")
        for linked in ds.lookup_order(kind)
    }


def _manifest_directory(manifest: Mapping[str, object]) -> Path | None:
    """The directory of a manifest's frames, or ``None`` when it lists none."""
    files = manifest.get("files")
    if not is_object_list(files) or not files or not is_str_mapping(files[0]):
        return None
    return Path(str(files[0].get("path"))).parent.resolve()


def _row_entry(row: Mapping[str, str]) -> Entry:
    return row["group"], row["sequence"]


def _candidate_rows(
    rows: Sequence[dict[str, str]], own: Entry | None
) -> list[dict[str, str]]:
    """Of the rows that a video's name selects, those that it may be read from.

    They are the rows of the video's own entry when it has any, else those of its
    own group when that has any, else all of them.
    """
    of_own = [row for row in rows if _row_entry(row) == own]
    if of_own:
        return of_own
    of_group = [row for row in rows if own is not None and row["group"] == own[0]]
    return of_group or list(rows)


@dataclass(frozen=True, slots=True)
class _Video:
    """An extracted video and the tracks rows that may hold its coordinates.

    Attributes:
        manifest: The frames manifest of the video.
        stem: The file name of the video without its suffix.
        own: The video's entry: the one that the frames index records for the
            frames, else the one entry with a recording of the video's name, or
            ``None`` when there is no such entry.
        indexed: Whether the frames index records the frames.
        camera: The camera that the frames index records, ``""`` when unknown.
        datasets: The link id of the dataset that holds the frames, or of every
            dataset whose frames are read when the frames index records none.
        rows: The rows that may be read, see :func:`_candidate_rows`, the
            preferred one first.
    """

    manifest: dict[str, object]
    stem: str
    own: Entry | None
    indexed: bool
    camera: str
    datasets: Set[str]
    rows: Sequence[dict[str, str]]


def _row_of_video(
    cameras: TracksCameras,
    video: _Video,
    claimants: Sequence[_Video],
    video_cameras: set[str],
    row_cameras: set[str],
    recordings: Set[tuple[Entry, str, str]],
    *,
    mapped: bool,
) -> dict[str, str] | str:
    """The tracks row whose coordinates are those of one video, or why none is.

    A video involves the dataset that holds its frames and the datasets that hold
    its rows. A recording is an ``(entry, file stem)`` of one of their media
    indexes, or of the frames being converted. A video's own entry is the one
    that the frames index records for its frames. Without a frames index row it
    is the one entry with a recording of the video's name, and a video whose name
    several entries record is left out.

    ``video.rows`` are those of the video's own entry whenever its name selects
    any, and no other entry's row then. Else they are those of its own group,
    else all that the name selects, and they are read only when they are of one
    entry. A row of another entry serves the video only when:

    - that entry has no recording, so it is an imported sequence, or
      ``video_stem_to_sequence`` names it with a sequence name other than the
      video's own, which is the caller's statement;
    - no entry but the video's own has a recording of the video's name; and
    - no other video of its name without a frames index row may read it, when
      the video has none either.

    The row must then agree with the video's camera. The cameras of the video's
    entry are those that the media and frames indexes of the dataset of its frames
    list, and the cameras of the row's entry those of the dataset of the row.

    - Where the video's entry and the row's have one camera each, a row is read
      unless its camera and the video's are both known and differ.
    - Where either has several, the row must be of the video's camera, and the
      frames index must record that camera.
    - A row of another entry that no other video may read is one that its name
      alone identifies, so it is read also when it records no camera. A name that
      several cameras of the video's entry record identifies none of them.

    Among several rows that qualify, a row of the video's camera precedes a row
    without one where there are several cameras, and otherwise the preferred row
    is read.

    Where the video's own entry is unknown, a refusal says so.

    Args:
        cameras: The reader of each row's camera.
        video: The video.
        claimants: The videos that may read a row of the same entry, *video*
            included.
        video_cameras: The cameras of the video's entry.
        row_cameras: The cameras of the rows' entry.
        recordings: Each recording's ``(entry, file stem, camera)``.
        mapped: Whether ``video_stem_to_sequence`` names the rows.

    Returns:
        The row, or why no row can be paired with the video.
    """
    entry = _row_entry(video.rows[0])
    own = video.own
    key = make_entry_key(*entry)
    own_key = key if own is None else make_entry_key(*own)
    borrowed = own != entry

    several = max(len(video_cameras), len(row_cameras)) > 1
    camera = video.camera
    if not camera and len(video_cameras) == 1:
        camera = next(iter(video_cameras))

    missing = f"no tracks row of {own_key}"
    track = "Track it"
    if camera:
        missing = f"{missing} from camera {camera!r}"
        track = f"Track that camera (camera={camera})"

    owners = {recorded for recorded, stem, _ in recordings if stem == video.stem}
    if (
        not video.indexed
        and borrowed
        and any(
            other is not video and not other.indexed and other.stem == video.stem
            for other in claimants
        )
    ):
        return (
            f"the frames index records no entry for these frames, and another video "
            f"is named {video.stem!r}. To pair them, extract the frames again with "
            "extract-frames"
        )

    def refusal(reason: str) -> str:
        if own is not None:
            return reason
        return (
            "the frames index records no entry for these frames, so their tracks "
            "row is not known. To pair them, extract the frames again with "
            "extract-frames"
        )

    others = sorted({make_entry_key(*_row_entry(row)) for row in video.rows})
    if len(others) > 1:
        return refusal(
            f"{missing}, and the name selects rows of several other entries "
            f"({', '.join(others)}). {track} before converting its frames"
        )
    if borrowed:
        if owners - {own}:
            return refusal(
                f"{missing}, and the rows of {key} may be those of another video "
                f"named {video.stem!r}. {track} before converting its frames"
            )
        stated = mapped and own is not None and entry[1] != own[1]
        if not stated and any(recorded == entry for recorded, _, _ in recordings):
            return refusal(
                f"{missing}, and {key} has a recording of its own, whose rows its "
                f"tracks are. {track} before converting its frames"
            )

    # The video's name alone identifies a row that no other video may read,
    # unless several cameras of the video's entry record that name.
    named = {
        camera
        for recorded, stem, camera in recordings
        if recorded == own and stem == video.stem and camera
    }
    alone = own is not None and borrowed and len(claimants) == 1 and len(named) <= 1
    recorded = [(row, cameras.of(row)) for row in video.rows]
    if not several:
        for row, of_row in recorded:
            if not (of_row and camera and of_row != camera):
                return row
    else:
        if camera:
            for row, of_row in recorded:
                if of_row == camera:
                    return row
        if alone:
            for row, of_row in recorded:
                if not of_row:
                    return row
    if not several:
        return refusal(f"{missing}. {track} before converting its frames")

    holder, held = own_key, video_cameras
    if len(row_cameras) > 1:
        holder, held = key, row_cameras
    names = ", ".join(sorted(name or "<unnamed>" for name in held))
    if not camera:
        return refusal(
            f"{holder} has several cameras ({names}), and the frames index records "
            "no camera for these frames. To pair them, extract the frames again with "
            "extract-frames"
        )
    if any(not of_row for _, of_row in recorded):
        return refusal(
            f"{holder} has several cameras ({names}), and no camera is known for the "
            f"tracks rows of {key}. {unknown_camera_remedy(camera=camera)}"
        )
    return refusal(f"{missing}. {track} before converting its frames")


def _merge_prefix(video_stem: str) -> str:
    """The start of the name of each merged file of a video.

    It is cut at 30 characters, so differently named videos that share their first
    30 characters have equal prefixes too.
    """
    return video_stem.replace("-", "_").replace(" ", "_")[:30]


def _output_names(videos: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """The folder name and merge prefix of each ``(video stem, camera)``.

    Videos whose merge prefixes would be equal take their camera, and then a
    number, so none writes over another's frames or labels.
    """
    counts = Counter(_merge_prefix(stem) for stem, _ in videos)
    taken = {prefix for prefix, count in counts.items() if count == 1}
    names: list[tuple[str, str]] = []
    for stem, camera in videos:
        prefix = _merge_prefix(stem)
        if counts[prefix] == 1:
            names.append((stem, prefix))
            continue
        tagged = f"{prefix}_{camera}" if camera else prefix
        name = tagged
        number = 1
        while name in taken:
            number += 1
            name = f"{tagged}_{number}"
        taken.add(name)
        names.append((name, name))
    return names


def tracks_to_yolo_pose(
    ds: "Dataset",
    extraction_method: str,
    n_keypoints: int,
    output_dir: str | Path,
    *,
    class_id: int = 0,
    bbox_padding: float = 0.15,
    split: tuple[float, float, float] = (0.8, 0.15, 0.05),
    seed: int = 42,
    video_stem_to_sequence: dict[str, str] | None = None,
) -> Path:
    """Convert standardized mosaic tracks + extracted frames to a YOLO pose dataset.

    Reads parquet tracks that contain ``poseX0..poseX{K-1}`` and
    ``poseY0..poseY{K-1}`` columns (the standard mosaic track format),
    matches them to extracted frames, and writes YOLO pose label files
    with train/valid/test splits.

    A video is matched to tracks rows by name. The rows of its own entry, which
    the frames index records, are read when the name selects any. Otherwise the
    rows of its own group, else all that the name selects, are read only when
    they are of one entry. The row of another entry is read only when no other
    entry records a video of that name, and that entry records none at all (an
    imported sequence) or ``video_stem_to_sequence`` names it with another
    sequence name than the video's own. A video is judged by the datasets it
    involves alone, the one that holds its frames and those that hold its rows:
    the recordings are those of their media indexes and of the frames being
    converted, and the cameras of an entry those of the indexes of the dataset
    in question. The row must be of the video's camera where the entry has
    several, except that a row of another entry without a camera serves the one
    video that reads it, where one camera of its entry records its name. A video
    without such a row, or whose manifest records no ``video_path``, is left out
    and reported on standard error. Among several rows of one camera, the first
    in the tracks index is read, or the last one with
    ``video_stem_to_sequence``. Two file names mapped to one sequence both take
    its row, where their entries have one camera.

    Videos whose names start with the same 30 characters write under names that
    add the camera or a number. The ``_per_video`` and ``_merged`` directories of
    an earlier call in *output_dir* are removed.

    Args:
        ds: Loaded mosaic Dataset with indexed media, extracted frames, and
            converted tracks.
        extraction_method: Frame extraction method name: ``"uniform"``, ``"kmeans"`` or
            ``"list"``.
        n_keypoints: Number of keypoints per animal (e.g. 7 for CalMS21 MARS).
        output_dir: Root directory for the output YOLO dataset.  Will contain
            ``train/``, ``valid/``, ``test/`` subdirectories.
        class_id: YOLO class index for all detections (default 0).
        bbox_padding: Fractional padding around keypoint bounding box (default 0.15).
        split: Train / valid / test fractions (must sum to ~1.0).
        seed: Random seed for split assignment.
        video_stem_to_sequence: Explicit mapping from video filename stem to track
            sequence name. If None, auto-built from the tracks rows of *ds* and its
            links using ``Path(sequence).name`` as the video stem.

    Returns:
        Path to the merged output directory containing the final
        train/valid/test dataset.

    Raises:
        ValueError: If a matched table's schema is not in image pixels.
        SourceTableRefused: If a matched row records a conversion whose table is
            not stored. No video is read then.
        RuntimeError: If no video can be matched to a tracks row.
    """
    output_dir = Path(output_dir)

    # ── Column names ──
    pose_x_cols = [f"poseX{k}" for k in range(n_keypoints)]
    pose_y_cols = [f"poseY{k}" for k in range(n_keypoints)]

    # ── Load tracks index and build mapping ──
    # Checked here rather than left to the "no video-track matches" error at the
    # bottom: an absent index and a genuine naming mismatch need different
    # answers, and routing this through the shared reader would otherwise make
    # them look identical.
    tracks_idx = tracks_rows(ds)
    if tracks_idx.empty:
        raise FileNotFoundError(
            "tracks/index.csv is empty or absent; convert tracks before building "
            "a pose dataset (ds.convert_all_tracks())."
        )

    # The rows that each video name selects, the preferred one first: the first
    # in index order for a name built from the sequence, and the last for a mapped one.
    records = index_records(tracks_idx)
    rows_of_stem: dict[str, list[dict[str, str]]] = {}
    if video_stem_to_sequence is None:
        # Auto-build: video stem == last component of sequence path
        for row in records:
            rows_of_stem.setdefault(Path(row["sequence"]).name, []).append(row)
    else:
        for stem, seq_name in video_stem_to_sequence.items():
            named = [row for row in reversed(records) if row["sequence"] == seq_name]
            if named:
                rows_of_stem[stem] = named

    # ── Match manifests to tracks ──
    media = _media_recordings(ds)
    listed: dict[tuple[str, Entry], set[str]] = {}
    for link_id, recorded in media.items():
        for entry, _, camera in recorded:
            listed.setdefault((link_id, entry), set()).add(camera)
    frame_videos: dict[Path, dict[str, str]] = {}
    for row in index_records(frame_rows(ds, extraction_method)):
        frame_videos[ds.resolve_path(row["abs_path"]).resolve()] = row
        if row["camera"]:
            key = row["link_id"], _row_entry(row)
            listed.setdefault(key, set()).add(row["camera"])
    frame_datasets = {linked.link_id for linked in ds.lookup_order("frames")}
    cameras = TracksCameras(ds)
    extracted: list[tuple[dict[str, object], str, dict[str, str] | None]] = []
    unmatched: list[str] = []
    refused: list[str] = []

    for manifest in get_frame_manifests(ds, extraction_method):
        directory = _manifest_directory(manifest)
        video_path = manifest.get("video_path")
        if not isinstance(video_path, str):
            refused.append(f"{directory}: the frames manifest records no video_path")
            continue
        indexed = None if directory is None else frame_videos.get(directory)
        extracted.append((manifest, Path(video_path).stem, indexed))

    converting = {
        (_row_entry(indexed), stem, indexed["camera"])
        for _, stem, indexed in extracted
        if indexed is not None
    }
    found: list[_Video] = []
    for manifest, video_stem, indexed in extracted:
        if video_stem not in rows_of_stem:
            unmatched.append(video_stem)
            continue
        rows = rows_of_stem[video_stem]
        if indexed is None:
            datasets = frame_datasets
            involved = datasets | {row["link_id"] for row in rows}
            owners = {
                entry
                for entry, stem, _ in converting.union(*(media[i] for i in involved))
                if stem == video_stem
            }
            own = next(iter(owners)) if len(owners) == 1 else None
        else:
            datasets = {indexed["link_id"]}
            own = _row_entry(indexed)
        found.append(
            _Video(
                manifest=manifest,
                stem=video_stem,
                own=own,
                indexed=indexed is not None,
                camera="" if indexed is None else indexed["camera"],
                datasets=datasets,
                rows=_candidate_rows(rows, own),
            )
        )

    claimants: dict[Entry, list[_Video]] = {}
    for video in found:
        entries = {_row_entry(row) for row in video.rows}
        if len(entries) == 1:
            claimants.setdefault(entries.pop(), []).append(video)

    pairs: list[tuple[dict[str, object], Path]] = []
    videos: list[tuple[str, str]] = []
    chosen: list[dict[str, str]] = []
    for video in found:
        entry = _row_entry(video.rows[0])
        row_datasets = {row["link_id"] for row in video.rows}
        video_entry = entry if video.own is None else video.own
        row = _row_of_video(
            cameras,
            video,
            claimants.get(entry, []),
            set().union(*(listed.get((i, video_entry), ()) for i in video.datasets)),
            set().union(*(listed.get((i, entry), ()) for i in row_datasets)),
            converting.union(*(media[i] for i in video.datasets | row_datasets)),
            mapped=video_stem_to_sequence is not None,
        )
        if isinstance(row, str):
            refused.append(f"{video.manifest['video_path']}: {row}")
            continue
        require_pixel_positions(
            ds,
            row["group"],
            row["sequence"],
            "tracks_to_yolo_pose",
            schema=recorded_schema(row),
        )
        pairs.append((video.manifest, ds.resolve_path(row["abs_path"])))
        chosen.append(row)
        videos.append((video.stem, video.camera))

    # Every table is read below, so one without a stored file refuses the call
    # before a video is read.
    refuse_source_rows(ds, chosen, "tracks_to_yolo_pose")

    print(f"[tracks_to_yolo_pose] Matched: {len(pairs)} video-track pairs")
    if unmatched:
        print(f"  Unmatched: {len(unmatched)} videos: {unmatched[:5]}")
    for refusal in refused:
        print(f"[tracks_to_yolo_pose] left out {refusal}", file=sys.stderr)

    if not pairs:
        raise RuntimeError("\n".join(["No video-track matches found.", *refused]))

    names = _output_names(videos)

    # ── Per-video conversion ──
    per_video_dir = output_dir / "_per_video"
    if per_video_dir.exists():
        shutil.rmtree(per_video_dir)
    rng = np.random.RandomState(seed)

    total_labels = 0
    total_skipped = 0

    for i, ((manifest, track_path), (video_name, _)) in enumerate(
        zip(pairs, names, strict=True)
    ):
        video_meta = manifest["video_meta"]
        img_w, img_h = video_meta["width"], video_meta["height"]
        df_track = pd.read_parquet(track_path)

        # Verify pose columns exist
        missing = [c for c in pose_x_cols + pose_y_cols if c not in df_track.columns]
        if missing:
            print(f"  [{video_name}] Missing columns: {missing[:4]}... - skipping")
            continue

        vid_dir = per_video_dir / video_name
        for subset in ("train", "valid", "test"):
            (vid_dir / subset / "images").mkdir(parents=True, exist_ok=True)
            (vid_dir / subset / "labels").mkdir(parents=True, exist_ok=True)

        # Assign frames to splits
        frame_files = manifest["files"]
        n_frames = len(frame_files)
        indices = rng.permutation(n_frames)
        n_train = int(n_frames * split[0])
        n_valid = int(n_frames * split[1])

        split_map: dict[int, str] = {}
        for j, idx in enumerate(indices):
            if j < n_train:
                split_map[idx] = "train"
            elif j < n_train + n_valid:
                split_map[idx] = "valid"
            else:
                split_map[idx] = "test"

        video_labels = 0
        video_skipped = 0

        for j, rec in enumerate(frame_files):
            frame_idx = rec["frame_index"]
            img_path = Path(rec["path"])
            subset = split_map[j]

            df_frame = df_track[df_track["frame"] == frame_idx]
            if df_frame.empty:
                video_skipped += 1
                continue

            label_lines: list[str] = []
            for animal_id in sorted(df_frame["id"].unique()):
                row_a = df_frame[df_frame["id"] == animal_id]
                px = row_a[pose_x_cols].values.ravel()
                py = row_a[pose_y_cols].values.ravel()
                line = _keypoint_to_yolo_label(
                    px, py, img_w, img_h, class_id, bbox_padding
                )
                if line:
                    label_lines.append(line)

            if not label_lines:
                video_skipped += 1
                continue

            # Symlink image
            img_dest = vid_dir / subset / "images" / img_path.name
            if not img_dest.exists():
                img_dest.symlink_to(img_path.resolve())

            # Write label
            lbl_dest = vid_dir / subset / "labels" / (img_path.stem + ".txt")
            lbl_dest.write_text("\n".join(label_lines) + "\n")
            video_labels += 1

        total_labels += video_labels
        total_skipped += video_skipped
        print(
            f"  [{i + 1}/{len(pairs)}] {video_name}: "
            f"{video_labels} labels, {video_skipped} skipped"
        )

    print(f"  Total: {total_labels} labels, {total_skipped} skipped")

    # ── Merge per-video into single dataset ──
    merged_dir = output_dir / "_merged"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    for subset in ("train", "valid", "test"):
        (merged_dir / subset / "images").mkdir(parents=True, exist_ok=True)
        (merged_dir / subset / "labels").mkdir(parents=True, exist_ok=True)

    merged_count = 0
    for video_name, prefix in names:
        src_root = per_video_dir / video_name
        if not src_root.exists():
            continue

        for subset in ("train", "valid", "test"):
            src_imgs = src_root / subset / "images"
            src_lbls = src_root / subset / "labels"
            if not src_imgs.exists():
                continue
            for img_file in src_imgs.iterdir():
                dest_name = f"{prefix}__{img_file.name}"
                real_src = img_file.resolve() if img_file.is_symlink() else img_file
                shutil.copy2(real_src, merged_dir / subset / "images" / dest_name)
                lbl_file = src_lbls / (img_file.stem + ".txt")
                if lbl_file.exists():
                    shutil.copy2(
                        lbl_file,
                        merged_dir
                        / subset
                        / "labels"
                        / f"{prefix}__{img_file.stem}.txt",
                    )
                merged_count += 1

    # Remove empty test split
    test_imgs = merged_dir / "test" / "images"
    if test_imgs.exists() and not any(test_imgs.iterdir()):
        shutil.rmtree(merged_dir / "test")

    print(f"[tracks_to_yolo_pose] Merged {merged_count} pairs -> {merged_dir}")
    return merged_dir
