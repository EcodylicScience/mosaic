from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.pipeline._utils import FeatureMeta
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.loading import CoreSelector
from mosaic.core.pipeline.run import build_feature_meta, build_output_path
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.writers import (
    ComplexOutputColumn,
    refuse_complex_columns,
    trim_feature_output,
    write_output,
    write_parquet_atomic,
    write_parquet_digested,
)


@pytest.fixture
def meta(tmp_path):
    return FeatureMeta(
        group="g1",
        sequence="s1",
        out_path=tmp_path / "g1__s1.parquet",
    )


def _selector(first: int, last: int) -> CoreSelector:
    return CoreSelector(order_col="frame", first=first, last=last, entry_key="g__s2")


class TestTrimFeatureOutput:
    def test_trim_keeps_the_entry_and_drops_its_neighbours(self):
        df = pd.DataFrame({"frame": range(10), "a": range(10)})
        trimmed = trim_feature_output(df, _selector(2, 7))
        assert list(trimmed["frame"]) == [2, 3, 4, 5, 6, 7]

    def test_trim_is_a_noop_when_the_output_is_all_core(self):
        df = pd.DataFrame({"frame": range(5), "a": range(5)})
        assert len(trim_feature_output(df, _selector(0, 4))) == 5

    def test_trim_none_returns_none(self):
        assert trim_feature_output(None, _selector(0, 5)) is None

    def test_trim_survives_a_feature_that_reordered_its_rows(self):
        """The defect the row offsets could not survive.

        A feature sorting by ``(id, frame)`` scatters the entry's rows into one
        block per individual, so a positional window lands on the wrong ones --
        with the right row *count*, which is why it read as correct.
        """
        frames = [7, 8, 9] + list(range(10, 14))
        df = pd.DataFrame({"frame": frames * 2, "id": [0] * 7 + [1] * 7}).sort_values(
            ["id", "frame"]
        )
        trimmed = trim_feature_output(df, _selector(10, 13))
        assert sorted(trimmed["frame"].unique()) == [10, 11, 12, 13]
        assert len(trimmed) == 8

    def test_trim_survives_a_feature_that_dropped_rows(self):
        """A filtered output is shorter than its input, which offsets mis-slice."""
        df = pd.DataFrame({"frame": [7, 9, 11, 13, 21], "a": range(5)})
        trimmed = trim_feature_output(df, _selector(10, 19))
        assert list(trimmed["frame"]) == [11, 13]

    def test_trim_refuses_an_output_with_no_frame_axis(self):
        """A per-sequence summary cannot be told from its neighbours' rows."""
        df = pd.DataFrame({"mean_speed": [1.0]})
        with pytest.raises(ValueError, match="does not carry it"):
            trim_feature_output(df, _selector(0, 5))

    def test_trim_refuses_when_nothing_matches_the_entry(self):
        """Rows addressed to frames the entry does not cover are not "no rows".

        Writing an empty parquet here would read as an entry that legitimately
        produced nothing, hiding a feature that re-based the frame axis.
        """
        df = pd.DataFrame({"frame": [100, 101], "a": [1, 2]})
        with pytest.raises(ValueError, match="kept no rows"):
            trim_feature_output(df, _selector(0, 5))


class TestWriteOutput:
    def test_write_dataframe(self, meta: FeatureMeta) -> None:
        df = pd.DataFrame(
            {"frame": [0, 1], "val": [1.0, 2.0], "sequence": ["s1", "s1"]}
        )
        digest = write_output(meta, df)
        assert meta.out_path.exists()
        assert digest == file_digest(meta.out_path)
        result = pd.read_parquet(meta.out_path)
        assert len(result) == 2

    def test_write_none_creates_empty(self, meta: FeatureMeta) -> None:
        _ = write_output(meta, None)
        assert meta.out_path.exists()
        assert len(pd.read_parquet(meta.out_path)) == 0

    def test_failed_write_leaves_no_partial_or_temp(self, meta, monkeypatch):
        """A write that raises mid-way leaves no output and no temp residue."""

        def boom(self, *a, **k):  # noqa: ANN001, ANN002, ANN003
            raise RuntimeError("disk full")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
        with pytest.raises(RuntimeError):
            write_output(meta, pd.DataFrame({"a": [1, 2]}))
        assert not meta.out_path.exists()
        assert list(meta.out_path.parent.glob("*.tmp")) == []

    def test_failed_write_preserves_existing_output(self, meta, monkeypatch):
        """A failed re-write never clobbers a pre-existing valid output."""
        write_output(meta, pd.DataFrame({"a": [1, 2, 3]}))
        assert len(pd.read_parquet(meta.out_path)) == 3

        def boom(self, *a, **k):  # noqa: ANN001, ANN002, ANN003
            raise RuntimeError("disk full")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
        with pytest.raises(RuntimeError):
            write_output(meta, pd.DataFrame({"a": [9]}))
        # Old file intact, temp cleaned up.
        assert len(pd.read_parquet(meta.out_path)) == 3
        assert list(meta.out_path.parent.glob("*.tmp")) == []

    def test_a_write_that_must_not_create_its_directory_raises_and_creates_nothing(
        self, tmp_path: Path
    ) -> None:
        """A worker writes into the run root and never recreates one a removal deleted."""
        missing = FeatureMeta(
            group="g1", sequence="s1", out_path=tmp_path / "removed" / "g1__s1.parquet"
        )

        with pytest.raises(FileNotFoundError):
            write_output(missing, pd.DataFrame({"a": [1]}), create_parent=False)

        assert list(tmp_path.iterdir()) == []

    def test_a_write_creates_its_directory_by_default(self, tmp_path: Path) -> None:
        meta = FeatureMeta(
            group="g1", sequence="s1", out_path=tmp_path / "made" / "g1__s1.parquet"
        )

        _ = write_output(meta, pd.DataFrame({"a": [1]}))
        assert meta.out_path.exists()

    def test_output_permissions_respect_umask(self, meta):
        """Output is not left at mkstemp's private 0600 mode."""
        from mosaic.core.pipeline._utils import _UMASK

        write_output(meta, pd.DataFrame({"a": [1]}))
        mode = meta.out_path.stat().st_mode & 0o777
        assert mode == (0o666 & ~_UMASK)  # umask-respecting, not 0o600


class TestTheParquetWriters:
    def test_the_digested_writer_returns_the_digest_of_the_file_it_wrote(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "made" / "t.parquet"

        written = write_parquet_digested(pd.DataFrame({"a": [1, 2]}), path)

        assert written == file_digest(path)
        assert len(pd.read_parquet(path)) == 2

    def test_the_two_writers_write_the_same_bytes(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]})

        _ = write_parquet_atomic(df, tmp_path / "plain.parquet")
        _ = write_parquet_digested(df, tmp_path / "digested.parquet")

        assert file_digest(tmp_path / "plain.parquet") == file_digest(
            tmp_path / "digested.parquet"
        )

    def test_neither_writer_creates_a_directory_it_is_told_not_to(
        self, tmp_path: Path
    ) -> None:
        df = pd.DataFrame({"a": [1]})

        with pytest.raises(FileNotFoundError):
            _ = write_parquet_atomic(
                df, tmp_path / "a" / "t.parquet", create_parent=False
            )
        with pytest.raises(FileNotFoundError):
            _ = write_parquet_digested(
                df, tmp_path / "b" / "t.parquet", create_parent=False
            )

        assert list(tmp_path.iterdir()) == []

    def test_a_failed_digested_write_leaves_the_old_file_and_no_temp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "t.parquet"
        _ = write_parquet_digested(pd.DataFrame({"a": [1, 2, 3]}), path)
        before = file_digest(path)

        def boom(self: pd.DataFrame, *args: object, **kwargs: object) -> None:
            raise RuntimeError("disk full")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
        with pytest.raises(RuntimeError):
            _ = write_parquet_digested(pd.DataFrame({"a": [9]}), path)

        assert file_digest(path) == before
        assert list(tmp_path.glob("*.tmp")) == []


class TestBuildFeatureMeta:
    def test_basic(self, tmp_path):
        meta = build_feature_meta("group1", "seq1", tmp_path)
        assert meta.group == "group1"
        assert meta.sequence == "seq1"
        assert meta.out_path.parent == tmp_path

    def test_empty_group(self, tmp_path):
        meta = build_feature_meta("", "seq1", tmp_path)
        assert "__" not in meta.out_path.name  # no double-underscore prefix


class TestBuildOutputPath:
    def test_with_group(self, tmp_path):
        path = build_output_path("g1", "s1", tmp_path)
        assert path.name.endswith(".parquet")
        assert path.parent == tmp_path

    def test_without_group(self, tmp_path):
        path = build_output_path("", "s1", tmp_path)
        assert "__" not in path.name or path.name.startswith("__") is False


class TestRefuseComplexColumns:
    """A complex column is refused by name before the parquet write fails on it."""

    def test_the_refusal_names_the_feature_entry_column_and_dtype(self) -> None:
        df = pd.DataFrame(
            {"frame": [0, 1], "mode_1": np.array([1 + 0j, 2 + 0j], dtype=np.complex128)}
        )

        with pytest.raises(ComplexOutputColumn) as raised:
            refuse_complex_columns(df, feature="pca-fit", entry="g1__s1")

        error = raised.value
        assert isinstance(error, ClassifiedError)
        assert error.error_kind == "invalid"
        assert (error.feature, error.entry, error.columns) == (
            "pca-fit",
            "g1__s1",
            {"mode_1": "complex128"},
        )
        message = str(error)
        for named in ("pca-fit", "g1__s1", "mode_1", "complex128"):
            assert named in message
        assert "real and imaginary" in message

    def test_every_complex_column_is_named_and_the_others_are_not(self) -> None:
        df = pd.DataFrame(
            {
                "a": np.array([1j], dtype=np.complex64),
                "b": [1.0],
                "c": np.array([1j], dtype=np.complex128),
            }
        )

        with pytest.raises(ComplexOutputColumn) as raised:
            refuse_complex_columns(df, feature="f", entry="g__s")

        assert raised.value.columns == {"a": "complex64", "c": "complex128"}
        assert "'b'" not in str(raised.value)

    def test_a_real_table_and_no_table_pass(self) -> None:
        refuse_complex_columns(
            pd.DataFrame({"a": [1.0], "b": ["x"]}), feature="f", entry="g__s"
        )
        refuse_complex_columns(None, feature="f", entry="g__s")
