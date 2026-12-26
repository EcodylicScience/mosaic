# Write a converter for your format

A track converter reads one raw file and returns one schema-valid table: per frame, per
individual, with `frame, time, id, group, sequence, X, Y`. Keypoints (`poseX*` /
`poseY*`) are optional. mosaic writes the result to
`tracks/<variant>/<group>__<sequence>.parquet` and indexes it, unless the conversion
[leaves it unstored](#convert-deterministically).

Check [the track formats reference](../../reference/track-formats.md) first. Twenty
converters ship, and one may already read your files.

## Two worked examples

Both notebooks define a converter, run it, and check the result. Each covers a
different hard case, and together they are the fastest way in.

- [**collective-motion-shiners.ipynb**][shiners] — several files make one
  recording, and neither identity nor frame numbering survives the joins. Shows
  `merges_per_sequence`, a custom schema lifting one forbidden column, and
  coordinates converted back to pixels.
- [**collective-motion-zebrafish.ipynb**][zebrafish] — a tracker that locates **no
  keypoints at all**, and metadata that disagrees with its own trajectories.

[`track_converter_template.py`][template] is a skeleton to copy;
[`deeplabcut.py`][deeplabcut] is the smallest shipped converter.

## Three questions

1. **How do files and sequences correspond?** One file, one sequence is the default. For
   one file holding several sequences, set `enumerable = True` and implement
   `enumerate_sequences`, *and* pass `--multi-sequences-per-file` on the source —
   without the flag the file becomes a single entry with no warning. A sequence that
   fails to convert is reported as a failed entry, and the file's other sequences still
   convert. For several files making one sequence, set `merges_per_sequence = True` and
   override `sequence_from_stem`. The two are mutually exclusive. A format of one file
   per sequence also overrides `sequence_from_stem` to drop a suffix that is part of its
   file type, as `sleap_slp` drops `.pkg`. Merged files must
   number their frames across the sequence, because a repeated (frame, id) row, or an id
   whose frame ranges overlap in two of the files, fails the entry.
2. **Does your tracker measure something `mosaic_v1` forbids?** Velocity, speed,
   heading and the weighted centroid belong to features. If your tracker genuinely
   measures one, declare a schema that `extends="mosaic_v1"` and `allows` exactly
   that column; otherwise emit `mosaic_v1` and let a feature derive it.
   A column your source file records, written under a name outside `DERIVED_COLUMNS`,
   is different: a converter may carry it as recorded data, under the source's name or
   a declared rename, such as a tracker's smoothed position or per-frame distance. It
   computes none of them. [Carrying recorded columns](#carrying-recorded-columns) says
   how.
3. **Are your coordinates already video pixels?** `mosaic_v1` says they are, and
   nothing checks it — a scaled table validates cleanly and every downstream
   distance is wrong by a factor nobody recorded. Convert in the converter, reading
   the factor from the file rather than from a parameter. A 3D source is not in pixels
   at all: declare `mosaic_world_v1` (meters, right-handed, +Z up, with a `Z` column)
   and convert into that frame. When the file records no factor, make the factor and any
   axis change parameters, as `zebrafish_3d_workflow_csv` and `sdannce_mat` do, so that
   they enter the variant's identifier. `track_library/world_frame.py` holds the
   validator of the unit and axes parameters, the transform and the body center.

[What a tracker reports, and in what units](../../concepts/tracks.md) has the rules
behind all three.

## Declare `output_schema`

Set it on the class, as `mosaic_v1` for a table in video pixels. It has no default:
`register_track_converter` raises a `ValueError` naming the class when the class
declares none, or declares a name that is not a registered track schema. If you
define your own schema, register it before the converter, or
[ship it in your package](#shipping-a-track-schema).

## Declare `carries_tracklets`

Set it on the class: `True` when the `id` column follows one animal over the video,
`False` when ids restart or number detections each frame, and `None` when the file
cannot say. The tracks index records the answer, and a step that needs ids following
an animal refuses tracks recorded `False`. `None` records no answer and refuses
nothing.

## Declare `writes_keypoints`

Set it to `True` only when every table the converter writes holds a `poseX` and a
`poseY` column family (and `poseZ` under a 3D schema). It defaults to `False`, and a
converter that writes keypoints only when its source holds a body or a pose model
keeps the default. Recipe validation reads it for a feature that names the
`convert-tracks` step writing its tracks: the keypoint families, and the columns
that `output_schema` requires, are then guaranteed by the converter's declared
schema, and the "may be missing from its merged input" caution is gone. A recipe that
reads the dataset's existing tracks, or a converter that does not declare it, keeps
the caution. Declaring it moves no tracks variant and needs no `version` bump.
`converter_problems` converts the sample and reports a table without the families.

## Declare the optional hooks

Two declarations are optional.

**Keep empty frames.** A converter that can write a row for every frame and individual
the file records, with NaN where it has none, declares
`keep_empty_frames: KeepEmptyFrames = False` on its params, with the default that suits
the format. Import `KeepEmptyFrames` from `mosaic.core.track_converter`. Drop the field
from the variant while it holds its default, so a conversion that never sets it keeps
its variant:

```python
@override
def identity_dump(self) -> dict[str, object]:
    return self.drop_at_default(super().identity_dump(), ("keep_empty_frames",))
```

**Record the frame count.** A converter whose file records its frame count overrides
`frames_read(path)` to return it, read from the file's shape rather than its data. It
raises `OSError` or `ValueError` on a file it cannot read, and mosaic then leaves the
count blank and prints a warning naming the file. Every conversion records the count in
the tracks index, and `mosaic measure-tracks --apply` asks the converter again to fill
a conversion that lacks it. The base returns `None`, which records no count. Keep the
base where one file's count is not a sequence's: an enumerable converter, and a format
whose frame numbers have gaps.

## Files beside the source

A converter that reads another file beside its source overrides `companion_files(path)`
to list it. The Tracktor converters do: the raw table is timed by the corrected table of
the same run, and the corrected converter lists the raw table whatever its params. A
change to either file makes both conversions stale.

```python
@override
def companion_files(self, path: Path) -> tuple[Path, ...]:
    sibling = path.with_name(path.stem + ".meta.json")
    return (sibling,) if sibling.is_file() else ()
```

The hook returns the files in the source's directory that `convert` may read, only those
that exist now, sorted, and never the source itself. It reads no file's content. A scan
records each listed file's checksum in the tracks index, beside the source's own. A
companion that changes, appears or disappears then makes the conversion stale, and the
next `convert-tracks` runs it again. Without the hook, an edit to such a file leaves the
table looking current.

The hook takes no params, because a scan runs before any conversion has params. List a
companion whatever the params would decide: a converter that reads the file only under
one setting still lists it, and pays one conversion when the file changes. `convert`
reads beside its source only the files the hook lists. A file it reads that the hook
does not list changes the table without marking it stale. The base lists nothing, and a
converter that reads nothing beside its source keeps it.

A converter whose `convert` cannot run without a companion declares `correction_format`,
the format that a correction of its files is promoted as. The raw Tracktor converter is
one: it needs the corrected table beside its file for the time. A correction lands in
`tracks_raw/` alone, as `corrected.rev<N>`, so it has no companion for `companion_files`
to find by the source's name. `promote_correction` then refuses the format and names the
one to promote instead, such as `correction_format = "tracktor_corrected_tsv"`. A class
that declares it overrides `companion_files` and names a registered format other than
its own. Leave it unset, the default, when a promoted file converts alone.

## Convert deterministically

The same raw file, companion files and params must give the same values. Do not use
unseeded randomness, the clock, or an order taken from a set or a directory listing. A
dataset can [leave its tables unstored](import.md#convert-without-storing-the-tables),
and `convert` then runs again at each read. A read that gives other values than the
first conversion is refused.

A file that only a param names, such as a calibration file elsewhere on disk, is not
part of a scan's checksums. A change to it shows only as other values at a read. Give
the converter a second param for the file's digest. A new file then gives a new variant.
Or list the file in [`companion_files`](#files-beside-the-source) when it lies in the
source's directory.

Raising the class's `version` means that entries left unstored under the old version
cannot be read until they are converted again. Tables of files that merge into one
sequence, or of a file with several sequences, cannot be left unstored.

## Carrying recorded columns

A converter carries a column its source records and computes none. Keep the source's
name, or take a rename that a param declares, so the variant records the name that the
output holds. A tracker's smoothed position, per-frame distance or heading is data the
file records. A feature computes a velocity from positions, because it chooses and
records the method, and `mosaic_v1` forbids the names in `DERIVED_COLUMNS`.

A carried length is in pixels, like `X` and `Y`, and the scale features must scale it.
Add its name to `CARRIED_LENGTH_NAMES` in `mosaic.core.length_columns`, which
`scale-to-cm` and `scale-to-bl` read through `scalable_columns`. A length left out stays
in pixels beside scaled columns, and nothing marks it. Adding a name changes what a
default run of both features writes, so bump their `version`. Both are changes to mosaic
itself: a converter in a package writes a carried length under a name that
`scalable_columns` already scales. Refuse a rename that puts a length under a name
`scalable_columns` skips, or another column under a name it scales. Refuse a name that
starts with a prefix in `KEYPOINT_PREFIXES` or `POINT_SET_PREFIXES` from the same
module, or contains `#`: a carried value is not a keypoint, and a smoothed centroid
written as `poseX0` is the fabricated keypoint that `mosaic_v1` forbids. The Tracktor
converter's `carry` is an example.

## Load the raw file safely

A converter may read a file someone else made, so loading it must not run anything the
file stores. Never use `allow_pickle=True`, `pd.read_pickle`, `pd.read_hdf` or `pickle`
on a raw file. The helpers in `mosaic.core.track_library.safe_load` cover the usual
formats:

- `check_npz` checks an `.npz` before `np.load(path, allow_pickle=False)` reads it.
- `check_hdf5_file` checks an HDF5 file before h5py reads it, and
  `read_pandas_hdf_frame` reads a pandas DataFrame from one.
- `checked_hdf5_datasets` looks up the datasets a converter names in an open HDF5
  group, leaves out the names the group lacks, and refuses a link, a group, a dataset
  that is not stored in the file, and datasets that together take more than
  `MOSAIC_RAW_ARRAY_LIMIT_BYTES` once read as the dtype you give. It reads no data, so
  call it before `np.asarray` on a dataset.
- `mat_file_variables` lists a MATLAB v5 MAT-file's variables as name, shape and class,
  and `load_mat_variables` reads the named ones. Both refuse a file that would load to
  more than `MOSAIC_RAW_ARRAY_LIMIT_BYTES` and a MATLAB v7.3 file, and a file that
  stores an object, a sparse matrix, a function or an opaque value. Never read a
  MAT-file with `loadmat` or `whosmat` directly: it would skip the bound.
- `require_within_limit` refuses arrays that declare more bytes than
  `MOSAIC_RAW_ARRAY_LIMIT_BYTES` allows.
- A format only unpickling can read goes through `load_pickled_npy_dict`, which refuses
  the file unless `MOSAIC_TRUST_PICKLED_FILES=1`. Pass the safe form of the same data,
  such as JSON, so the refusal tells the user what to convert to.

A refusal raises `UnsafeRawFileError`, so a batch conversion fails that entry and goes
on. `tests/meta/test_converters_do_not_unpickle.py` fails a converter that unpickles
outside `safe_load`.

## Shipping it

Three routes reach a converter, and where it lives decides which processes find
it.

**An installed package** is found by every process that has the package: the
command line, a queue's workers and mosaic-api. Declare the converter in the
package's `pyproject.toml`:

```toml
[project.entry-points."mosaic.track_converters"]
acme__ctrax_mat = "acme_tracks.converters:CtraxMatConverter"
```

The entry point's name is the converter's `src_format`, and its object is the
`TrackConverter` subclass. The `src_format` is a namespace and a name joined by
two underscores, such as `acme__ctrax_mat`. The namespace is lowercase
letters and digits with single underscores, and the name is lowercase letters,
digits and underscores. No built-in format contains `__`, so mosaic can add a
format later without taking the name of one you already use. Name the namespace
after your package. mosaic does not check that it matches. A plugin module may
register its classes with `@register_track_converter` or leave that to the
entry points.

The conversion and the plan that names the format run only where the package is
installed. Install it in the environment of the command line, in every queue
worker image and in the environment of mosaic-api, which validates recipes. A
recipe that names a format a process has not installed fails planning with a
message that names the format. Nothing falls back to another format. The tracks
index records the package and its version in the `converter_distribution`
column of each table it converted. That record is not part of the variant's
identifier, so a new release of the package that leaves the output unchanged
keeps the variant. Raise the class's `version` when its output changes.

mosaic refuses an entry point rather than guess, and the built-ins keep
working. It refuses one whose name is a built-in's, repeats another entry
point's name or breaks the namespace rule. It refuses one whose class is not a
`TrackConverter`, whose `src_format` differs from the entry point's name, whose
`version` is not digits separated by dots or which fails to load. The built-in
keeps a name that an entry point repeats. Asking for any other refused format
raises an error that names the entry point and its package.

**A notebook** is the Python-only route. Register the class with
`@register_track_converter` before the first call that names the format. A
fresh `mosaic` process never runs the cell, so the command line refuses the
format by name. A cell run again replaces its class, because a class of the
same module and name takes over the registered one. A class of another module
or name cannot take a format that is registered: give it a `src_format` of its
own.

### Shipping a track schema

A package that declares its own schema names it in the entry point group
`mosaic.track_schemas`. Every process that has the package then knows it:

```toml
[project.entry-points."mosaic.track_schemas"]
acme__fish_v1 = "acme_tracks.schemas:FISH"
```

The entry point's name is the schema's `name`, and its object is a
`TrackSchema`. The name follows the rule of a format: a namespace and a name
joined by two underscores. A schema that `extends` a built-in one, such as
`mosaic_v1`, inherits its columns, its space and its pose axes, and its tables
read as tables of that family. A schema that extends nothing states its `space`.
mosaic refuses an entry point whose schema has no space, one whose name two entry
points declare or one that fails to load, and the built-ins keep working.

A converter names the schema as its `output_schema`. When the schema's own
module also holds the converter class, either call `register_track_schema(FISH)`
above a class that `@register_track_converter` decorates, because the entry
point registers the object only after the module has loaded, or leave the class
undecorated and declare it in `mosaic.track_converters`. A module may also
register its schema itself and declare no entry point, but then only a process
that imports the module knows the schema.

A table keeps the name of its schema, and the tracks index records beside it the
built-in schema that it builds on (`std_format_base`) and its space
(`std_format_space`). A machine without your package reads its tables by that
record ([The schema families](../../concepts/tracks.md#the-schema-families)). A
released schema must therefore keep what it extends and its space: changing
either makes the stored tables refuse the installed schema. Give the changed
schema a new name instead.

**In the tree**, add the module to [`core/track_library/`][library] and make
two edits to its `__init__.py`: `from . import myformat`, **and** `"myformat"`
in `__all__`. The import line alone fails lint with `F401`. A built-in format
has no `__` in its name (`tests/meta/test_track_format_names.py`). The CLI then
works:

```bash
mosaic sources add -m dataset.yaml --kind tracks --path /data/myformat_out \
    --patterns '*.npz' --src-format myformat_npz
mosaic scan -m dataset.yaml --kind tracks
mosaic convert-tracks -m dataset.yaml
```

`--patterns` must cover your extension. It defaults to `*.npy`, `*.h5`, `*.csv`, so
a `.npz` format matches nothing and converts zero rows without failing.

### What the tests then check

`converter_problems` in `mosaic.core.track_library.conformance` returns one
sentence for each way a converter class breaks the contract, and an empty list
when it conforms. It checks that the class declares `version`,
`carries_tracklets` and `output_schema` itself or in a parent below
`TrackConverter`, that `version` is a run identifier's version segment, that
the registry, when it holds a class under its `src_format`, holds this one,
that a merging format overrides `sequence_from_stem`, that no format is both
`enumerable` and `merges_per_sequence`, and that `Params` does not hash a
`group`, a `sequence` or a `group_from`. Given a sample file it also converts
it, validates the table against `output_schema`, and checks the frame count:
`frames_read` of the sample must be `None` or no smaller than the number of
distinct `frame` values in the table, and must not raise. A converter that declares
`writes_keypoints` must write every keypoint family of its schema in the sample's
table. It calls `companion_files` on the sample too, and requires that it does not
raise and that it lists paths that are sorted, without repeats, existing files in the
sample's directory, and not the sample itself. A class with a `correction_format`
must override `companion_files`, and the format it names must be registered and not
its own. A package tests its own converter with one call:

```python
from pathlib import Path

from acme_tracks.converters import IdTrackerMatConverter
from mosaic.core.track_library.conformance import converter_problems

SAMPLE = Path(__file__).parent / "data" / "sample.mat"


def test_the_converter_conforms() -> None:
    assert converter_problems(IdTrackerMatConverter, SAMPLE) == []
```

Pass `params=` when the sample needs a converter setting. The registry test
[`test_track_converters.py`][tests] calls the same helper for every built-in,
so an in-tree converter meets it the moment its import line lands. Add a
per-format test beside it, converting a synthetic fixture written into
`tmp_path`.

[deeplabcut]: https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/core/track_library/deeplabcut.py
[template]: https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/core/track_library/track_converter_template.py
[library]: https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/core/track_library/__init__.py
[tests]: https://github.com/EcodylicScience/mosaic/blob/main/tests/core/track_library/test_track_converters.py
[shiners]: https://github.com/EcodylicScience/mosaic/blob/main/notebooks/collective-motion-shiners.ipynb
[zebrafish]: https://github.com/EcodylicScience/mosaic/blob/main/notebooks/collective-motion-zebrafish.ipynb
