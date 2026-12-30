# Import tracks you already have

If tracking was done somewhere else, mosaic can read and convert the files for further analysis.  Three steps: declare where the files are, scan, convert.

```bash
mosaic sources add -m dataset.yaml --kind tracks \
    --path /data/trex_out --patterns '*.npz' --src-format trex_npz
mosaic scan -m dataset.yaml --kind tracks
mosaic convert-tracks -m dataset.yaml
```

That writes `tracks/<variant>/<group>__<sequence>.parquet`, one per entry, and a row
per entry in the tracks index. From here every feature in the library reads them.
For large recordings you can [convert without storing the
tables](#convert-without-storing-the-tables).

The same thing from Python:

```python
from mosaic.core.dataset import open_dataset

ds = open_dataset("dataset.yaml")
ds.scan_tracks()
ds.convert_all_tracks()
```

`--source-format` converts the raw files of one format only, and `--json` reports the
tracks variants the conversion wrote into.

`--workers N` converts N raw files at once; the tables and index rows are those of a run
with one worker.

`--params` takes one set of converter settings. A dataset that holds several formats
gives each its own under `params_by_format`. A format the mapping does not name takes only
the top-level settings, and a named format's entry overrides them:

```bash
mosaic convert-tracks -m dataset.yaml \
    --params '{"params_by_format": {"sleap_analysis_h5": {"fps": 45.0}}}'
```

To convert some entries only, scope the command with `--entries group:sequence`
(repeatable), `--groups` or `--sequences`, which combine as a cross product, or
`--entries @name` for a saved selection. `mosaic run --kind convert-tracks` takes the
same options. A file that holds several sequences converts the ones the scope names:

```bash
mosaic convert-tracks -m dataset.yaml --source-format sleap_analysis_h5 \
    --entries group_a:seq_1
```

The scope is read against the raw files, so it works on a dataset with no media and on
one whose media covers only some of its entries. An entry, group or sequence that the
dataset does not hold is refused and named before anything is converted, and `--json`
reports the kind `not_found`. A scope whose names all exist and select no entry of the
raw files is refused too. In a recipe, a step scope and the request's scope narrow a
[`convert-tracks` step](#convert-as-a-recipe-step) the same way.

A name that a file holding several sequences may hold is accepted until the file is read.
If the file turns out not to hold it, the other entries are converted and kept, and the
command exits 1. `mosaic convert-tracks` prints its report as usual and names what it did
not find on standard error. Its `--json` report lists those names under `not_found`, and
its `status` is `partial`, or `failed` when nothing converted.
`mosaic run --kind convert-tracks` records the attempt as failed, and under `--json`
reports the kind `not_found`. Run the command again with the name corrected, and the
tables already written are current. A name that a file which could not be read may hold is
not reported as missing. A conversion of one format does not read the files of another
format. When such a file names no sequence, the message says that the name was not found
by the conversion of that format, and names the file. A `convert-tracks` step of a recipe
does not report such names.

A run in which some entries fail reports `partial` and exits 0. A run in which every
entry fails reports `failed` and exits 1; `converted` counts only the entries written
or already current. `--json` also gives `written`, the entries this call converted, and
`current`, the entries it found current and left as they were, so converting a second
day into a dataset that holds the first reports the first day as `current`. A
`convert-tracks` step that converted nothing is a cache hit.

## Convert as a recipe step

The conversion can be the first step of a recipe, so one request converts the tracks
and computes on them. Scanning stays a separate command: a conversion step whose
format has no scanned file is refused when the recipe is planned.

```json
{"id": "tracks", "type": "op", "kind": "convert-tracks",
 "params": {"source_format": "trex_npz"}},
{"id": "speed", "type": "feature", "feature": "speed-angvel",
 "inputs": ["tracks"], "tracks": {"step": "tracks"}}
```

`params` takes the converter's settings, and refuses one the converter does not
declare. One step converts one format. The `tracks` reference pins the variant the
step writes, which the plan names before the conversion runs. It is the variant of the
uploaded files: a promoted correction converts into a variant of its own, which a
recipe names by `tracks_run_id` like any other.

On a dataset with no tracks yet, the plan cannot know which entries the conversion
will write, so a step whose identity covers its entries, such as `extract-templates`,
shows as unresolved until the conversion has run. Each step names its run when it
starts.

A conversion step takes a step scope, and the request's own scope (`--group`, `--entry`)
narrows it too. With both set, the step converts the entries both select. The plan reads
the scope against the raw files of the step's format, so a request on a dataset that
holds no tracks yet still converts the raw entries it names:

```bash
mosaic pipeline run -m dataset.yaml --recipe @recipe.json \
    --step-scope 'tracks={"groups": ["day1"]}'
```

The plan refuses a scope that selects no raw file, naming the scope. A step that reads
the conversion's tracks must be narrowed to entries the conversion is narrowed to. Two
requests that scope one conversion to disjoint entries are not duplicates of each other,
and can run at once.

## Convert without storing the tables

A conversion writes one parquet table per entry. For a long recording these tables can
take as much disk space as the raw files, or more. With `store` set to `source`, the
conversion does not keep them. Each read of an entry converts its raw file again. The
tracks variant, the run ids and the results are those of stored tables.

```bash
mosaic convert-tracks -m dataset.yaml --store source
```

From Python, call `ds.convert_all_tracks(store="source")`. In a recipe, set it on the
conversion step:

```json
{"id": "tracks", "type": "op", "kind": "convert-tracks",
 "params": {"source_format": "deeplabcut", "store": "source"}}
```

The conversion still converts and checks every entry once. It takes about as long as one
that stores. It records each table's row count, columns and a digest of its values, and
removes the table. It fails an entry whose raw file changed since the last scan. Scan
again with `mosaic scan -m dataset.yaml --kind tracks`, then convert.

### When to use it

Leave the tables unstored when the raw files are large and already in a compact format,
few steps read them, and they stay reachable.

Store them when:

- several features read the same recordings, or a step uses `overlap_frames` or reads a
  [recording
  series](../pipelines/chain-steps.md#read-an-individual-across-a-divided-recording),
  because every read converts again, the neighbors included;
- the raw files are on slow storage, or on a share that is not always mounted;
- you need a step [that reads the table file](#what-is-refused);
- you copy or archive the dataset without the raw files;
- you open the dataset in mosaic-api or its web app, which report the table of such an
  entry as missing.

### What `store` does

| `store` | New entry | Entry with a stored table | Entry without a stored table |
| --- | --- | --- | --- |
| unset | stores a table | keeps the table | stays unstored |
| `table` | stores a table | keeps the table | stores a table |
| `source` | stores none | keeps the table | stays unstored |

The table describes entries that are up to date. An entry is out of date after a change
to its media, or to its raw file once a scan has seen it. A conversion makes it again in
the storage that `store` names, or else in the one it has. `--overwrite` does the same
for every entry in scope. `--store source --overwrite` therefore replaces stored tables,
and `--store table` stores them again. Feature results stay current when a table comes
out with the same values.

The choice belongs to an entry in one tracks variant. A conversion with other params or
another converter version writes another variant, which stores its tables unless you ask
for `source` again. So does a conversion after a change of `fps_default`, for each
format that can take its frame rate from it, also where `fps` or the entry's media gives
the rate. The first variant stays as it is, and its reads keep the rate it was converted
with.

`mosaic pipeline score` converts the held-out data with the recipe's `store`. A recipe
cannot set `overwrite`. Replace stored tables from the command line.

### What a read costs

- **Time.** Each step that reads tracks converts each entry at least once. It converts
  an entry once more for each neighbor that `overlap_frames` or a recording series reads
  it for, and once more for a fit. `load_tracks`, `yield_sequences`, `plan_values`
  iteration and `mosaic preview` convert too. Planning, and a run that is served from
  the cache, do not read the raw files.
  A read also writes and loads the temporary file, and checks that the raw files and the
  converted values are those that were recorded. For a table of 11 million rows this
  took about 33 seconds beside a conversion of 53 seconds.
- **Memory.** A conversion holds the whole table in memory, also for a step that uses a
  few columns of it. If a run runs out of memory, use fewer workers.
- **Temporary space.** Each read writes the table to a temporary file and removes it.
  The file goes to `TMPDIR`, or to the system's temporary directory when that is unset.
  It needs room for about one table per worker.

### What a plan shows

`mosaic pipeline plan` adds a caution to each feature step that reads tables that are
not stored: how often the step converts an entry, at least, and about how much memory
the largest entry takes, with one table per camera that the step reads. The tables of an
entry's neighbors in its recording can come on top. The plan counts the entries whose
raw file cannot be reached, warns of a converter that is not installed, and prints the
conversions of one entry over the whole recipe. It also warns where a read will be
refused: the converter is installed in another version than the table's variant records,
or the raw files or media of an entry changed since it was converted. With `--json`, each
step has `tracks_reads`, `converted_bytes` and `unreachable`.

### What is refused

The conversion is refused before it converts anything when it would leave unstored:

- files that merge into one sequence, as those of the three `trex_npz` formats do;
- a raw file that holds several sequences, such as a CalMS21 file or a [window
  file](#windows-of-another-dataset).

These need the stored table and refuse an entry without one:

- `resample-tracks`, `assign-arenas` and `assign-identities`;
- [label conversions that place events by time](../analysis/import-labels.md), such as
  BORIS;
- `upgrade-tracks`, pose training data made from tracks (`tracks_to_yolo_pose`), and a
  window conversion that reads this dataset's tracks;
- a dataset that reads the entry through a [link](../../dataset.md#link-a-dataset).

Each refusal names the remedy, `store: "table"`, and most give the command. A recipe
that sets `store: "source"` on a conversion and has a `resample-tracks`,
`assign-arenas`, `assign-identities` or timed label step over the entries it converts is
refused when it is planned, also when those tables are already stored. Set `store:
"table"` on the conversion step. Tables that are stored and up to date are kept.

`select-frames` needs a table that a tracker or an `infer-*` step wrote, and refuses
every converted one. Storing the table does not change that.

### When a read fails

A failed read raises `SourceReadFailed`, which names the entry, the cause and what to
do. A read is refused when:

- the raw file, or a file that the converter reads beside it, is unreachable or has
  changed;
- the entry's media changed since the conversion;
- the converter is not installed, or another version is installed. Upgrading a converter
  therefore means converting again, or installing the earlier version;
- the conversion gives other values than it gave before, for example after a file that a
  converter param names changed, or with a converter that gives other values at each
  run;
- the temporary directory is full or missing.

In a feature run the entry fails, and so does an entry that needs it as an
`overlap_frames` neighbor. The other entries are computed, and the run reads `partial`.
A fit that needs the entry fails the run. Finished results are still served and keep
their run ids, and a later run computes the entry once it can be read. A pipeline step
counts it as a [failed
entry](../../concepts/pipelines.md#failed-entries-waiting-and-quarantined).

### Copy or archive the dataset

A dataset with unstored tables can compute again only while its raw files are reachable.
Copy or archive them with it, and see [a share mounted at another
path](../../dataset.md#a-share-mounted-at-another-path) when they move. A mosaic up to
and including 0.33.0 [refuses to open the dataset](../../dataset.md#manifest-versions).
A script that opens `tracks/<variant>/<entry>.parquet` itself does not find a file
there. Read the entry with `ds.load_tracks`.

### Table files that stayed behind

A conversion that replaces a stored table with an unstored entry removes the file when
it ends. A file can stay, for example when the conversion ends early or the dataset has
uncommitted rows. It does not change a result. To remove such files, convert their
entries twice: with `--store table`, then with `--store source --overwrite`.

## One file per sequence

A format converts one raw file per sequence, apart from `trex_npz`, which merges the
files of one sequence, one per individual. A recording kept as several clips is one
sequence whose frames count across its clips, so give it one file numbered across them,
and not a file per clip. Two files of one format that name one sequence are refused: the
scan and `write_tracks_raw_index` refuse them, and a conversion that meets such rows in
an older index fails the sequence, naming both files, before it converts either. The
other sequences of the run convert. Remove the extra file from the raw index, or give
each file a sequence of its own, and convert again. A file that holds several sequences,
such as a CalMS21 file, names its sequences inside, and is not affected.

A [continuous group you declared
by hand](../../dataset.md#declare-a-recording-divided-by-hand) is not placed, and its
frames are not bounded. Number each of its files across the whole recording, as that
section says.

## Frames and positions inside the media

When a sequence's media is indexed, the conversion reads its frame count and picture
size from the media index, with no video opened, and refuses a table that lies outside
them:

- A table that holds a frame at or past the media's recorded frame count, plus 2 frames
  for each clip, is refused. A division of a stored recording keeps no such margin: a
  table numbered on the whole recording's axis is refused, and its frames must be
  numbered from 0.
- A table whose body center `X` lies more than 5% of the picture's width outside
  `[0, width]`, or `Y` more than 5% of its height outside `[0, height]`, is refused. The
  limit is the largest picture among the sequence's clips, and applies to a converter
  that emits pixels, not to `mosaic_cm_v1`.

A refusal is an entry error that names the sequence, the first frame or value outside,
and the limit. It usually means the file belongs to another sequence or was made at
another resolution. A sequence without indexed media, or whose media records no frame
count or size, is not bounded on that axis.

## A conversion that loses entries

A run that loses some entries finishes, lists each lost entry in `failed_entries`, and
reports `partial`. A run that loses every entry fails. In a request, the conversion step
then reads `partial` and its coverage lacks the lost entries. A step that does not
depend on which entries were in scope computes the entries that converted, and a lost
entry's output arrives under the same identifier once a later attempt converts it. A
step that does depend on its scope (a fit) is refused with a shortfall that names the
missing entries, or a file that holds several sequences and was lost whole, until the
request allows partial results (`--allow-partial`).

A file of several sequences that loses only some of them still reads complete, because
the sequences it did convert have tables. The lost sequence is reported by its entry
error and by the run's `partial` status, and not by coverage.

### Scope a multi-sequence import by groups or entries

Files of several sequences are rare (CalMS21 is the usual case). Scope an import of them
by `groups` or `entries`, which bound the file by its group. A scope by `sequences`
alone, a blank group, or the `infile` group policy cannot bound the file, so the
conversion reads every such file. The step then never reads complete, a rerun stalls,
and a step that depends on its scope is refused until `--allow-partial`.

## Converting at once

Do not run two conversions of one tracks variant at once from the command line. A run
removes the staged tables it finds that belong to no running attempt, and so removes
those of the other conversion, which then fails its entries as lost. A rerun converts
them, and no data is damaged. Two requests, or two queued conversions, that scope one
conversion to different entries are safe.

## The formats mosaic reads

Twenty-five converters are registered. `--src-format` names one, and the choice also
fixes which schema the output carries.

| `--src-format` | Reads | Emits |
| --- | --- | --- |
| `trex_npz` | TRex per-individual `.npz` that records `cm_per_pixel` (TRex 2.0.0 and later). An export with neither a `time` array nor a positive `frame_rate` is refused, because it has no rate to time its frames by. The three `trex_npz` formats refuse it alike | `trex_v2` |
| `trex_npz_scaled` | The same export from before TRex recorded that factor, with the factor supplied | `trex_v2` |
| `trex_npz_cm` | The same export where the factor is not recoverable, kept in centimeters | `mosaic_cm_v1` |
| `sleap_analysis_h5` | SLEAP HDF5 from `sleap-convert --format analysis` | `mosaic_v1` |
| `sleap_slp` | A [SLEAP labels file](#sleap-labels-files) (`.slp`) or package (`.pkg.slp`), read through `sleap-io` | `mosaic_v1` |
| `nwb_pose` | The ndx-pose `PoseEstimation` containers of a Neurodata Without Borders file (`.nwb`), read through `pynwb` and `ndx-pose` (the `nwb` extra). Each container is one id, its name is the `track_name`, and `time` is the file's own timestamps. Pixels only | `mosaic_v1` |
| `nwb_position` | The `SpatialSeries` of the `Position` and `BehavioralTimeSeries` containers of a Neurodata Without Borders file (`.nwb`), read through `pynwb` and `ndx-pose` (the `nwb` extra), in centimeters from each series' stated unit or the `unit` param. A container of one series is one id; a container of several needs `series_pattern`. `time` is the file's own timestamps | `mosaic_cm_v1` |
| `deeplabcut` | DeepLabCut `.csv` / `.h5`, single- and multi-animal — and Lightning Pose, which writes the same shape | `mosaic_v1` |
| `ultralytics_tracks` | Ultralytics tracker predictions parquet | `mosaic_v1` |
| `calms21_npy` | CalMS21 `.npy` arrays, when [you trust the files](#files-mosaic-will-not-unpickle) | `mosaic_v1` |
| `calms21_json` | The `.json` spelling of CalMS21. A [labels source](../analysis/import-labels.md#the-formats-mosaic-reads) over the same files declares `calms21_json` too | `mosaic_v1` |
| `zebrafish_3d_workflow_csv` | The per-experiment `.csv` of a zebrafish 3D tracking workflow: `frame_index` and `fish{n}_{part}_{axis}` columns in centimeters, empty fields as gaps. It records no frame rate. The workflow's default rate, and the published release's, is 140 fps: set `fps_default: 140` or pass `fps=140` for those files. `keep_empty_frames` keeps a fish's row on a frame where it has no value | `mosaic_world_v1` |
| `zebrafish_3d_workflow_h5` | The `.h5` of a zebrafish 3D tracking workflow: `tracks_dim_names` and the `(frames, fish, body points, 3)` arrays `tracks_3D_smooth` and `tracks_3D_raw`, in centimeters. It records no frame rate, and its ids count from 0. `arrays` picks the smooth points (the default), the raw ones or both, and every frame is kept by default. [The section below](#3d-workflow-hdf5) gives its datasets and refusals | `mosaic_world_v1` |
| `sdannce_mat` | The `.mat` files of an s-DANNCE study: the `sdannce` struct, with `m1` and `m2` in millimeters and ids from `ratint` and `ratp_int`. It records no frame rate. Set `fps_default: 50` or pass `fps=50` for the Klibaite et al. 2025 release. The release publishes a dyad session as two files, one per focal animal, and some cohorts add `_S-1` files. Index one file per session, or the session's animals appear twice. Index the files with `--patterns '*.mat'`, because the default track patterns are `*.npy`, `*.h5` and `*.csv`. The converter reads the rat cohorts' 23-keypoint layout, and files of the release's mouse cohort are unchecked | `mosaic_world_v1` |
| `tracktor_corrected_tsv` | The corrected `*_tracked_fixed_final.tsv` of a Tracktor run: one arena per file, `Fly<n>` ids that follow the animals. Time is its `seconds_total`. Frames before the release's frame 62 are dropped (`first_frame`), and `frame` is the release's number minus 1. Pixels, with `stimuli` and the recording's labels carried as columns. `keep_empty_frames` keeps the rows whose position is `NA`, and `carry` [adds columns the files record](#carrying-tracktors-own-columns) | `mosaic_v1` |
| `tracktor_raw_csv` | The raw `*_tracked.csv` of the same run, whose ids swap between animals. It has no time column, so the corrected `.tsv` beside it times the table, and a missing `.tsv` fails the entry. `keep_empty_frames` keeps the rows whose position is `NA`, and `carry` is refused | `mosaic_v1` |
| `idtracker_matlab_mat` | The `trajectories.mat` of a MATLAB idTracker run, a MATLAB v5 file of `(frames, fish, 2)` pixel positions whose ids follow the animals. The `datosegm.mat` beside it supplies the frame rate and, with `body_length`, the body length. `keep_empty_frames` is on by default, and `identity_probability` and `body_length` [add columns](#idtracker-trajectories). Index the files with `--patterns 'trajectories.mat'`, because the default track patterns read no `.mat` | `mosaic_v1` |
| `idtrackerai_csv` | The `trajectories.csv` of an idtracker.ai 5 or 6 export: `x1,y1,...,xN,yN` columns in pixels, one per animal and axis, which version 6 begins with a `seconds` column that is not read, whose ids follow the animals. The `attributes.json` and `id_probabilities.csv` beside it are its companions, and the first supplies the frame rate and, with `body_length`, the body length. Every frame is kept by default, and `identity_probability` and `body_length` [add columns](#idtrackerai-trajectories). A session holds three kinds of `trajectories.csv`, so index one by a pattern for its kind and name each sequence from its session folder | `mosaic_v1` |
| `idtrackerai_h5` | The `trajectories.h5` of an idtracker.ai 6 session: the `trajectories` dataset of `(frames, animals, 2)` pixel positions, whose ids follow the animals, and the `frames_per_second` and `body_length` attributes of the file, which supply the frame rate and, with `body_length`, the body length. The file holds the whole session, so it has no companions. Every frame is kept by default, and `identity_probability` and `body_length` [add columns](#idtrackerai-trajectories). Index the files with `--patterns 'trajectories.h5'` to take only them | `mosaic_v1` |
| `lmt_sqlite` | A [Live Mouse Tracker `.sqlite`](#live-mouse-tracker-databases): detections in pixels, heights in millimeters, rearing and look flags | `lmt_v1` |
| `synthetic` | A [synthetic track file](#synthetic-tracks) describing a 2D simulation, in pixels | `mosaic_v1` |
| `synthetic_3d` | A synthetic track file describing a 3D simulation, in meters | `mosaic_world_v1` |
| `window_mosaic_v1` | A [window file](#windows-of-another-dataset) that cuts frames out of the `mosaic_v1` tracks of another dataset | `mosaic_v1` |
| `window_trex_v2` | A window file over `trex_v2` tracks | `trex_v2` |
| `window_mosaic_cm_v1` | A window file over `mosaic_cm_v1` tracks | `mosaic_cm_v1` |
| `window_mosaic_world_v1` | A window file over `mosaic_world_v1` tracks | `mosaic_world_v1` |

[The track formats reference](../../reference/track-formats.md) lists each with its
parameters, and [the schema families](../../concepts/tracks.md#the-schema-families)
explain why the three TRex rows differ.

A package installed in the environment can add a format of its own, named with
a double underscore, such as `acme__ctrax_mat`. The command line, a queue's
workers and mosaic-api find it wherever the package is installed, and the
reference above lists the built-in formats only. A recipe that names a format
the process has not installed fails planning with a message that names it.
[Write a converter](write-a-converter.md#shipping-it) shows how a package
declares one.

## Naming a sequence from its folders

A converter names a file's sequence from its file name. When a recording's name
lives in its folders and every file has the same name, give the source a
`--sequence-path-pattern`: a regular expression searched in the file's path
below the source, with `/` separators. Its capture groups, joined by `__` in
order, name the sequence. Anchor it with `^` and `$`, because the search finds
a match anywhere in the path.

A study that stores `<N>/<batch>/day<d>/<trial>/segm/trajectories.mat` has one
file name for every recording, and a trial name alone repeats across batches
and days. Naming the sequence from the batch, the day and the trial, and the
group from the top folder, gives each recording an entry of its own:

```bash
mosaic sources add -m dataset.yaml --kind tracks --path /data/study \
    --patterns 'trajectories.mat' --src-format idtracker_matlab_mat \
    --sequence-path-pattern '^[^/]+/([^/]+)/(day[^/]+)/([^/]+)/segm/trajectories\.mat$' \
    --group-path-pattern '^([^/]+)/'
```

The file `2/batchA/day3/trial07/segm/trajectories.mat` is then the entry with
group `2` and sequence `batchA__day3__trial07`, converted to
`tracks/<variant>/2__batchA__day3__trial07.parquet`. A `--group-pattern` on the
same source searches the sequence that the path named, and
`--group-path-pattern` applies as it does without a sequence pattern. Give it
several capture groups to name the group from several folders:
`--group-path-pattern '^([^/]+)/([^/]+)/'` makes `N10/wtA/...` the group
`N10_wtA`. A group may not hold `__` or end in `_`, so a scan stops at a folder named
with one, naming the group, and indexes nothing.

- **A file the pattern misses is not indexed.** The scan reports one
  `sequence_path_pattern_missed` finding for the source, with the number of
  files missed and the first few paths. A pattern that misses every file
  indexes none and reports `sequence_path_pattern_unmatched` alone.
  `mosaic describe --raw` lists the same files. A file whose match leaves a
  capture group empty, or out of the match, is refused by the scan, and the
  report counts it as a miss.
- **The pattern is refused** when it is not a regular expression, when it has
  no capture group, beside `--multi-sequences-per-file`, where the file holds
  the sequences, and for a format that merges several files into one sequence,
  where the converter names the sequence from each file's stem.
- **Two files may not name one entry.** The scan refuses two files of a format
  that does not merge several files into one sequence when they give the same
  group and sequence, and writes nothing. A trial name alone, in the study
  above, repeats across batches and days and is refused. Take the sequence from
  more of the path. [The scan](../../dataset.md#add-sources-and-scan) lists the
  other remedies and the formats the check skips.

## SLEAP labels files

`sleap_slp` reads a SLEAP labels file (`.slp`) or package (`.pkg.slp`) of one video
and one skeleton. It needs the `sleap-io` extra
(`pip install "mosaic-behavior[sleap-io]"`), which `all` leaves out. Index the files
with `--patterns '*.slp'`, which matches a package too.

- **Packages.** A package converts as the `.slp` it packages. Its embedded frames are
  not read, and its media comes from the dataset's media sources, as for a plain
  file. `x.pkg.slp` is the entry `x`, so it lines up with the media `x.mp4` and with
  `x.slp`. A source that holds `x.slp` beside `x.pkg.slp` names `x` twice, and the scan
  refuses it before it writes the index. `--exclude-patterns '*.pkg.slp'` keeps the
  plain files.
- **One video.** A file of several videos, such as a training package or a SLEAP
  project, is refused with the name of each video. Save each video's labels to a file
  of its own.
- **Ids.** Each track of the file is one `id`, its index in the file's track list, and
  its name is written in a `track_name` column. An instance without a track refuses the
  conversion unless `untracked` is `"drop"`.
- **Instances.** Where a track has a user instance and a predicted one on a frame,
  `instances` chooses: `"user"` (the default), `"predicted"` or `"refuse"`.
- **Keypoints.** Unset, `keypoints` writes the skeleton's nodes in order. A list writes
  those names in that order, with NaN for a node the skeleton lacks, and `aliases`
  renames nodes of the file before the selection. Both are part of the variant's
  identity, and a variant records names only through `keypoints`. `X` and `Y` are the
  mean of the written keypoints.
- **Frame rate.** The rate is `fps`, else the value that the file's provenance holds
  under `rate_key`, else the entry's measured media rate, else `fallback_fps`.
- **Frames.** `frame` is the labeled frame's index, and `keep_empty_frames` works as it
  does for `sleap_analysis_h5`. The file's frame count is its highest labeled frame
  plus one.

## NWB files

`nwb_pose` and `nwb_position` read a [Neurodata Without Borders](https://www.nwb.org/)
file (`.nwb`) through `pynwb` and `ndx-pose`. They need the `nwb` extra
(`pip install "mosaic-behavior[nwb]"`), which `all` leaves out. Index the files with
`--patterns '*.nwb'`. Before `pynwb` opens a file, mosaic checks its members and
refuses an external link, a dataset stored in another file, and a link that leads
outside the file.

- **`nwb_pose`** reads the ndx-pose `PoseEstimation` containers of any processing
  module and writes pixels (`mosaic_v1`). Each container is one `id`, counted from 0 in
  the sorted order of the container paths, and its name is written in a `track_name`
  column. A file with no `PoseEstimation` is refused.
- **`nwb_position`** reads the `SpatialSeries` of the `Position` and
  `BehavioralTimeSeries` containers and writes centimeters (`mosaic_cm_v1`). A container
  that holds no `SpatialSeries` is skipped, and a file with none at all is refused.
- **Keypoints.** `nwb_pose` writes the keypoints in the order of the container's
  skeleton. A series belongs to the node whose name it carries, in any case, with a
  leading `PoseEstimationSeries` ignored, so `PoseEstimationSeriesTail_base` is the node
  `tail_base`. A series that matches no node, or two that match one, is refused. A
  container without a skeleton writes the series in sorted name order. `keypoints` and
  `aliases` select and rename as they do for
  [SLEAP labels files](#sleap-labels-files). `X` and `Y` are the mean of the written
  keypoints.
- **Time.** The file records its own time, so there is no frame rate to set. `frame`
  counts the rows of a series from 0, and `time` is the timestamp of each row as the
  file stores it, with a repeated or backward timestamp kept. Every series that is read
  must share one time axis, and a file whose series differ is refused, naming the
  containers.
- **Units.** `nwb_pose` takes a series stated in `pixels`, `pixel` or `px` and refuses
  another unit. `nwb_position` takes `meters`, `centimeters` or `millimeters` (or `m`,
  `cm`, `mm`) and refuses pixels and any other unit. `unit` (`"file"`, `"m"`, `"cm"` or
  `"mm"`, default `"file"`) replaces the stated unit of every series. Values are the
  series' stored data times its `conversion` plus its `offset`. mosaic cannot check a
  stated unit against the values: the flies of
  [DANDI dandiset 000951](https://dandiarchive.org/dandiset/000951) record `meters` for
  values in millimeters, so read as stated they are 1000 times too large, and
  `unit: "mm"` corrects them.
- **Several series in a container.** A container of one `SpatialSeries` is one
  individual, whose one keypoint is the series. A container of more than one is refused
  without `series_pattern`, because the file does not say whether they are keypoints of
  one animal or series of several. `series_pattern` is a regular expression that the
  whole series name must match, with a group named `keypoint` and, optionally, one named
  `individual`. A series the pattern does not match is refused, and so is the same
  individual in two containers.

A `keypoint` group alone makes the container one individual named for the container. The
files of [DANDI dandiset 001845](https://dandiarchive.org/dandiset/001845) hold their
positions in one `processed_position` container of six series, `nose`, `head`, `neck`,
`body`, `tail_base` and `tail_end`:

```bash
mosaic sources add -m dataset.yaml --kind tracks \
    --path /data/001845 --patterns '*.nwb' --src-format nwb_position
mosaic convert-tracks -m dataset.yaml \
    --params '{"series_pattern": "(?P<keypoint>.+)"}'
```

An `individual` group splits one container into animals. The flies of dandiset 000951
record both animals in one container, in series named `female body position`,
`female head position`, `male body position` and `male head position`:

```bash
mosaic convert-tracks -m dataset.yaml --params '{
  "series_pattern": "(?P<individual>female|male) (?P<keypoint>body|head) position",
  "unit": "mm"}'
```

That writes the female as id 0 and the male as id 1 (the individuals are numbered in
sorted name order), each with the keypoints `body` and `head`, in centimeters.

A file whose containers sit on different time axes, such as a session of dandiset 001845
recorded in two segments, is refused, and the message names the containers.

## The frame rate of an imported table

A SLEAP, DeepLabCut, Ultralytics, zebrafish 3D workflow (CSV or HDF5) or s-DANNCE file
records frame numbers and no frame rate, so mosaic times each entry (`time` is `frame`
divided by the rate) at the first of these that it has:

1. The `fps` parameter, `--params '{"fps": 25}'`.
2. The frame rate that the entry's indexed media measured.
3. The dataset's `meta.fps_default`.

An entry with none of the three fails, the run reports `partial`, and the table is
not written at a guessed rate. Scan the entry's media, set `fps_default` in the
manifest, or pass `fps`.

An idTracker `trajectories.mat` records no rate either, but the `datosegm.mat` beside
it records `framerate`, so its order is `fps`, then that `framerate`, then the media's
rate, then `fps_default`. [The idTracker section](#idtracker-trajectories) gives the
rule for a `framerate` that is not one value.

An idtracker.ai export records its rate in the `attributes.json` beside
`trajectories.csv`, or in the `frames_per_second` attribute of `trajectories.h5`, so its
order is `fps`, then that value, then the media's rate, then `fps_default`. [The idtracker.ai
section](#idtrackerai-trajectories) gives the refusals.

A table timed at the measured rate records the media it was timed against. After a
re-probe changes an entry's media, the next conversion converts that entry again, and
the features over it recompute. A table converted before mosaic recorded its media is
converted once more in the same way. On a dataset whose media root is `media`, which
holds derivatives beside the originals, no media is recorded, and a table timed at a
measured rate is served as current after a re-probe. Convert it again by hand with
`--overwrite`, and compute each feature over it again, for example with
`mosaic run --overwrite`: the features read the table as unchanged.

An earlier mosaic never read the media's rate. It timed a table at `fps`, else
`fps_default`, else 30 fps, whether or not the media was indexed. Convert again any
table that was converted without `fps` or `fps_default`.

## Keeping every frame

A SLEAP table holds a row for each track only on the frames where it was detected, so
a track's per-frame counts and presence fractions leave out the frames it was absent.
Set `keep_empty_frames` to write every track on every frame of the file, with NaN
keypoints, `X`, `Y` and scores where the track is absent, including a track that is
absent from every frame:

```bash
mosaic convert-tracks -m dataset.yaml --source-format sleap_analysis_h5 \
  --params '{"keep_empty_frames": true}'
```

Without it the table holds detections only. The option makes a variant of its own, so
both tables can sit side by side.

For the two Tracktor formats the option keeps rows, not frames. A Tracktor file misses
frame numbers and writes `NA` for a position it did not find, and those rows are
dropped. With `keep_empty_frames` each is kept from `first_frame` on, with NaN `X` and
`Y` and the `time` and `stimuli` of its frame. It adds no frame the file lacks, and the
early frames need `first_frame: 0`.

An idTracker table keeps every frame by default: each fish has a row on each frame of
`trajectories`, with the stored coordinates, NaN where idTracker lost it. Set
`keep_empty_frames` to false to drop a fish-frame where either coordinate is not finite.
An idtracker.ai table keeps every frame by default in the same way.

A zebrafish 3D workflow CSV drops a fish-frame whose keypoints are all empty. Set
`keep_empty_frames` to keep its row, with NaN keypoints, `X`, `Y` and `Z`. The HDF5
format keeps every fish on every frame by default, and `keep_empty_frames: false` drops
a fish-frame that has no value, the raw points included when `arrays` is `both`.

Either way, the tracks index records the file's frame count in its `frames_read` column.
The count is the file's, which the table's last frame understates when the final frames
hold no track. A conversion made before the count was recorded has a blank cell.
`mosaic measure-tracks --apply` fills it from the source file, and keeps a filled cell
while the file still holds that count.

## s-DANNCE keypoints

A track table names a keypoint by its index (`poseX0`, `poseX1`, and so on), and a
feature takes the names through `keypoint_names`. The converter's 23 keypoints are the
rat skeleton of the paper, in file order:

```json
{"keypoint_names": ["Snout", "EarL", "EarR", "SpineF", "SpineM", "SpineL", "TailBase",
  "ShoulderL", "ElbowL", "WristL", "HandL", "ShoulderR", "ElbowR", "WristR", "HandR",
  "HipL", "KneeL", "AnkleL", "FootL", "HipR", "KneeR", "AnkleR", "FootR"]}
```

`mosaic.core.track_library.sdannce.RAT23_KEYPOINT_NAMES` holds the same tuple. A file
whose keypoint axis is not 23 long is refused.

The recording's metadata (`ratid`, `ratgroup`, `ratdate`, `ratgen`, `issoc`, `isamph`
and the partner's id and genotype) stay in the file and do not reach the table. Write
them to a CSV with one row per sequence and import it with
`mosaic sequence-tags import`.

## 3D workflow HDF5

`zebrafish_3d_workflow_h5` reads the HDF5 file of a zebrafish 3D tracking workflow. It
holds `tracks_dim_names`, the strings `numFrames`, `numFish`, `numBodyPoints` and `XYZ`,
and the arrays `tracks_3D_smooth` and `tracks_3D_raw`, each of shape
`(numFrames, numFish, numBodyPoints, 3)` in centimeters. The table is in meters, with
`meters_per_unit` (default 0.01) and `axes` as the CSV format takes them, and a row for
each fish on each frame, sorted by `frame` and `id`. A gap is NaN as stored. No other
dataset of the file is read.

- **`id` is the fish's index in the file, counted from 0.** The CSV's `fish1` and
  `fish2` are not renumbered to match. The file does not say that an index follows one
  animal.
- **`arrays` picks what is written.** `smooth` (the default) and `raw` write that
  array's body points as keypoints `0` onward, in the file's order. `both` writes the
  smooth points first and the raw ones after them as further keypoints, and `X`, `Y`
  and `Z` stay the center of the smooth points, so a frame whose smooth points are all
  NaN has no center whatever its raw points hold. The two arrays must have one shape.
- **Every frame is kept by default.** `keep_empty_frames: false` drops a fish-frame
  with no value, raw points included under `both`.
- **The rate is `fps`, else the media's, else `fps_default`**, as for the CSV.
- **A file outside the format is refused**, with the file, the dataset and what it
  holds named: a `tracks_dim_names` that is missing or holds other names or another
  order, an array that `arrays` needs and the file lacks, an array that is not
  4-dimensional with a last axis of 3, that has no fish or no body point, or that holds
  values other than integers or floats, and a file whose arrays would load to more than
  `MOSAIC_RAW_ARRAY_LIMIT_BYTES`. A run converts the other files and lists the refused
  one among its failed entries.

```bash
mosaic convert-tracks -m dataset.yaml --source-format zebrafish_3d_workflow_h5 \
  --params '{"arrays": "both", "fps": 140}'
```

A study that names its files `<recording>_tracking_results.h5` has the sequence
`<recording>_tracking_results` by default. Take the recording's name alone from the
file name with a pattern, as [the section above](#naming-a-sequence-from-its-folders)
describes:

```bash
mosaic sources add -m dataset.yaml --kind tracks --path /data/study \
    --patterns '*_tracking_results.h5' --src-format zebrafish_3d_workflow_h5 \
    --sequence-path-pattern '([^/]+)_tracking_results\.h5$'
```

## Tracktor tables carry their own time

A Tracktor recording drops frames, so `frame` over a rate gives a wrong time, and the
two Tracktor formats take no frame rate. `time` is the file's `seconds_total`, and the
entry's media rate and `fps_default` never reach the table. Every feature that turns a
step into seconds reads `time`: `speed-angvel`, `collective-motion-metrics`,
`trajectory-smooth`, the pair and response features and `social-motion-summary` divide
by the seconds between rows, and `label-statistics` sums them over a bout. A method that
reads its rows as evenly spaced (the Savitzky-Golay features, the wavelets,
`temporal-stack` and `hidra`) measures one rate from `time` and warns that the steps
are uneven, naming the largest gap. To give those a uniform grid, run `resample-tracks`
first. It interpolates on `time`. The release numbers its frames from 1, and a table's
`frame` is the video's frame index from 0, so the table holds the release's frame
minus 1. `first_frame` counts in the release's numbering, and its default 62 makes
frame 61 the first row. Positions are pixels. For millimeters, run `scale-to-cm` with
`cm_per_pixel` set, such as `0.019` for a 30 mm arena that is 160 pixels across.

```bash
mosaic sources add -m dataset.yaml --kind tracks --path /data/tracktor \
    --patterns '*_tracked_fixed_final.tsv' --src-format tracktor_corrected_tsv
```

Each Tracktor format lists the other table of the pair as a file beside its
source, and the scan records its checksum with the source's. A changed, added
or removed sibling then marks the conversion stale, so `convert-tracks` runs it
again. The pair is `<stem>_tracked.csv` and `<stem>_tracked_fixed_final.tsv`,
and a sibling that is absent is not recorded.

## Carrying Tracktor's own columns

The corrected table records columns that `tracktor_corrected_tsv` does not write by
default. Name them in `carry` and each is written as the file records it, a value the
converter reads and computes nothing from. `carry` takes a closed list of columns:

| Column | Read from | Holds | Written as |
| --- | --- | --- | --- |
| `seconds_diff` | the corrected table | seconds | `seconds_diff` |
| `pos_x_wma`, `pos_y_wma` | the corrected table | a length in pixels | the same names |
| `travelled_dist_diff` | the corrected table | a length in pixels | `travelled_dist_diff` |
| `angle_diff_based` | the corrected table | an angle in radians | `angle_diff_based` |
| `age`, `N` | the corrected table | a label | the same names |
| `center_x`, `center_y` | the raw `*_tracked.csv` beside it | a length in pixels | `arena_center_x`, `arena_center_y` |

```bash
mosaic convert-tracks -m dataset.yaml --source-format tracktor_corrected_tsv \
  --params '{"first_frame": 0, "keep_empty_frames": true, "carry": [
    {"column": "pos_x_wma"}, {"column": "pos_y_wma"}, {"column": "center_x"},
    {"column": "center_y"}, {"column": "age"}]}'
```

- **The columns come in the order of `carry`.** A number is a float, with `NA` as NaN. A
  carried column follows the rows that `X` and `Y` keep, and a smoothed column is NaN
  before frame 62. A label must hold one value through the file.
- **A rename is `{"column": "pos_x_wma", "name": "x_smooth"}`.** A length takes a name
  that `scale-to-cm` and `scale-to-bl` scale, such as `pos_x_wma` and `arena_center_x`,
  and any other column a name they leave alone, so no length stays in pixels beside
  scaled ones. A name that is a standard column, a derived quantity such as `SPEED`, a
  column the converter writes or another entry's name is refused, and so is a column
  carried twice. So is a name that belongs to a point family, a keypoint column
  (`poseX0`, `poseP3`), a point-set column (`bbox_x`, `midline_x`) or any name with a
  `#`, because a carried column is one recorded value for the animal and a keypoint
  feature would read `poseX0` as a keypoint. The refusal comes before any file is read.
- **The center comes from the raw table.** It is written as `arena_center_x` and
  `arena_center_y`, because `egocentric-crop` writes a `center_x` of its own meaning.
  Each must be one finite value on every row of the raw table, and the same value is
  written on every row. A file whose center varies or is NaN is refused with the raw
  table's name, and so is a file with no raw table beside it. The raw table is
  `<stem>_tracked.csv` for a corrected table `<stem>_tracked_fixed_final.tsv`.
- **A column the file lacks is refused.** The entry fails and the run lists it among its
  failed entries. A file that lacks the smoothed columns still converts when `carry`
  does not ask for them.
- **`tracktor_raw_csv` refuses `carry`**, because its ids swap between animals and the
  corrected table's per-fly columns do not follow its rows.

A conversion with `carry` is a variant of its own beside the one without it.
`scale-to-cm` and `scale-to-bl` scale the carried lengths like any other length, so give
`scale-to-cm` a `cm_per_pixel` as for `X` and `Y`.

## idTracker trajectories

The `trajectories.mat` of a MATLAB idTracker run holds a `trajectories` array of
`(frames, fish, 2)` positions in pixels. `idtracker_matlab_mat` reads it into one row
per fish and frame, in pixels. `frame` is the row of the array and `id` the fish's
column, both counted from 0, so the rows run in `(frame, id)` order. idTracker's ids
follow the animals. The file must be a MATLAB v5 MAT-file, saved with `-v7`, and a
file that would load to more than `MOSAIC_RAW_ARRAY_LIMIT_BYTES` is refused, whatever
its size on disk. A v7.3 file is refused with a message that names its version, and
needs saving again in v5 format.

```bash
mosaic sources add -m dataset.yaml --kind tracks --path /data/idtracker \
    --patterns 'trajectories.mat' --src-format idtracker_matlab_mat
mosaic convert-tracks -m dataset.yaml --source-format idtracker_matlab_mat \
  --params '{"identity_probability": true, "body_length": true}'
```

Every recording of a study has the file name `trajectories.mat`, and a sequence takes
the file's stem when nothing else names it. A study with one file per folder names its
sequences [from the folders](#naming-a-sequence-from-its-folders).

- **`keep_empty_frames`** is true by default. A fish idTracker lost keeps its row, with
  the coordinates as stored (NaN). Set it to false to drop a row where either
  coordinate is not finite.
- **`identity_probability`** adds `id_prob`, the stored `probtrajectories` for each row.
  A file without that variable gets a NaN `id_prob` on every row, never ones. When the
  variable is present it must be `(frames, fish)`, like `trajectories`.
- **`body_length`** adds `tracker_body_length`, in pixels, from the `bodylength` field
  of the `datosegm.mat` beside the file: one value for every fish, or one per fish, as
  a row or column with as many elements as the file has fish. It is the same value on
  each row of a fish. Any other shape is refused, naming the shape found. A recording
  without the `datosegm.mat`, or one whose struct has no `bodylength`, is refused,
  because the table would hold a column the source does not. `scale-to-cm` and
  `scale-to-bl` scale the column.
- **The companion's struct** is the variable `datosegm`, or else a file's only struct
  variable when it is named `variable`. A file with neither, or a struct array of more
  than one element, is refused, naming what the file holds. The companion is read only
  when `fps` is unset or `body_length` is set, so with `fps` given and `body_length`
  off a damaged companion does not fail the conversion. A change to it, or adding or
  removing it, marks the conversion stale.
- **The frame rate** is `fps`, else the companion's `framerate`, else the rate that
  the entry's indexed media measured, else `meta.fps_default`. idTracker measured the
  file's rate on the video it tracked, so it ranks before the media's. A `framerate` is
  one value, or an array whose finite values are all one value. Two or more distinct
  values, or none that is finite, are refused naming the shape and the values found:
  the converter does not average. A rate that is not finite and above zero is refused.
  A struct without `framerate` leaves the rate to the media and `fps_default`.

## idtracker.ai trajectories

An idtracker.ai 5 session keeps its tracks in a `trajectories/` folder with one
folder per kind of trajectory:

- `with_gaps_csv/`,
- `without_gaps_csv/`, where the gaps are interpolated, and
- `validated_csv/`, after a manual validation.

Each holds a `trajectories.csv`, an `id_probabilities.csv`, an `attributes.json` and an
`areas.csv`. `idtrackerai_csv` reads the `trajectories.csv`, whose header is
`x1,y1,x2,y2,...,xN,yN`: the pixel position of each animal on each frame, from frame 0,
with `nan` where the animal is missing. It writes one row per animal and frame, with
`frame` the row and `id` the animal's number less one, so the rows run in `(frame, id)`
order. idtracker.ai's ids follow the animals. Version 6 begins the header, and that of
`id_probabilities.csv`, with a `seconds` column when the session recorded a frame rate.
The converter accepts it and does not read it, because the time of a row is its frame
over the rate. A header of any other layout, a `seconds` column anywhere but first
included, is refused naming the header found, and so is a file with a header and no row.

Version 6 can write the whole session as one `trajectories.h5` instead, which
`idtrackerai_h5` reads. The file holds `trajectories`, `(frames, animals, 2)` pixel
positions with NaN where an animal is missing, `id_probabilities`, `(frames, animals,
1)`, and the attributes `frames_per_second` and `body_length`. `idtrackerai_h5` has the
params of `idtrackerai_csv` and the same table, so one session read from either file
gives the same rows, except that the CSV rounds each value to three decimals. A file
without `trajectories`, or whose datasets have another shape, is refused naming what it
holds. `identity_probability` adds `id_prob` from `id_probabilities`, which is NaN on
every row when the file has none, and `body_length` adds `tracker_body_length` from the
`body_length` attribute and refuses a file without it. The rate is `fps`, else the
file's `frames_per_second`, else the media's, else `fps_default`. The layout is the
one a version 6.0.0a0 file has. A file of another layout is refused, not guessed at.

A source picks one kind by its pattern and names each sequence from its session
folder. The default patterns do not fit, because they also index `id_probabilities.csv`
and `areas.csv`, and each kind of a session would name the same entry, which the scan
refuses. Take the validated trajectories of every session below `/data/study`:

```bash
mosaic sources add -m dataset.yaml --kind tracks --path /data/study \
    --patterns 'validated_csv/trajectories.csv' --src-format idtrackerai_csv \
    --sequence-path-pattern '^session_([^/]+)/trajectories/validated_csv/trajectories\.csv$'
mosaic convert-tracks -m dataset.yaml --source-format idtrackerai_csv \
  --params '{"identity_probability": true, "body_length": true}'
```

The folder `session_a` is then the sequence `a`. [Naming a sequence from its
folders](#naming-a-sequence-from-its-folders) gives the pattern's rules.

- **`keep_empty_frames`** is true by default. An animal that is missing keeps its row,
  with NaN coordinates. Set it to false to drop a row where either coordinate is not
  finite.
- **`identity_probability`** adds `id_prob`, the value of `id_probabilities.csv` for
  each row. It is NaN where idtracker.ai made no identification, and that includes the
  frames whose position it interpolated or you validated, so a position can carry no
  probability. A recording without `id_probabilities.csv` gets a NaN `id_prob` on every
  row, never ones. The header must be `id_probabilities1,...,id_probabilitiesN` for the
  `N` animals of `trajectories.csv`, and the file must have as many rows, or it is
  refused naming the counts or the header.
- **`body_length`** adds `tracker_body_length`, in pixels: the `body_length` of the
  `attributes.json`, the same value on every row. A recording without that file, or
  whose file has no `body_length` or holds anything but a finite number (`NaN` and
  `Infinity` are not numbers), is refused, because the table would hold a column the
  source does not. `scale-to-cm` and `scale-to-bl` scale the column.
- **The companions** are read only when the conversion needs them. `attributes.json` is
  read when `fps` is unset or `body_length` is set, and `id_probabilities.csv` when
  `identity_probability` is set. A change to either, or adding or removing one, marks
  the conversion stale, whatever the params.
- **The frame rate** is `fps`, else the `frames_per_second` of `attributes.json`, else
  the rate that the entry's indexed media measured, else `meta.fps_default`.
  idtracker.ai recorded the rate of the video it tracked, so it ranks before the
  media's. A file that is not valid JSON or not an object is refused, and so is a
  `frames_per_second` that is not a number above zero. A file without the key leaves
  the rate to the media and `fps_default`. With `fps` given and `body_length` off the
  file is not read, so a damaged one does not fail the conversion.

## Live Mouse Tracker databases

`lmt_sqlite` reads the `.sqlite` that Live Mouse Tracker writes for a recording. One
database is one entry, and it holds the tracks, the animals and the events, so the
same files are declared as a tracks source and as a labels source:

```bash
mosaic sources add -m dataset.yaml --kind tracks \
    --path /data/lmt --patterns '*.sqlite' --src-format lmt_sqlite
mosaic sources add -m dataset.yaml --kind labels \
    --path /data/lmt --patterns '*.sqlite' --src-format lmt_sqlite
mosaic scan -m dataset.yaml --kind tracks
mosaic scan -m dataset.yaml --kind labels
mosaic convert-tracks -m dataset.yaml --source-format lmt_sqlite
mosaic convert-labels -m dataset.yaml --source-format lmt_sqlite --kind lmt_events
mosaic convert-labels -m dataset.yaml --source-format lmt_sqlite --kind id_tags
```

`convert-labels` finds no Live Mouse Tracker converter without `--source-format`. The
event vocabulary, the placement of events on frames and the reader are in [Import
behavior annotations](../analysis/import-labels.md#the-formats-mosaic-reads).

**Frames and time.** The origin is the smallest `FRAMENUMBER` of the file, so a row's
`frame` is its `FRAMENUMBER` less that one. A number the file lacks is a gap and leaves
no row. `time` is the `TIMESTAMP` less the origin's, in seconds, so the table needs no
frame rate and takes none from the media or the manifest. A file whose `FRAME` table is
empty, or whose timestamps are missing or do not increase, fails its entry, and the
message names the file.

**Dropped detections.** A detection of no identified animal and a detection on a
paused frame are dropped, and the converter prints their counts to standard error.
`keep_unidentified` keeps the first kind under ids `-2`, `-3` and so on within a frame.
The table then records that ids do not follow animals.

**Units.** `X` and `Y` are pixels. The `Z#` columns are heights in millimeters, and
`scale-to-cm` does not scale them. For mice run `scale-to-cm` with `cm_per_pixel` set to
10/57, about 0.1754.

**Animals and recordings.** `--kind id_tags` writes each animal's RFID, name, genotype,
age, sex, strain, setup, treatment and `ind`, whichever the file has, and
`id-tag-columns` attaches them to a run. For tags of a whole recording,
`write_lmt_sequence_tags` writes a CSV with each recording's start (UTC), genotypes and
animal count, and `mosaic sequence-tags import` stores it:

```python
from pathlib import Path

from mosaic.core.dataset import open_dataset
from mosaic.core.track_library.lmt import write_lmt_sequence_tags

write_lmt_sequence_tags(open_dataset("dataset.yaml"), Path("lmt_tags.csv"))
```

```bash
mosaic sequence-tags import lmt_tags.csv -m dataset.yaml
```

**The files are only read.** mosaic opens a database read-only, takes no lock and
writes nothing beside it. A database with a `-journal` or `-wal` file beside it is
refused, and the message names the file, because a read-only open would ignore the
changes that file holds.

**Memory.** The track converter's peak memory grows with the number of detections, to
about three times the table it writes. A database of 71 hours of four mice at 30 fps,
30 million detections, grew peak memory by 10.4 GiB.

### Rebuild the events with lmt-analysis

The events in a database are the ones lmt-analysis detected when the recording was
processed, and `lmt_events` reads them as stored. A database that lmt-analysis processed
before it gained its Flickering builder holds no `Flickering` events, and a rebuild adds
them. The rebuild writes into the database it reads, so the `rebuild-lmt-events` op runs
it on a copy inside the dataset, in an environment you build once
([lmt-analysis](../../installation.md#lmt-analysis)). mosaic verified lmt-analysis at
the commit in this command, and the op refuses a checkout at another commit.

```bash
mosaic run -m dataset.yaml --kind rebuild-lmt-events \
    --params '{"lmt_analysis_commit": "3ac90ec842b38e945a5d226dd2486880afbd766d"}'
```

The run prints its id. Pass it as `rebuild_run_id` to both conversions, which then read
the copies instead of the raw files and name the rebuild in their variants. The tracks
now exist in two variants, so the labels name the one to place events on, which
`variants` of the `--json` report gives:

```bash
mosaic convert-tracks -m dataset.yaml --source-format lmt_sqlite --json \
    --params '{"rebuild_run_id": "<run_id>"}'
mosaic convert-labels -m dataset.yaml --source-format lmt_sqlite --kind lmt_events \
    --params '{"rebuild_run_id": "<run_id>"}' --tracks-run-id <variant>
```

A feature that reads these tracks needs the same variant: see [Several recipes over one
dataset](#several-recipes-over-one-dataset).

The raw files are not written. Each copy is made under `_tracking/rebuild-lmt-events/`,
and the op needs twice the file's size free on the dataset's disk. A second run is a
cache hit. `mosaic sweep-tracking --apply` reclaims copies after `--rebuild-days`,
14 by default, and running the op again makes them again.

On a 13 minute recording of four mice (141 MB) the copy grew by 1.7% and the
rebuild took 2 min 18 s with a peak of 448 MiB of memory. The rebuild added `Flickering`
and `Move high speed`, removed `FollowZone Isolated`, recounted some events such as
`Approach rear` and `Social approach`, and left `Oral-oral Contact` as it was.

### Rebuild by hand

Without the op, run lmt-analysis yourself and give mosaic the rebuilt files as inputs:

1. Copy the databases to a directory outside the dataset, keeping each file's stem so
   that the entries keep their names.
2. Rebuild the copies at the commit above with lmt-analysis's own `Rebuild_All_Events`
   script, from your own environment.
3. Declare both sources over the copies instead of the originals, scan them again, and
   convert without `rebuild_run_id`. If the dataset already holds tables converted from
   the originals, convert the tracks with `--json` and pass the variant it reports to
   `convert-labels` as `--tracks-run-id`, as above.

A rebuild can rewrite detections, so the tracks and the events of an entry must come
from the same copy, which is why both sources move. The script's `maxT` is 7,776,000
frames, three days at 30 fps, and it leaves out every later frame without an error. For
a longer recording, use the op, which covers them.

### Without lmt-analysis

`trajectory-smooth` with `speed_threshold` set flags jumps and jitter in `bad_frame`.
`interpolate_centroid=False` leaves the positions as they are when only the mask is
wanted:

```bash
mosaic run -m dataset.yaml --feature trajectory-smooth \
    --params '{"speed_threshold": 2565, "interpolate_centroid": false}'
```

`2565` pixels per second is a starting point: the per-frame jump of 85.5 pixels in
LMT-MCP's instructions, at 30 fps. The flags are not Live Mouse Tracker's `Flickering`
events, which differ in three ways:

- `bad_frame` judges one step against a speed. LMT's rule looks at a window of steps and
  flags only where the largest step is large and the steps' velocity varies, so a fast
  straight run passes it and can fail `bad_frame`.
- The threshold is in pixels per second, and a step across a gap is allowed the gap's
  seconds. LMT's thresholds are pixels per frame over consecutive frames.
- A flag is extended by `expand_frames` rows, not by a centered window of frames.

## Synthetic tracks

A synthetic track file describes a simulated world, one file per sequence, and
mosaic converts it into a tracks table. Use it to try a feature or a pipeline on data
whose truth you know, or to size a job before the real tracks exist. The same file and
parameters give the same table.

```toml
format = "mosaic-synthetic/1"
seed = 7
dimensions = 2          # 2 for synthetic, 3 for synthetic_3d
frames = 300000
fps = 30.0
individuals = 30        # 1 to 300
burn_in_frames = 0      # simulated and not written

[arena]
shape = "box"           # "box" or "disk"
width = 1000.0          # box: x spans [0, width]
height = 1000.0         # box: y spans [0, height]
# radius = 500.0        # disk: centered at (radius, radius)
# depth = 0.5           # 3D only: z spans [0, depth]
# start_radius = 100.0  # start within this distance of the center. Default: anywhere

[motion]
mean_speed = 100.0      # per second
speed_sd = 30.0         # default 0
speed_tau_s = 1.0       # speed autocorrelation time in seconds, default 1
turning_sd = 0.5        # heading noise in radians per sqrt(second), default 0.5

[zones]                 # optional
repulsion = 10.0
orientation = 60.0
attraction = 150.0
field_of_view_deg = 270.0   # default 270
max_turn_rate = 6.0         # radians per second, default 6

[body]                  # optional: without it the table has the center alone
keypoints = 5           # 0 to 32, default 0
length = 30.0           # required when keypoints is above 0
keypoint_sd = 1.0       # position noise per keypoint, default 0
confidence_sd = 0.05    # default 0.05

[dropouts]              # optional: without it every row is written
id_rate = 0.001         # per-frame chance that a present id goes missing
id_mean_frames = 10.0   # mean length of a missing run, default 10
gap_rate = 0.0005       # per-frame chance that a frame gap starts
gap_mean_frames = 5.0   # mean length of a frame gap, default 5
```

`format`, `seed`, `dimensions`, `frames`, `fps` and `individuals` are required, with an
`[arena]` sized for its shape and a `[motion]` that gives `mean_speed`. The other keys
take the defaults in the comments. Without `[zones]` the individuals walk independently.
With it they follow the repulsion, orientation and attraction zones of Couzin, Krause,
James, Ruxton and Franks (2002). A key mosaic does not know is refused, and the error
names the file and the key.

```bash
mosaic sources add -m dataset.yaml --kind tracks \
    --path /data/synthetic --patterns '*.toml' --src-format synthetic
mosaic scan -m dataset.yaml --kind tracks
mosaic convert-tracks -m dataset.yaml
```

The file name without `.toml` is the sequence. Every length in the file is in the unit
of the table it produces, and speeds are per second:

- `synthetic` reads `dimensions = 2` and writes `mosaic_v1`, in pixels.
- `synthetic_3d` reads `dimensions = 3` and writes `mosaic_world_v1`, in meters with
  `Z` up. The arena needs a `depth`.

A file of the other dimension is refused, and the message names the format that reads
it. `time` is `frame` divided by `fps`, and the table writes `poseX{k}`, `poseY{k}` and
a confidence `poseP{k}` for each keypoint. A file is refused when its table would contain
more than 600 million values (lower `frames`, `individuals` or `keypoints`) or when a
step at `mean_speed` plus four `speed_sd` is longer than the arena (lower `mean_speed`
or raise `fps`).

### Ids after a gap

By default an individual keeps one id, and the table records that ids follow animals.
With `relabel_after_gap` on a file with `[dropouts]`, an individual missing in the
previous frame, from a dropout or a frame gap, takes the next unused id when it returns,
as a tracker that loses and re-finds an animal does. The table then records ids as not
following animals, and a step that needs ids following an animal refuses it.

```bash
mosaic convert-tracks -m dataset.yaml --params '{"relabel_after_gap": true}'
```

## Windows of another dataset

A window file cuts spans of frames out of the tracks of another dataset and writes each
as an entry of the dataset you convert into. Use it to test on a stretch of a long
recording, or to make a smaller dataset from a large one. The source dataset is read and
not written.

```toml
format = "mosaic-window/1"
source = "../guppies/dataset.yaml"   # a manifest or its directory, from this file
tracks_run_id = "convert-trex_npz.0.3-6bb5efbf05"   # the source's tracks variant

[[windows]]
group = ""                # the source entry
sequence = "trial_01"
start = 0                 # first frame, inclusive. Default: the entry's first
stop = 200000             # last frame, exclusive. Default: past the entry's last
as_group = ""             # the written entry's group. Default: the source group
as_sequence = "trial_01_first_part"
# Default: the source sequence for a window without bounds, else
# "<sequence>_f<start>-<stop>", with "first" or "end" for a bound left out.
```

A leading `~` of `source` expands to your home directory. `format`, `source`,
`tracks_run_id` and at least one window are required, and a window needs its
`sequence`. Two windows that write the same entry are refused, as is a window with
`start` at or above `stop`.

```bash
mosaic sources add -m analysis/dataset.yaml --kind tracks \
    --path /data/windows --patterns '*.toml' \
    --src-format window_trex_v2 --multi-sequences-per-file
mosaic scan -m analysis/dataset.yaml --kind tracks
mosaic convert-tracks -m analysis/dataset.yaml --params '{"carries_tracklets": true}'
```

`--multi-sequences-per-file` is required, because one window file writes several
entries. A window that cannot be cut, such as one with no rows in its frames, fails as a
separate entry and the others are written.

### Choosing the source variant and format

`tracks_run_id` names the source's tracks variant, the directory under its `tracks/`.
List the variants of the source without changing it, and read each `run_id`:

```bash
mosaic inventory -m /data/guppies/dataset.yaml --kind tracks-variant --json
```

To see the schema and tracklets answer of each entry as well, read the tracks index.
Pass `ensure_roots=False` so that opening the source creates nothing in it:

```python
from mosaic.core.dataset import open_dataset
from mosaic.core.pipeline.tracks_index import read_tracks_index

source = open_dataset("/data/guppies/dataset.yaml", ensure_roots=False)
tracks = read_tracks_index(source)
tracks[["group", "sequence", "run_id", "std_format", "carries_tracklets"]]
```

The format follows the source's schema, `std_format`: `window_mosaic_v1` for
`mosaic_v1`, `window_trex_v2` for `trex_v2`, `window_mosaic_cm_v1` for `mosaic_cm_v1`
and `window_mosaic_world_v1` for `mosaic_world_v1`. A window of another schema is
refused, and the message names the right format. A source whose tables record a blank
schema or `trex_v1` is refused as well. Run `mosaic upgrade-tracks --apply` on the
source dataset first, then name the variant it writes.

### What a window keeps

A window keeps the source's frame numbers and times. A window of frames 1000 to 2000
starts at frame 1000 and keeps the source's `time`. The rows are the source's, in
their stored order, with every column it has.

The window also records whether ids follow animals, and it must record what the source
does. A `synthetic` source converted without `relabel_after_gap`, or a TRex source,
records `true`, and the command above passes it. A conversion with another answer is
refused, and the message names the answer to pass. Leave `carries_tracklets` unset for a
source that records none.

A window is not rewritten when its source is converted again under the same variant. Run
`mosaic convert-tracks -m analysis/dataset.yaml --overwrite` to rewrite the windows.
A source converted into another variant needs that variant's `tracks_run_id` in the file.

## Files mosaic will not unpickle

A raw file can come from someone else, or arrive in an upload. mosaic reads TRex `.npz`,
SLEAP `.h5`, DeepLabCut `.h5` and MATLAB `.mat` files without running anything stored
in them, and refuses a file that is malformed or declares more array data than the
limit allows. A refused file fails its own entry, and the message names the file and the
reason. `mosaic convert-tracks` warns, converts the rest and reports `partial`. As a
recipe step, `convert-tracks` records an entry error for each refused file, writes the
rest, and fails the step; rerun it once the file is fixed or removed. A refused file
that contains several sequences, such as a CalMS21 file, fails as one file. A sequence
of a readable file that fails to convert is a failed entry named by its group and
sequence, and the file's other sequences are written.

Two formats can refuse a file you expected to load:

- **CalMS21 `.npy`** stores a pickled dict, which can run code when it loads. mosaic
  loads it only with `MOSAIC_TRUST_PICKLED_FILES=1`. The original CalMS21 `.json` loads
  without the flag, so use `calms21_json` where you have it.
- **DeepLabCut `.h5`** from DeepLabCut or Lightning Pose loads without the flag. A file
  in a layout mosaic does not recognize is refused. Export it as DeepLabCut CSV, which
  always loads, or set the flag to read the file with pandas.

```bash
export MOSAIC_TRUST_PICKLED_FILES=1
mosaic convert-tracks -m dataset.yaml
```

Set the flag only for files you made or got from a source you trust. Exactly `1` turns
it on. A deployment that accepts uploads must never set it. The BORIS pickle label
converter reads the same flag.

`MOSAIC_RAW_ARRAY_LIMIT_BYTES` sets the most array data one raw file may declare, 2 GiB
(`2147483648`) by default. Raise it for a larger export. A value that is not an integer
raises an error naming the variable. A MATLAB `.mat` file is held to the limit by what
it loads to, which counts what a compressed file inflates to.

## Several recipes over one dataset

A dataset can hold more than one tracks variant: the same entries converted by
different recipes, each in its own `tracks/<variant>/` directory. Different entries
carrying different variants enables comparison of tracking results.

A variant is named `<kind>.<version>-<digest>`, such as
`convert-trex_npz.0.3-6bb5efbf05`, and that name is its directory under `tracks/`.
When an entry carries exactly one variant, features resolve it automatically. When it
carries more than one recipe, mosaic raises an error naming them, and you name the one
to read. Rows converted before mosaic recorded variants do not count, because a named
variant supersedes them.

```python
from mosaic.behavior.feature_library import SpeedAngvel

ds.run_feature(SpeedAngvel(), tracks_run_id="convert-trex_npz.0.3-6bb5efbf05")
ds.load_tracks("day1", "trial01", run_id="convert-trex_npz.0.3-6bb5efbf05")
```

```bash
mosaic run -m dataset.yaml --feature speed-angvel \
    --tracks-run-id convert-trex_npz.0.3-6bb5efbf05
```

`build_manifest` and `load_values` in `mosaic.core.pipeline` take `tracks_run_id=`
too. `load_tracks` and `drop_entries` take the same value as `run_id=`. An empty
string, `""`, names the tables converted before mosaic recorded variants, whose index
rows have no `run_id`. `load_tracks` converts the raw file of an entry without tracks
only when you name no variant. For a variant that the entry lacks it raises an error
that lists the ones it has.

To stop an entry resolving to a variant, drop that variant's index rows. The parquet
stays on disk unless you also pass `delete_files=True`:

```python
from mosaic.core.scope import Scope

ds.drop_entries(
    scope=Scope(entries=[("day1", "trial01")]),
    run_id="convert-trex_npz.0.3-6bb5efbf05",
)
```

## A corrected track set

A track set you corrected by hand, such as TRex output with its identity swaps fixed,
cannot be recomputed. It becomes source data. `promote_correction` copies it into
`tracks_raw/` as the entry's next revision, `corrected.rev1`, `corrected.rev2`, and
indexes it:

```python
from mosaic.core.pipeline.promotion import promote_correction

report = promote_correction(
    ds, "day1", "trial01", "/data/fixed/trial01_fish0.npz",
    src_format="trex_npz", derived_from="trex.0.2-abc123def0",
)
report.blocked        # what the promotion would make stale
```

That call only reports. Pass `apply=True` to copy and index the file, then run
`ds.convert_all_tracks()`. A promotion is blocked while anything built from the entry's
raw tracks exists, its converted table included. `force=True` proceeds and deletes
nothing, leaving those results stale until you re-run them. Pass a list of paths for a
correction spread over several files when the format merges several files per sequence,
such as `trex_npz`. Any other format takes one file, CalMS21 and the window formats
included, and several raise `ValueError`, in a dry run too. `derived_from` names the
tracker run you corrected, which lets `mosaic sweep-tracking` reclaim that run's working
directory without waiting out its retention window. `promote_correction` raises
`ValueError` when `derived_from` names a run that tracked a
[media variant](../media/preprocess.md), whatever `force` says, because that run's
output is in the variant's pixels and frames.

A Tracktor correction is promoted as `tracktor_corrected_tsv`. `tracktor_raw_csv` needs
the corrected table beside its file to time the rows, and a promoted file lands alone,
so `promote_correction` refuses the raw table with a `ValueError` that names
`tracktor_corrected_tsv`. A promoted corrected table is named `corrected.rev<N>.tsv`,
which does not end in `_tracked_fixed_final.tsv`, so no raw table sits beside it and its
conversion cannot carry the arena center.

A corrected idTracker file is promoted as `idtracker_matlab_mat`. A promoted file is
named `corrected.rev<N>.mat` and lands alone, with no `datosegm.mat` beside it, so its
conversion is timed by `fps`, else the media's rate, else `fps_default`, and
`body_length` refuses it.

A corrected idtracker.ai file is promoted as `idtrackerai_csv`. A promoted file is named
`corrected.rev<N>.csv` and lands alone, with no `attributes.json` or
`id_probabilities.csv` beside it, so its `id_prob` is NaN, its conversion is timed by
`fps`, else the media's rate, else `fps_default`, and `body_length` refuses it.

Only the newest revision converts, and it converts into a variant of its own beside
the uncorrected one. Name it as above, or drop the uncorrected variant's rows. In the
tracks index, which `read_tracks_index(ds)` from `mosaic.core.pipeline.tracks_index`
returns, the correction's row has a `source_abs_path` whose file name begins
`corrected.rev<N>`, such as `corrected.rev1.npz`.

## If your format is not on the list

Write a converter — it is one class and one method. See [Write a
converter](write-a-converter.md).
