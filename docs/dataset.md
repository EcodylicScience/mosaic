# The mosaic dataset

A mosaic dataset is a directory holding a `dataset.yaml` manifest, and a fixed set of
named folders declared in it. This enables **consistent naming** for the built-in
caching and run organization, along with **portability** if you want to move the
dataset or analyze certain results separately.

## How a dataset is organized

**Named folders.** The manifest declares one folder per kind of content — media,
tracks, labels, features, models. Everything inside mosaic refers to a location by
root name rather than by path, so nothing depends on where the dataset sits.

**One index row per raw file.** Your recordings may live outside the dataset, on a NAS
or an external volume. Rather than move or copy them, a scan records each one as a row
in an `index.csv` that lives inside the dataset: where the file is, and what was
measured from it. That row is what mosaic references afterwards.

**One folder per result, named by what produced it.** Every derived output lands in a
directory whose name is a hash of the parameters and inputs behind it, with those
parameters written beside it:

```
tracks/
├── convert-trex_npz.0.2-6bb5efbf05/     hash of the conversion recipe
│   ├── day1__trial01.parquet
│   └── day1__trial07.parquet
├── sleap.1.7-d490e1bd63/                a tracker run with an embedding model
│   ├── day1__trial01.parquet
│   ├── day1__trial07.parquet
│   └── appearance/                      one vector per tracked detection
│       ├── day1__trial01.parquet
│       └── day1__trial07.parquet
└── index.csv

features/
└── speed-angvel__from__tracks/          what the feature read
    ├── 0.1-a3f2b1c8e9/                  hash of parameters, inputs, frame range
    │   ├── day1__trial01.parquet
    │   ├── day1__trial07.parquet
    │   └── params.json                  the settings in full
    └── index.csv
```

Each `index.csv` carries one row per computed entry — `run_id`, `group`, `sequence`,
`abs_path`, `n_rows` and what the run consumed — so what exists can be read without
opening a parquet. `params.json` means a directory name you cannot decode by eye is
still explainable from its contents. A lineage too long for a directory name is
abbreviated to its start and a `~` digest, and `_inputs` in `params.json` lists the
full one.

The structure enables efficient organization and running:

- **Automatic caching.** Every artifact has one address, derived the same way every
  time, so identical parameters and inputs produce a directory name that already
  exists and the work is skipped.
- **A parameter sweep organizes itself**, and a stale result cannot be mistaken for a
  current one: change something upstream and everything downstream of it is named
  differently.
- **The dataset is portable.** The indexes addressing its contents live inside it, so
  copying the directory to another machine, a cluster volume or an archive carries the
  organization along with the data. A conversion can [leave the tracks tables
  unstored](guides/tracking/import.md#convert-without-storing-the-tables). Such a
  dataset computes again only while its raw files are reachable. Copy them with it.

## Create a dataset

```python
from mosaic.core.dataset import new_dataset_manifest, open_dataset

manifest = new_dataset_manifest("Experiment 1", "~/dataset")
ds = open_dataset(manifest)
```

```bash
mosaic init ~/dataset --name "Experiment 1"
```

Both write `~/dataset/dataset.yaml` and create every folder it declares.

`open_dataset` is also how you reopen an existing one — it is
`Dataset(path).load()` as a single call. Reach for it rather than the
constructor. `Dataset(path)` **reads nothing**: it takes a manifest *path*, so a
caller can point at a dataset that does not exist yet and create it. That makes
the bare constructor a working expression whose roots are all empty, and every
accessor on it then fails against a manifest file that is perfectly correct.

### Manifest versions

`dataset.yaml` records the format it was written in as `manifest_version`. A manifest
in an older format opens in a newer mosaic. It is migrated in memory, and the file on
disk changes only when something saves the dataset. A dataset on a read-only mount
therefore opens too. A manifest in a newer format than your mosaic understands raises
`ManifestVersionError` rather than being read under the wrong rules. Upgrade mosaic
instead of editing the version.

After an upgrade, reconcile a dataset with several cameras before you run a feature. A
feature that names no tracks variant leaves out the tracks that name no camera on
entries of several. `mosaic reconcile --apply` moves the tracks whose camera is certain
and lists those to track again. See [tracks of several cameras that name
none](guides/pipelines/keep-organized.md#tracks-of-several-cameras-that-name-none).

A top-level key that mosaic does not use survives a load and a save. A key you add to
`dataset.yaml` by hand is kept.

A dataset is saved at version 3, and at version 4 once it divides an imgstore into
sequences ([Divide a recording](#divide-a-recording)): a media source declares a
`division`, or its media index contains division rows. A mosaic older than version 4
refuses to open such a dataset, because it would read each division row as the whole
store. A [link](#link-a-dataset) and the path patterns of a source raise the version
too. A dataset that uses none of these stays at version 3 and opens in an older mosaic.

A dataset is saved at version 9 once a conversion [leaves a tracks table
unstored](guides/tracking/import.md#convert-without-storing-the-tables). The version is
raised before the first such entry is converted, and it is not lowered again. A mosaic
up to and including 0.33.0 refuses to open the dataset, because it would take those
entries for missing tables.

A dataset is saved at version 10 once a media source declares an `entry_pattern` or
`camera_sets` ([Several cameras](#several-cameras)). An older mosaic refuses to open it.
The version is not lowered once no source declares either.

A dataset is saved at version 11 once a media source declares a `clock` ([Camera
clocks](#camera-clocks)). An older mosaic refuses to open it. The version stays after the
last `clock` is removed. A dataset in which no source declared a `clock` yet keeps the
version that the rules above give it.

## Dataset folder layout

```
~/dataset/
├── dataset.yaml
├── media_raw/
├── tracks_raw/
├── labels_raw/
│   ├── keypoints/          saved revisions of annotation sets
│   └── tags/               saved revisions of the sequence tags
├── media/
│   ├── frames/
│   └── preprocess/         media variants, one directory per variant
├── labels/
├── tracks/
├── frame_predictions/
│   ├── predict-frames/     model predictions on extracted frames
│   └── score-predictions/  those predictions scored against annotations
├── selections/
│   └── select-frames/      frame lists chosen from tracks
├── clocks/                 the session time of each camera's frames
├── cameras/                the camera calibration of each recording and camera
├── arenas/                 the arena layout of each recording and camera
├── feature_definitions/    features stored as source, one folder per name
├── _tracking/
│   ├── trex/  trex-convert/  sleap/  litpose/  ultralytics/
│   ├── infer-pose/  infer-points/  infer-localizer/
│   └── rebuild-lmt-events/
├── features/
├── models/
└── .mosaic/
    ├── runs/               one log per attempt
    ├── pipelines/          recipes applied here, and requests/ for each submission
    ├── claims/             failures counted per entry, across resubmissions
    ├── rows/               index rows of jobs in attempt mode, until committed, and each batch's expected entries
    ├── index-generations/  the record of each commit to an index
    ├── reconcile/          renamed ids (renames.json), and moves not yet finished
    └── selections/         saved entry sets that do not grow, one file each
```

Directory assignments:

- **Raw files**, what you supplied — `media_raw/` recordings index, `tracks_raw/` raw
  tracks, `labels_raw/` raw annotations.
- **Declarations**, what you stated about the recordings — `cameras/` the
  [camera calibrations](#camera-calibrations), `arenas/` the [arena layouts](#arenas).
  `feature_definitions/` contains the
  [features you defined](guides/analysis/write-your-own-feature.md#define-a-feature-in-a-dataset).
- **Derived files**, computed by mosaic and recomputable — `media/` transcode
  derivatives, `media/frames/` extracted PNGs for annotation, `media/preprocess/`
  media variants, `tracks/` standardized parquet (with `tracks/<variant>/appearance/`,
  the vectors of a run that embeds detections), `labels/` converted labels,
  `clocks/` the [session times](#camera-clocks) of the cameras' frames,
  `frame_predictions/` model predictions on extracted frames and their scores,
  `selections/` frame lists chosen from tracks, `features/`, `models/`.
- **Temporary files** — `_tracking/` raw tracker output before conversion, reclaimed
  by `mosaic sweep-tracking` once a run is finished. The rebuilt copies of Live Mouse
  Tracker databases in `_tracking/rebuild-lmt-events/` are reclaimed after
  `--rebuild-days` (14 by default), and running the op again makes them again.
- **Run records**, in `.mosaic/`: what was attempted and submitted here, as
  [Run work and see what ran](guides/pipelines/run-and-see-what-ran.md#where-what-ran-is-recorded)
  describes.
- **Saved selections**, in `.mosaic/selections/`: one `<name>.json` for each entry set
  you [saved](#save-a-selection). They are your record of which entries an analysis
  used, so keep them with the dataset. They are not the root `selections/`, which holds
  frame lists chosen from tracks.

`feature_definitions/` is the manifest root `feature_definitions`. The first open that
is not read-only creates it, and a scan of a source declared at the dataset root skips
it. A definition is a folder `<name>/` of versions: `<date>_<sha256>.py` is a version's
source, `<date>_<sha256>.json` the record of its checks, and the `current` file names
the version that `def:<name>` means. A version stored with
[helper files](guides/analysis/write-your-own-feature.md#share-code-between-definitions)
also has a folder `<date>_<sha256>/` that holds its copy of each as `<helper>.py`.
`mosaic features define` writes all of them. Do not edit them by hand. Keep the folder:
a run of a version that you removed cannot be resolved by `mosaic reconcile`.

The `<sha256>` in a version's names is its digest. Without helpers it is the SHA-256 of
the source. With helpers it covers the source, and the name and contents of every
helper, so `sha256sum` of the `.py` does not give it. The `.json` records the SHA-256 of
each helper file.

Opening, listing and planning a dataset you received runs none of its definitions.
Before running or verifying a recipe that names one, read `<name>/<date>_<sha256>.py`
and every file in `<name>/<date>_<sha256>/`.

Deleting a derived or temporary folder costs time, never data. Keep `.mosaic/claims/`.
It counts how often each entry has failed in a pipeline, across resubmissions, and
nothing else records that. Deleting it makes entries known to fail look new, and they
are retried. Keep `.mosaic/rows/` and `.mosaic/index-generations/` too, as
[writers on several machines](#writers-on-several-machines) explains. Keep
`.mosaic/reconcile/` as well: it holds the [ids that reconcile renamed](#renamed-ids) and
the moves that it has not finished.
[Failed entries](concepts/pipelines.md#failed-entries-waiting-and-quarantined) covers
how to retry one entry instead.

### Renamed ids

`mosaic reconcile --apply` gives a stored run a new id when mosaic computes another id
from unchanged inputs. It adds each rename to `.mosaic/reconcile/renames.json` once the
run's folder and index rows have moved:

```json
{
  "format": 1,
  "renames": [
    {
      "kind": "features",
      "storage": "speed-angvel__from__tracks",
      "old_run_id": "0.5-b0267fec27",
      "new_run_id": "0.5-f51f1a204f",
      "renamed_at": "2026-12-29T13:05:11.120000+00:00",
      "mosaic_version": "0.35.0"
    }
  ]
}
```

| Field                      | Meaning                                                      |
| -------------------------- | ------------------------------------------------------------ |
| `format`                   | The format of the file, an integer. This is format 1         |
| `kind`                     | `features`, `tracks` or `labels`                             |
| `storage`                  | The feature storage name, the label kind, or `""` for tracks |
| `old_run_id`, `new_run_id` | The id before and after the rename                           |
| `renamed_at`               | When the entry was added, UTC, ISO 8601                      |
| `mosaic_version`           | The mosaic version that made it                              |

Entries are in the order the renames were added, and the file only grows. A rename can be
listed twice when a pass was cut off, which changes no answer. A newer field needs no new
`format`: readers ignore a field that they do not know, and a write keeps it. A change
that an older reader would misread raises `format`. A higher `format`, or a file that
cannot be read, makes `mosaic reconcile --apply` refuse before it changes anything, and a
dry run lists the problem. A file that stops reading after that is listed in `errors`, and
the pass goes on without looking up the inputs that moved in an earlier one. A pass that
renames nothing does not create the file.

The history starts with the first apply of a release that writes it. A rename made
before that, or by an older release, is not in it. Each dataset records its own renames,
so those of a [linked dataset](#link-a-dataset) are in that dataset. To get the present
id of one that you stored, see
[after an upgrade that moves an identifier](guides/pipelines/keep-organized.md#after-an-upgrade-that-moves-an-identifier).
Keep the file with the dataset and do not edit it: nothing else records which new id a run
took.

Each file mosaic writes under a lock keeps a zero-byte `<name>.lock` beside it:
`index.csv.lock`, which also guards the `params.json` of a run or a variant that the
index names, and `dataset.yaml.lock`. They are not data, and mosaic never removes them.
Leave them in place. Deleting one while a process writes the index lets two writers
erase each other's rows. A script that lists a dataset folder should expect them and
skip them. Code that runs in a process that also writes through mosaic, such as a
notebook, should not open one: closing any handle on a lock file drops that process's
lock. The dataset's own lock, `.mosaic/dataset.lock` and the records beside it, is the
same.

**`labels_raw/keypoints/`, `labels_raw/tags/` and `labels_raw/behavior/` are versioned,
and the rest of `labels_raw/` is not.** An uploaded label file is the current truth
about its sequence: change it, and whatever was computed from it is stale. A keypoint
annotation set is saved whenever a training run or an export needs a fixed copy of it,
so each changed save becomes a new folder, `<set>/rev1`, `<set>/rev2`, and nothing is
ever rewritten. Each folder holds the set's full saved state, `annotations.mosaic.json`,
and a COCO Keypoints export of it, `annotations.coco.json`, for other tools. A trained
model names the revision it read, which is how it stays tied to exactly those
annotations. Treat a revision folder as read-only: one that was edited afterwards is
refused. `labels_raw/behavior/<scoring id>/` holds a behavior scoring's saved events the
same way, one `rev<N>` folder per changed save with `events.mosaic.json` and an
`events.csv` export, and a run that reads one records the revision it read.
`labels_raw/tags/dataset/` holds the [sequence tags](#sequence-tags) the same way, one
table per `rev<N>` folder.

## Where a dataset can live

A dataset needs a filesystem that supports file locks, because a shared-mode index write
takes one and a job takes the dataset lock. A local disk does. On a mount that refuses
locks, the first write raises `IndexLockUnsupported`, and mosaic does not fall back to
writing unlocked. A lock that fails with `EIO` or another unexpected errno for a second
raises the same error. Its message names the mount, the errno and how long the attempts
took. Keep the dataset on a disk that locks, and declare the recordings on the share as
a [source](#add-sources-and-scan).

The locks are POSIX record locks over the whole lock file. They exclude the processes of
one machine. They exclude other machines only when the filesystem enforces locks across
them, and two writers on different machines are then serialized. A parallel filesystem
such as GPFS does, and writers on 20 hosts of one GPFS volume lost no rows in a test.
Two machines writing one synced folder, such as a Dropbox folder, each lock their own
copy, and the sync service then makes conflicted copies of the index without an error.
An NFS volume mounted with `nolock` keeps each machine's locks local in the same way.
Write to such a dataset from one machine at a time.

An NFS volume with locking on excludes the other machines, but that is not enough for
concurrent writers. A machine can read an index that another machine replaced as the
older version, and write it back without that machine's rows. On an index that is not
tracked (below), nothing reports it. Concurrent writers on several NFS clients are not
safe: write to such a dataset from one machine at a time, or run the writers in [attempt
mode](#writers-on-several-machines), where each records its index rows in a file of its
own and a commit applies them. Attempt mode is experimental in this release (see
[Writers on several machines](#writers-on-several-machines)).

On a network mount (`nfs`, `nfs4`, `gpfs`, `cifs`, `smb3`, `smbfs`, `lustre`, or any
other type that is not a local disk), the first write of an index in shared mode also
tracks it: it creates the index's first generation record, as a commit does. A later
writer then detects an older version that a late rename put back, and repairs it. Every
process that writes such a dataset must run the same mosaic release, mosaic-api and the
host that gates the jobs included. A write by an earlier release goes past the record.
Every later writer of this release then stops, and every reader that must see the
committed index waits up to the visibility limit and refuses with
`IndexGenerationStale`, until `mosaic runs commit -m dataset.yaml --accept-current
INDEX` takes the file up. Mixed releases on one network dataset are unsupported. A
dataset on a local disk, and a mount whose type mosaic cannot read (every mount off
Linux), stay as they were. A mount that refuses the hard link a record is written with
falls back to the untracked write and warns with a `UserWarning`, once for each dataset
in a process. An index that already has records still raises `IndexFenceUnsupported`
there.

Upgrade every process that writes a dataset before running them at once. On a local disk
and on GPFS, the `flock` of an earlier release and the record lock do not exclude each
other, so a writer of each can lose the other's rows. On NFS they do.

A CIFS (SMB) share sends locks to its server, but its client caches by default. A
machine then reads a file another machine replaced as the old version, and writes it
back without that machine's change, or fails to open it with `Invalid argument`. On
Linux, mosaic therefore refuses every write that takes an index lock on a CIFS mount
whose `actimeo` or `closetimeo` is above 0, or whose `actimeo` is not set, and raises
`IndexLockUnsupported` naming the mount. That covers an index write and the writes of
the manifest, of saved selections and of definitions, a pipeline submission, a driver
takeover, the params of `select-frames`, an arena layout file and a
[camera calibration](#camera-calibrations) file. Reads and dry runs are not refused.
Remount the share with `actimeo=0,closetimeo=0` on every machine that
writes the dataset (`actimeo=0` alone where the mount shows no `closetimeo`, as on
kernels before 6.0). A job in attempt mode, the commit and `--accept-current` run on a
mount that caches, because every read they make is checked against a generation record.
An attempt-mode job that updates the manifest, `convert-labels`, a write that divides a
recording or the first conversion that leaves a tracks table unstored, refuses there
too, before it converts a file or records a row. A reader of a committed index retries
an open that fails with `Invalid argument` for up to the visibility limit.

Where one machine alone writes the dataset and you cannot remount, set
`MOSAIC_ALLOW_CACHING_MOUNT=1` in the environment of its processes. A write then goes
ahead and warns with `CachingMountWarning`, once for each mount in a process, naming the
mount, its options and the risk. Any other value of the variable refuses. Set it only
where one machine alone writes the dataset, and never for jobs on several machines: a
caching client there loses rows without an error. The variable is read per process and
is stored nowhere in the dataset.

### Writers on several machines

A set of jobs on several machines, such as a Slurm array, writes through attempt mode.
Each job records its changes to the indexes in a rows file of its own instead of writing
the index, and a commit applies the rows afterwards, one index at a time. Two jobs then
never rewrite one `index.csv`, and a stale read on a network mount cannot drop a row. A
job is in attempt mode when `MOSAIC_ROWS_BATCH` names a batch, or `mosaic run` is given
`--rows-batch NAME`. The name holds 1 to 100 characters of `A-Z`, `a-z`, `0-9`, `.`, `_`
and `-`, and every job of one array uses the same one. Run ids and outputs are the same
with and without it.

!!! warning "Attempt mode is experimental"
    Attempt mode (`--rows-batch`, `--after-batch`, `mosaic runs commit` and
    `MOSAIC_ROWS_BATCH`) is outside the compatibility promise: its options, run-log
    events and files under `.mosaic/rows/` may change in the next release. It has known
    gaps:

    - A job whose execution id is the batch's name commits the batch alone when it
      ends, and the other jobs' rows are never applied. Give a batch of several jobs a
      name that is none of its jobs' execution ids.
    - A commit judges the entries the batch's record names, so an entry outside the
      record that a job computed is reported by no one.
    - A late rename of an output, by a job that stalled before it and resumed after
      another took over its claim, is caught for the entries a commit fences and a job
      checks before it plans ([The output fence](#the-output-fence)), and for no other
      reader. A row written before digests were recorded is read unchecked.
    - Every writer of one network dataset must run the same release.

The rows wait in `.mosaic/rows/<batch>/` until the commit, so an index appears with its
first committed rows, and a run that reads the index before then does not see them. Pin
the tracks variant, as `--tracks-run-id` does below, because the jobs of a batch must
read one. Name the batch yourself, so that its record of expected entries exists before
the array has a job id:

```bash
batch=speed-2026-12-21
awk '{print NR - 1 "\t" $0}' entries.txt > expected.tsv
mosaic runs expect -m dataset.yaml --batch $batch --entries expected.tsv
jid=$(sbatch --parsable --no-requeue --array=0-89 --export=ALL,MOSAIC_ROWS_BATCH=$batch --wrap 'exec mosaic run -m dataset.yaml --feature speed-angvel --tracks-run-id trex.0.1-abc123def0 --entries "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" entries.txt)"')
cid=$(sbatch --parsable --dependency=afterany:$jid --wrap "mosaic runs commit -m dataset.yaml --batch $batch --expect-tasks 90")
sbatch --dependency=afterok:$cid --wrap "mosaic run -m dataset.yaml --feature next-feature --after-batch $batch"
```

The array runs 90 jobs, each over the entry on one line of `entries.txt` (as
`group:sequence`). `--no-requeue` keeps Slurm from running a task again on its own.
`afterany` starts the commit when every task has ended, failed ones included, since the
others' rows are valid. `--expect-tasks 90` makes the commit read the batch's rows
files, group them by task, and wait until each of the tasks 0 to 89 has an attempt that
ended on its own. It applies the attempts in the order they started, so the index is the
one a single machine would hold after running them one after another. A job that follows
the array names the batch with `--after-batch` (repeatable, or `MOSAIC_AFTER_BATCHES`
with the names separated by commas), and before it plans, waits for the commit and for
its machine to see the commit's result. Name every batch whose rows the job reads.

The script ends with `exec mosaic run ...`, and a run is stopped with `scancel
--signal=TERM --batch JOBID`. A cancel reaches mosaic only as `SIGTERM` to its process.
A plain `scancel` signals the batch step, which is the shell, and the shell dies without
telling mosaic, so the run-log never reads `cancelled` and the killed job is judged by
its silence instead.

**The record of expected entries.** A commit judges the batch against the entries it was
given, because a job that dies before it reports cannot report what it never reached.
`mosaic runs expect` writes the record once, before the first job of the batch runs.
`--entries FILE` holds one entry per line, as `GROUP:SEQUENCE` (`GROUP:SEQUENCE/CAMERA`
where the cameras are known), each optionally prefixed by the task that owes it and a
tab. A line without a task belongs to a batch without tasks. The command exits 0 when
the batch's record holds these entries, written now or by an earlier call, and exits 65
with `expected_entries_differ` when it holds others: a record is never rewritten. A
commit of an array, of several attempts, or of a batch named other than its one attempt,
with no record, exits 65 with `expected_entries_missing` and applies nothing. Write the
record and run the same command again. A job that is alone in its batch writes its own
record from the entries it resolves. A queue that splits a step into jobs writes the
record itself.

A task that never ends on its own, because it was cancelled, killed or lost with its
node, is run again under the same batch with `MOSAIC_ROWS_BATCH` set to the batch and
`MOSAIC_ROWS_TASK` to the task's index (`SLURM_ARRAY_TASK_ID` names it otherwise). Then
run the same `mosaic runs commit` command again. A batch that is not a numbered array
names its attempts instead, `--attempt EXECUTION_ID` once for each, in the order they
apply: give each job `--execution-id` when you start it, and pass the same ids. Run
`mosaic runs expect` for the batch before the first of them, with every entry the jobs
owe and no task prefix. A job that is the only one of its batch, such as a single
`mosaic run --rows-batch` with the name of its own `--execution-id`, commits its rows
itself when it ends, and `mosaic runs commit --batch NAME --attempt NAME` commits them
if that failed.

A job run again under the batch waits for an entry that a job of the same batch held,
and takes it over: at once when the holder's process is gone from the same host and
boot, after the holder's liveness window on another host, and at once when the holder's
run-log is closed. Past the window plus the visibility limit it skips the entry as
`held_by`, and an entry held by a job of another batch is skipped at once. The commit
lists a skipped entry as dropped `held` when no row arrives. A job outside attempt mode
reports a skipped entry the same way: it records the entry as a failed entry of type
`EntryHeld` naming the holder, so the job reads `partial`, and a job whose every entry
was held reads `partial` and not `AllEntriesFailed`. A rerun serves the entry from the
holder's row once it is written.

One process runs an execution id at a time. A job takes `.mosaic/runs/<id>.process`
before it writes anything, and a second job of a live id waits up to ten minutes (the
liveness window, ten times `MOSAIC_LIVENESS_INTERVAL_SECONDS`), writes nothing to the
run-log, and exits 65 with the reason `execution_running`. A job of an id whose earlier
process is gone takes the claim over and takes its own entries back. A requeued task
that starts while its predecessor still runs therefore waits up to the liveness window
for it, then refuses. A process that was suspended past the window and resumes after
another process took its claim stops at its next entry and writes nothing more to the
run-log. Two containers that share a host name and a boot are told apart by the pid
namespace that each claim records, so one never reads the other's claim as its own.

A job that ends removes its claim and leaves a small `<id>.process.taken-<process>` file
beside the run-log. The file keeps a waiting job and the ending one from both acting on
the claim. It can be deleted when no job of that id runs or waits.

A claim file that exists but cannot be read, after a few tries within a second, counts
as held by a live process: the job refuses, and so does a tracker or a sweep that
meets such a claim on a run root. `mosaic release --force` removes the unreadable
claim files of the run roots and of `media/claims`, and with `--execution-id ID` the
unreadable process claim of that id; without `--force` it lists them. A process that
was killed in the instant between taking a dead holder's claim over and writing its
own leaves the dead holder's claim standing, and every later job of the id reads it as
held and refuses with `execution_running`. A process killed in the instant of releasing
its own claim leaves it the same way. `mosaic release --execution-id ID`, run on
the host that held it, frees that process claim, the export claims of `media/claims`
and the run roots that the id holds. It refuses a claim of another host. It refuses a
claim of another container on this host, and a claim of a process that still runs,
unless `--force` says otherwise: a restarted container has a new pid namespace, so
`--force` releases what its predecessor left.

A claim on an entry, a run root, an export or a commit is judged by one rule. A job
writes an `alive` line to its run-log after each interval of silence, 60 seconds unless
`MOSAIC_LIVENESS_INTERVAL_SECONDS` sets another, and records the interval on its
`started` event. Another host reads the job dead after ten intervals without a line, 600
seconds by default, so a site where an append shows late on another host sets the
variable higher, and every reader uses the interval the job recorded. A holder on this
host is dead at once when its process is gone, and a holder whose run-log is closed no
longer holds. A claim of a process that wrote no run-log reads live while its pid runs
on its host, so `mosaic release` refuses it, as it refuses any claim of a running
process, unless `--force` says otherwise. A taker first creates a takeover token beside
the dead claim, because only one taker can create it. A taker that died between the
token and the claim leaves a claim that every later taker reads as held. The directory
of a tracker entry and the TRex slot are removed by `mosaic sweep-tracking --apply` once
they are reclaimable, and a run root or a commit's claim is freed by `mosaic release
--execution-id ID` on the dead holder's host, with the id of the dead holder (for a
commit, the id of its run-log).

A machine waits for a file another machine wrote, up to the visibility limit, 1800
seconds unless `MOSAIC_VISIBILITY_LIMIT_SECONDS` sets another. Set it from the lag your
site shows. Past the limit a commit or a following job refuses, and the same command run
again continues.

On some network storage, such as an NFS mount that two servers serve, a new file can
stay hidden from a machine until its folder changes, and a longer limit does not help. A
command that writes the dataset, such as a job, `mosaic runs commit` or `mosaic
reconcile --apply`, repairs this itself: while it waits, it creates and removes a
temporary file in the folders it reads. A `mosaic runs commit --expect-tasks` that has
rows to commit therefore takes at least 15 seconds at the default limit, and so
does one of a single job that recorded no expected entries. A read-only command, a dry
run and `mosaic pipeline input-size` do not write, and cannot repair it. When one of them
reports that a file is not visible, create and remove any file in that file's folder, on
a machine that mounts the dataset, then run the command again. If the folder itself is
missing, use its parent. Folders outside the dataset's directory, such as those of a
linked dataset, need the same step, also for a job.

What a commit reports. Once every attempt of the batch is committed, it judges each
entry of the batch's record (above) in every index the batch writes. An entry is
accounted for by a committed row, by a failure an attempt recorded (`entry_error`), or
by `no_row`, which an attempt records for an entry that owes no row, such as a linked
entry or an entry with no input. Any other entry is dropped, so a job that was killed,
cancelled or lost leaves its entries listed instead of missing.

- `entries_dropped` lists each entry that no attempt accounts for, and the entries whose
  rows the commit could not apply: two new entries with one key, and a new entry whose
  key a committed row already holds. When both belong to one run, the commit removes the
  held row too. An entry with an empty `index` is listed because no attempt named an
  index to look in. Each entry carries the `reason` it has no row: `not_reached` (no
  attempt started or ended it), `interrupted` (the last attempt to start it never ended
  it), `held` (another execution held it), `row_lost` (an attempt marked it rowed and
  its rows never arrived), `ended_without_row` (an attempt ended it with no row and no
  reason), `collision` (its key is another entry's), `output_replaced` (its output
  matches none of its rows, see [The output fence](#the-output-fence)), and
  `unaccounted`, which only a following job reads: an entry the batch expected that the
  commit neither rowed, listed, nor left to an attempt's failure or `no_row`. The commit
  finishes, reads `partial`, and lists them as failed entries. A pipeline step that
  follows reads them as its parent's failed entries and refuses the shortfall unless it
  allows partial input. A `mosaic run --feature` or `--kind` after `--after-batch` does
  not refuse. It prints the entries in its scope on standard error, one line each,
  records them in a `parents_dropped` event of its run-log, and goes on over what the
  commit applied. Its `--json` payload lists them as `parents_dropped` (empty when there
  are none) and reads `"status": "partial"` when any is listed, as a run that lost
  entries of its own does. Read the commit's `entries_dropped` (`mosaic runs commit
  --json`) for all of them, and run the work of those entries again.
- `files_left_out` lists a rows file that a commit does not apply: one whose attempt
  never showed a `started` record within the visibility limit, in a task that another
  attempt ended, and one that `--leave-out` recorded. The file stays on disk.

A commit or a following job that cannot go on refuses with one of these reasons. The
dataset is left as the commit reached it. `mosaic runs commit` exits 65 with
`rows_not_visible`, `tasks_missing`, `batch_committed` or `expected_entries_missing`,
`mosaic runs expect` exits 65 with `expected_entries_differ`, a job exits 65 with
`execution_running`, and the following job exits 65 with `parent_uncommitted`.
`rows_uncommitted` is different: the attempt shows it as `commit: failed` on its
terminal event and a message on standard error, and its exit code does not report it.

| Reason                     | Cause                                                                                                                                                                                                                                                                                                                       | What to do                                                                                                                                                                                                                                     |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rows_not_visible`         | Rows files or run-logs of the attempts did not show in time.                                                                                                                                                                                                                                                                | Run the same command again. The passes that finished stand.                                                                                                                                                                                    |
| `tasks_missing`            | A task had no attempt that ended on its own. It names the task indexes.                                                                                                                                                                                                                                                     | Run those tasks under the same batch, then the same command.                                                                                                                                                                                   |
| `batch_committed`          | The batch's commit already finished and some rows file asked for was not applied. It names the attempts.                                                                                                                                                                                                                    | Run their work again under a new batch. `mosaic runs commit --batch NAME --leave-out FILE` then records the file as left out.                                                                                                                  |
| `rows_uncommitted`         | An attempt's own commit at its end failed.                                                                                                                                                                                                                                                                                  | `mosaic runs commit --batch NAME --attempt NAME`.                                                                                                                                                                                              |
| `expected_entries_missing` | A commit of an array, of several attempts, or of a batch named other than its one attempt found no record of the entries it expects.                                                                                                                                                                                        | `mosaic runs expect`, then the same commit again.                                                                                                                                                                                              |
| `expected_entries_differ`  | `mosaic runs expect` found a record of other entries for the batch.                                                                                                                                                                                                                                                         | Keep the record: it is never rewritten. Use a new batch for other entries.                                                                                                                                                                     |
| `execution_running`        | A job found another process running its execution id.                                                                                                                                                                                                                                                                       | Wait for that process to end, or give the job an id of its own.                                                                                                                                                                                |
| `parent_uncommitted`       | A job that follows a batch found its commit unfinished, failed, given up by the queue, or its result not visible. `detail.state` says which: `pending`, `failed`, `given_up`, `regressed` or `not_visible`. It is `rename_history_unreadable` when [the history of renamed ids](#renamed-ids) is needed and cannot be read. | Fix or finish the commit, then submit the job again. For `regressed`, `mosaic runs commit --repair INDEX`. For `rename_history_unreadable`, make the file at `detail.path` readable by this version of mosaic, without editing or deleting it. |

`--expect-tasks` on a batch whose commit already finished reads the files this machine
lists and does not wait for one it cannot see yet, so `mosaic reconcile --apply` reports
such a file later.

`mosaic runs commit` exits 0 when the commit finished, or when another commit of the
batch holds it, in which case it does nothing.

`mosaic reconcile --apply` renames run folders and remaps run ids, so it raises
`UncommittedRows` while a rows file of a batch is not committed. The error lists each
batch with its commit command. A batch whose commit already finished without a file is
listed apart in `finished_batches`, with the `--leave-out` command that records the file
as left out once its work has run again under a new batch.

An index that a writer outside this scheme replaced, by hand or with an earlier release,
stops every commit to it with `IndexGenerationStale`. The error names the recovery,
`mosaic runs commit -m dataset.yaml --accept-current INDEX`, which takes the file as it
is and puts back the rows the foreign write dropped, except those a later change removed
on purpose. The same option takes up a `params.json` of a run or a variant that no
longer matches its record, as it is, and lists the files it took under `sidecars`. It
never overwrites a `params.json` that is present, and it rebuilds one that is missing
from the retained records.

#### A file that holds an older generation

A stalled writer's late rename, or a client's cached copy, can leave an index holding an
older generation than one already committed. A job that decides from the index, which
means every run, plan and verification, waits up to the visibility limit for the file to
show the newer generation and then refuses, so it never plans from an older index than
one it read before. After a commit it follows, the refusal is `parent_uncommitted` with
the state `regressed`. A sizing verb reports `index_unverified` with the state
`regressed` or `unmatched`, naming the command that puts it right. Any other read raises
`IndexGenerationStale`. A file that matches no generation record at all, because a
writer outside this scheme replaced it, waits the same way and is put right by
`--accept-current`, as above.

`mosaic runs commit -m dataset.yaml --repair INDEX` publishes the latest generation of
the index again. The command waits up to the visibility limit, counted from its own
first look at the file. If the file is unchanged by then and the record's writer is no
longer live, it replays the latest record over the file and prints `repaired`, or
`current` when the file already matched. It exits 1 when the writer is still live: run
it again once that writer has ended. It takes no other option. No read ever repairs an
index.

A verb that only shows the dataset, such as `mosaic inventory`, `describe`, `summarize`,
`sequences`, `models`, `preview` and the listings of selections, sequence tags, arenas
and pipelines, reads an index as the file holds it, at once, in place of the wait and
the refusal, because it decides nothing a later step relies on. The next read is newer.
A reader that decides takes a root's compositions from the root's own index. The
`sequences.csv` of a raw root is a copy for display.

#### The output fence

A job that stalled after another took over its claim, or a pod still running after
Kubernetes marked it failed, can rename its output over a newer one at the same path.
Each row of an index that describes an output file therefore records `output_digest`:
the digest of the file's bytes, taken from the staged file before its rename. For an
output that is a directory, such as a frame run, it is the digest of the directory's
listing, each file's relative path and size. A row that a cache hit serves keeps the
digest it recorded, and a row written before the column existed is read unchecked. The
digest enters no run id.

The commit fences an entry when two writers of its output can exist: a takeover token of
this batch lies in the entry's claim directory, two attempts of the batch recorded the
entry, an attempt of the batch ended it with another batch's row accounting for it, or
another batch's row for it arrived after the attempt read the index. It holds the
entry's rows back until the last pass, reads the output once, and applies the row whose
digest the output matches. An output that matches none of the rows drops the entry as
`output_replaced`, which reads `partial`. A match with the row of the entry's last
claimant, or with another batch's committed row, counts at once. Any other outcome, an
absent output included, counts once the commit has seen it for the visibility limit, and
an output that is still changing at twice the limit is dropped. A fenced entry therefore
holds the end of a commit for up to twice the visibility limit. The commit's terminal
event lists the entries it fenced as `fenced`.

A job that follows the batch reads each entry its parents' commits fenced once, before
it plans, and treats an output that differs from its row as a failed input,
`output_replaced`, which is final once it has held for the visibility limit. A row
without a digest is read unchecked. An index that no row family with an output matches
is named on standard error, and its entries go unchecked. `mosaic run` and `mosaic
pipeline settle` register the tracking row families before they wait, so the indexes of
tracking are checked.

The fence is not complete. A rename that is not yet visible when the commit looks, or
that comes after a job has checked, is not caught, and readers that never check read
whatever the file holds: a cached step that loads no input, `load_values`, inventory,
status, exports, visualization and `load_tracks`. A commit killed between its last pass
and the generation that applies the fenced entries leaves their rows out of the index
until the commit runs again, and a `mosaic reconcile --apply` in that window renames run
ids that the held rows still name. Run the commit again first.

A commit names each run by the id it had at the time. A job that follows it looks each id
up in [the history of renamed ids](#renamed-ids). A parent that was renamed after its
commit is therefore judged and reported under its present id. The history can lack a
rename: an older release made it, this machine does not see the new file yet, or writing
it failed, which lasts until an apply can write it. Where the index then shows that the id
has gone, the job reports the loss with no run id. It then is not tied to one run and can
report too much. This does not catch every such rename.

Keep `.mosaic/rows/` and `.mosaic/index-generations/`. The first holds the rows of work
whose commit has not run, and the second the record of every commit, which a repair
reads. A commit deletes generation records older than 14 days, except the latest two,
and a rows file once every record that names it is older than that. It never deletes a
rows file of a batch that no record names, because it holds rows that are not in the
index. Attempt mode runs without a warning on a local disk, NFS and GPFS, and warns with
`UnprobedMountWarning` on any other mount, a CIFS share included, which may show a stale
file for longer than the limit. A mount without file locks, such as an NFS home mounted
with `nolock`, stays unsupported for writing a dataset.

### A share mounted at another path

An index, a root, a source or a link can name a file by an absolute path. Another
machine that mounts the same share at another path, such as a container or a cluster
node, cannot open that path. Set `MOSAIC_PATH_MAP` on that machine to a JSON object of
absolute prefixes, each recorded prefix mapped to the prefix where this machine mounts
it:

```bash
export MOSAIC_PATH_MAP='{"/data/lab": "/mnt/share/lab"}'
```

Every open of a dataset reads the variable, in the CLI and in Python, and so do the
worker processes of a run, which inherit it. An absolute path that does not exist as
recorded is read under the destination prefix: a cell of an index, a root in
`dataset.yaml`, and the path of a source or a link. A path that exists as recorded is
used as it is, and a relative path is never mapped. Prefixes match whole path
components, so `/data` does not match `/data2`, and the longest matching prefix wins. An
unset or empty variable changes nothing.

A path the machine writes outside the dataset keeps the recorded prefix. A run on the
mount `/mnt/share/lab` writes `/data/lab/clips/a.mp4` into an index, so the machine that
recorded the share reads that index without a map. A path inside the dataset is written
relative, as without a map. A root in `dataset.yaml` stays as recorded, and a save from
the mapped machine does not rewrite it.

A malformed value stops the open with `PathMapError`, which names `MOSAIC_PATH_MAP`. A
value is malformed when it is not a JSON object, holds a key or value that is not a
non-empty absolute path string, or maps two recorded prefixes to one destination. A
mosaic-queue site that sets `data_root_map` exports the variable to each job.

`Dataset.remap_roots(path_map)` adds pairs to the map for one open dataset. It does not
change `Dataset.roots` or `dataset.yaml`: `get_root` returns the mapped root where the
recorded root does not exist, and an existing recorded root is used as it is, so
`remap_roots({"/old": "/new"})` leaves a root at `/old` in use while `/old` exists.
`Dataset.roots` keeps the recorded root. A pair for a prefix that the variable maps
replaces the variable's pair, and a path written under either destination is stored as
it is, not under the recorded prefix. `rewrite_index_paths` rewrites the cells on disk
for a share that moved for good.

## Index files placed in the dataset

If you copy or move your files into `media_raw/` or `tracks_raw/`, index them in one
call:

```python
ds.index_media([ds.get_root("media_raw")], extensions=(".mp4", ".h264"))
ds.index_tracks_raw([ds.get_root("tracks_raw")], patterns="*.npz", src_format="trex_npz")
```

Each writes one row per file into that root's `index.csv` — for media, where the file
is and what `ffprobe` measured from it. Nothing is recorded in the manifest, so
picking up new files means calling it again.

### Index tables already in the dataset

Tables that you copied into `tracks/` or `labels/` have no row in the dataset's index,
and `mosaic reindex` only drops rows of files that are gone. Two calls record them
without converting or moving a file. Each reads one variant directory, the directory
under `tracks/` or under `labels/<kind>/` whose name is a run id and whose `params.json`
came with the copy:

```python
from mosaic.core.dataset import open_dataset
from mosaic.core.pipeline.labels_index import index_labels_variant
from mosaic.core.pipeline.tracks_index import index_tracks_variant

ds = open_dataset("dataset.yaml")
index_tracks_variant(
    ds, "convert-calms21_npy.1-a3f2b1c8e9", std_format="mosaic_v1", carries_tracklets=True
)
index_labels_variant(ds, "behavior", "convert-labels-calms21_npy.1-5c0d7e21ab")
```

Each returns the number of rows it wrote, one for each `<entry key>.parquet` or
`<entry key>.npz` of the directory. A name that starts with `.` and any other file are
skipped. `std_format` is the track schema that every table must pass, and
`carries_tracklets` says whether an `id` follows one animal over time, or is `None` when
you do not know. Run either call again after adding files. It replaces the rows of the
files it finds. To drop the row of a file you removed, run `mosaic reindex --apply`.

A row records what mosaic measures from the file: for tracks, the row count, the
keypoints, the extent and the pair counts, and for labels the `label_format`, the frame
count and the label ids and names. The frame count is one past the last frame, so a file
whose last frame is 899 records 900, and a file without frames records 0. A
`multi_label_v1` file holds no frames and records its largest scored end frame, or 0
when it scores nothing. The `producer` is the kind that the run id names. The source
file, its md5, what the variant consumed and, for tracks, the first frame stay blank,
because the dataset does not contain the source file. With the first frame blank, mosaic
reads each table's `frame` values as frames of the video counted from its first frame,
so copy tables numbered that way.

Both calls refuse before they write anything, and a refusal leaves the index and the
files as they were. Each raises `ValueError` for:

- a `run_id` that is not an op run id, such as `<kind>.<version>-<digest>`;
- a directory without a readable `params.json`, or one whose op is not the kind of the
  run id;
- a table or file whose `group` and `sequence` are not the one entry that its file name
  gives;
- a variant whose index rows a conversion or another producer wrote. Those rows record
  the inputs it consumed, and indexing again would drop them. Index only what the
  dataset received by copy.

For tracks, it also refuses a table that fails the strict schema check for `std_format`.
For labels, it also refuses a sidecar whose `kind` is not `label_kind` and a file that
lacks `label_format`, `frames`, `label_ids`, `label_names`, `group` or `sequence`. A
`multi_label_v1` file needs no `frames`, and is refused where it breaks a rule of its
format. An entry that shares its key with another entry of the index or of the media
index raises `EntryKeyCollisionError`. Each call writes its rows in one batch, so after
a refusal or a collision no row of the variant is written.

## Add sources and scan

When the files stay where they are — a NAS, an external volume — or when one dataset
draws on several places at once, declare each as a **source**. The manifest then
records where everything comes from, and one `scan` refreshes all of it:

```python
from mosaic.core.manifest import MediaScanSource, TracksScanSource

ds.add_scan_source(MediaScanSource(
    id="day1",
    path="/Volumes/behavior-nas/day1",
    extensions=(".mp4", ".h264"),
))
ds.add_scan_source(TracksScanSource(
    id="trex-out",
    path="/Volumes/behavior-nas/trex_out",
    patterns=("*.npz",),
    src_format="trex_npz",
))
```

```bash
mosaic sources add -m ~/dataset/dataset.yaml --kind media \
    --path /Volumes/behavior-nas/day1 --extensions .mp4,.h264
mosaic sources add -m ~/dataset/dataset.yaml --kind tracks \
    --path /Volumes/behavior-nas/trex_out --patterns '*.npz' --src-format trex_npz
```

Each source carries its whole recipe — extensions or globs, the converter that reads
them, how identity is derived from a path — so one dataset can draw on several kinds
of input at once.

The above shows specifying directories. Alternatively a **files** source claims
exactly the paths:

```bash
mosaic sources add -m ~/dataset/dataset.yaml --kind media --id pilot \
    --path /Volumes/behavior-nas/pilot \
    --file trial_03/cam0.mp4 --file trial_07/cam0.mp4
```

Then scan:

```python
ds.scan_media()
ds.scan_tracks()
```

```bash
mosaic scan -m ~/dataset/dataset.yaml
```

A scan writes the same index rows as the calls above, for every declared source at
once. One call per kind, and each raises if that kind declares no source; the CLI form
dispatches over whatever the manifest holds. Rescanning is safe to repeat, because a
scan replaces only what its own sources claim, and the row of a media file that moved out
of an absent source (below).

A media scan probes new files in worker processes, one per physical core the process
may use, at most 32, and no more than the files to probe. A container's CPU quota counts
as its processors. It reuses the measurement of an indexed file whose resolved path, size
and modification time are unchanged. A scan with `--reassign` and `mosaic reprobe-media`
measure every file again.

The workers start as fresh processes that import the calling script again. A Python
script that calls `scan_media()`, `index_media()` or `write_media_index()` puts the call
under `if __name__ == "__main__":`. Without the guard each worker runs the script's code
above the scan call again, in parallel with the calling process, before it ends. A manifest
edit, a feature run or a file write placed there happens once more per worker. The scan
then warns on stderr and probes the files in the calling process one at a time. The CLI
and notebooks need no guard.

A scan of a large source takes a while. It writes a `scanning <kind>: sources <ids>`
line to stderr as each kind starts, and its progress and errors go to stderr too, so a
scan run in the background redirects both streams:

```bash
mosaic scan -m ~/dataset/dataset.yaml > scan.log 2>&1
```

A source path may also be relative to the dataset, so `--path media_raw` declares the
files you placed there as a source and brings them under `mosaic scan` too.

`imported/` and `linked/` at the top of a dataset are names that `mosaic export` uses
([Move or share a dataset](guides/pipelines/move-a-dataset.md)).
Such a folder holds the marker file `.mosaic-project-file` when an export added it. A
source declared above a marked folder leaves it alone: a scan adds no file of it and
keeps the rows it has, and removing the source drops none of them. A source declared
inside it is scanned as any other, and a file that a source lists is taken wherever it
is. A folder of either name without the marker is scanned as any folder, and `mosaic
export` refuses the dataset until it is renamed. After the rename, `mosaic scan` finds
the files again where a source above the folder covers them, and rows that no source
covers keep the old paths. A source whose own path or listed files lie in the folder
finds nothing at its old paths: remove it with `mosaic sources remove -m dataset.yaml
--kind KIND --id ID --drop-rows`, add it again with the new paths, then scan.

A scan warns on stderr, and lists under `findings` with `--json`, what it drops: a
source whose path does not exist or is a link to one that does not (`sources add`
warns of this too, and still declares the source), a listed file that a rule skips,
such as a resource fork, a group pattern that matches no file, and the files a group
or sequence pattern misses (below).

A source is absent when its path does not exist, is a link to one that does not, is a
folder that contains nothing at all, or is a folder that cannot be listed. An unmounted
share leaves one of these. A source of listed files whose folder cannot be listed is
there while one of those files exists. A scan keeps the rows that an absent source
indexed, so an unmounted share loses none; scan again once it is back. This holds for an
absent source nested in the folder of another source. Each source that was there is
asked again after its files were read, so the rows also stay for a share that goes away
during the scan, unless its folder is emptied just before the index is written. With
`--prune-unsourced`, a scan refuses in that case and writes nothing of that kind. An
empty folder is warned of only where the index has rows of the source, so a new source
can be an empty folder. A folder that keeps any file or subfolder is not absent, and the
rows of the files deleted from it leave the index. If you emptied a folder on purpose,
`mosaic scan --kind <kind> --prune-unsourced` drops its rows, with every other row of
that kind that no present source claims. No scan prunes a label series: for a series
source, `mosaic sources remove --kind labels --id <id> --drop-rows` undeclares it and
drops its rows.

A media file that moved keeps the `cm_per_pixel`, the assigned identity and the place
in the order of the clips of its row, so the entry keeps its timeline and what was
computed from it stays current. A media scan gives them to the new row when the old file
does not exist and the new row has its entry, its camera and its content (`video_uuid`),
at a path that the index did not have. The file can have moved within a source or from
one source to another. `--reassign` derives the identity again. One new row replaces one
old row. Nothing is handed over where the choice would be a guess: the old rows of one
content differ in scale or in whether they are assigned, or there are more new files
than old rows and the old rows have either.

A move out of a folder that is now absent, or out of a source that `--only` leaves out,
leaves a row that the scan would keep. It drops that row and reports `file_moved`, which
names both paths. Where the choice would be a guess, the old rows stay. Any other move
reports nothing, unless the new row has a scale other than the old one; it keeps its
own, and `file_moved` names both.

A file that still exists at its old path is a copy and takes no place in the order. A
new row without a scale takes the `cm_per_pixel` of the indexed rows of its entry,
camera and content, when those that have one agree.

A move does not keep everything in these cases:

- **The old source is scanned first.** With `--only` on the source that the file left,
  its row leaves the index before the file is seen at its new path. The row of a later
  scan has no assignment, is added behind the other clips of its entry, and takes a
  scale only from another row of the same content.
- **The file takes the path of another indexed file.** It takes the place, the scale and
  the assignment of that path. A file that left such a path for a new one is added behind
  the other clips of its entry.
- **The file was assigned to an entry other than the one the scan derives.** It is
  indexed at its new path under the derived name: assign it again there. From an absent
  folder, or one that `--only` leaves out, the old row stays, so assign first, which
  gives the new row the scale of the old one, and then prune the old row. Otherwise the
  old row leaves with the scan, so set the `cm_per_pixel` again. Where the entry has other
  clips, the file is added behind them, so once the old row is gone, arrange the clips
  again.
- **Another file of its entry is assigned elsewhere.** A moved file is then left out of
  the index as a new video (`file_left_out`), and its old row leaves. Assign it at its
  new path and set its `cm_per_pixel` again. It is added behind the other clips of its
  entry, so arrange the clips again.
- **A source is replaced by a new declaration.** No source claims the rows of a removed
  source, so they stay beside the new ones. Run the first scan of the new source with
  `--prune-unsourced`: once the new paths are indexed, a later prune drops the old rows
  with their assignments and their order.
- **A copy, then the original deleted.** The copy took no place in the order, and keeps
  none when the original goes, also with its assignment: arrange the clips again.
- **A guess**, as above, out of a folder that is present: the old rows leave.
- **The move changes the entry or the camera,** as a new file name can. It is a new file.

A row that was indexed through a link in the old folder names the link's target outside
it. The emptied folder does not claim such a row, so it stays beside the row of the new
path until `mosaic scan --kind media --prune-unsourced` drops it. A moved store of a
dividing source is refused, as any move of a divided store is.

A labels scan drops no row. When a new file names the entry and the format of a row of an
absent source, it reports `entry_also_kept`, with both files; if the file moved, `mosaic
scan --kind labels --prune-unsourced` drops the old row. A tracks scan refuses such a
move for a format that keeps one file per sequence, since two files of one format would
name one entry. For a format that merges several files per sequence (`trex_npz`) both
rows stay, and the conversion of the entry fails on the file that is gone. The scan
reports `entry_also_kept`, with both files, and `mosaic scan --kind tracks
--prune-unsourced` drops the old rows.

A files source indexes every file it lists that exists, whatever its suffix.

A tracks or labels source can name each entry's group from its path. `--group-pattern`
is a regex searched in the file stem, as the converter names the sequence, and its
first capture group is the group. `--group-path-pattern` is searched in the file's
path relative to the source, with `/` separators, so it reaches a folder. Its capture
groups, joined by `_` in order, are the group, so a group can name several folders:

```bash
mosaic sources add -m ~/dataset/dataset.yaml --kind tracks \
    --path /data/release --patterns '*.csv' --src-format deeplabcut \
    --group-path-pattern 'Behavior_data/([^/]+)/'
```

A group may not hold `__` or end in `_`, which would run into the `__` that separates
a group from its sequence in an entry key. A scan stops at a file whose group would,
naming the group, and indexes nothing.

A source takes one of the two group patterns. A manifest with a `--group-path-pattern`
source is written at version 5, and at version 8 when the pattern has more than one
capture group. An older mosaic refuses to open either. A manifest written before
version 8 whose pattern has several capture groups took the first alone as the group,
so mosaic refuses to open it until its extra groups are non-capturing, `(?:...)`, or
its `manifest_version` is 8.

`--sequence-path-pattern` names the sequence in the same way, from the path below the
source. Its capture groups, joined by `__` in order, are the sequence, in place of the
file stem. Use it when every recording has the same file name and its folders tell them
apart. It is refused beside `--multi-sequences-per-file` and for a format whose files
merge into one sequence. A manifest with a `--sequence-path-pattern` source is written
at version 7, which an older mosaic refuses to open. [Naming a sequence from its
folders](guides/tracking/import.md#naming-a-sequence-from-its-folders) gives an example.

**A file the pattern misses is not indexed.** An empty group is one you did not declare,
and every unscoped plan and read would take the file in with it. The scan reports one
`group_pattern_missed` finding for the source, with the number of files missed (`count`)
and the first few paths (`sample`), and indexes the rest. `mosaic describe --raw` gives
the count and the first ten paths for each source. A pattern that matches no file at all
indexes none and reports `group_pattern_unmatched` or `group_path_pattern_unmatched`
alone. A sequence path pattern is reported the same way, as
`sequence_path_pattern_missed` or `sequence_path_pattern_unmatched`, and a group pattern
is judged over the files the sequence pattern named. A rescan drops the raw index rows
that an earlier scan wrote for such files with an empty group. It leaves their converted
tables in place. Fix the pattern, or move the file, and scan again.

**Two tracks files may not name one entry.** A scan of a format that does not merge
several files into one sequence refuses two files that give the same group and sequence,
whatever names them, the file stem included. The refusal names both files and their
sources and comes before the scan writes anything, because a conversion keeps one table
per entry and drops the other recording. Rename a file, narrow a source's patterns so
one is not scanned, or name the sequences from their folders. Formats that merge files
into a sequence, rows that name no sequence (a source with
`--multi-sequences-per-file`), and a promoted correction beside its upload are not
checked.

**Hashing a large corpus is faster with threads.** `mosaic scan --checksum-workers N`
reads the tracks and labels files, and the files beside them, in `N` threads. A corpus
on a slow share gains most. It defaults to 1, refuses a value below 1, ignores media,
and changes no row: the index is the same for any count.

**Several tracks or labels sources may share a folder.** A source claims the files its
own patterns, exclusions and folder rules accept. Two sources over one folder, equal or
nested, are therefore allowed when they take no file in common, such as `*_a.csv` and
`*_b.csv` of one directory with different group patterns. A file that both take is
refused, when you declare the second source and when a scan finds it, before any index
is written. The refusal names how many files both take and up to five of them. Narrow
the patterns of one source, or add `exclude_patterns`. A rescan of one source keeps the
other's rows, and `mosaic sources remove --drop-rows` drops the rows of the removed
source alone. Two sources over a folder that does not exist yet, media sources and label
series sources keep the stricter rule: their paths may not be equal or nested. `mosaic
scan --only <source> --prune-unsourced` is refused when a source it leaves out shares a
folder with one it scans, because that source's rows would read as claimed by no source.
Scan both, or scan every source.

**Removing a source keeps its rows unless you ask.** `mosaic sources remove` undeclares
the source and reports how many index rows it was claiming. `--drop-rows` also deletes
them. A source claims the files its walk finds, so the rows of a folder of symbolic
links into storage elsewhere go with it, and a row no walk found, such as a reference to
another dataset's video, stays. A row of a link deleted before you removed the source is
found by no walk and stays. Once no source of that kind is left, `mosaic scan --kind
media --prune-unsourced` (or `tracks`, or `labels`) drops every row of that kind's
index, the references included, and no file. A scan of every kind leaves a kind with no
source alone.

### Several cameras

An entry can hold the recordings of several cameras. Each media row then names its camera
in the `camera` cell, and a tracker reads one camera of the entry
([Several cameras](concepts/tracks.md#several-cameras)). How a scan finds the entry and
the camera of a file depends on the file. In the examples, `ds` is the dataset and
`dataset.yaml` its manifest.
Each example starts from a new dataset, except where it continues the one before.

#### Synchronized Motif stores

The stores of one synchronized recording record one `synchronizationuuid`. They are one
entry, named without `.<camera_serial>`, and each store's camera is its serial. Nothing
has to be declared. A store that records `synchronization: none` counts as one without a
sync uuid. For the folders `rec.23200001` and `rec.23200002` under `/data/synced`:

```bash
mosaic sources add -m dataset.yaml --kind media --path /data/synced
mosaic scan -m dataset.yaml
```

```python
for row in ds.read_media_index():
    print(repr(row["sequence"]), repr(row["camera"]))
# 'rec' '23200001'
# 'rec' '23200002'
```

#### Cameras that record together without a sync uuid

Declare their serials as a set on a media source. The stores of the set's serials that
share a directory name before `.<camera_serial>` are then the cameras of one entry. For
`cam1/rec.23200003` and `cam2/rec.23200004` under `/data/paired`:

```bash
mosaic sources add -m dataset.yaml --kind media --path /data/paired \
    --camera-set 23200003,23200004
mosaic scan -m dataset.yaml
```

```python
for row in ds.read_media_index():
    print(repr(row["sequence"]), repr(row["camera"]))
# 'rec' '23200003'
# 'rec' '23200004'
```

In Python, give `MediaScanSource(..., camera_sets=(("23200003", "23200004"),))`. Repeat
`--camera-set` for another set. A set names at least two serials, and a serial is in one
set. Sets apply to every media source of the dataset, and two sources that name a serial
declare the same set for it. One store of a set that is indexed alone already has the
set's name and its serial. The sibling joins that entry later. Two stores of one serial,
or stores of two sets, that give one entry are refused.

#### A store alone

A store without a sync uuid, of no set, is a recording of its own. Its sequence is its
whole directory name. While it is the only camera of its entry, its `camera` is `""` and
its serial is in `camera_serial` alone. Its frame and media paths have no camera folder.
For the folder `rec.23200005` under `/data/single`:

```bash
mosaic sources add -m dataset.yaml --kind media --path /data/single
mosaic scan -m dataset.yaml
```

```python
for row in ds.read_media_index():
    print(repr(row["sequence"]), repr(row["camera"]), row["camera_serial"])
# 'rec.23200005' '' 23200005
```

When a plain video or a store of another serial joins its entry, the store takes its
serial as its camera, unless [outputs hold it](#what-outputs-hold). A further part of the
same serial in the entry is a clip of it and has the same camera. A store that records
no serial has camera `""`.

#### Plain videos named by their paths

`--entry-pattern` (`entry_pattern` in Python) is a regex searched in a video's path below
the source, with `/` separators. Its named groups give the entry: `sequence`, which is
required, and `group` and `camera`, which are optional. It refuses any other named group
and ignores unnamed ones. Anchor it with `^` and `$`. It is refused beside a `--layout`
other than `stem`. It does not consult the tracks, and importing tracks does not rename
a video. For `trial02/left/0.mp4`, `trial02/left/3500.mp4`, `trial02/left/10500.mp4` and
`trial02/right/0.mp4` under `/data/videos`:

```bash
mosaic sources add -m dataset.yaml --kind media --path /data/videos \
    --entry-pattern '^(?P<sequence>[^/]+)/(?P<camera>[^/]+)/[^/]+\.mp4$'
mosaic scan -m dataset.yaml
```

```python
from pathlib import Path

rows = ds.read_media_index()
for row in sorted(rows, key=lambda row: (row["camera"], int(row["video_order"]))):
    name = "/".join(Path(row["abs_path"]).parts[-2:])
    print(row["sequence"], row["camera"], row["video_order"], name)
# trial02 left 0 left/0.mp4
# trial02 left 1 left/3500.mp4
# trial02 left 2 left/10500.mp4
# trial02 right 0 right/0.mp4
```

A video that the pattern misses is not indexed, and the scan reports it
(`entry_pattern_missed`, or `entry_pattern_unmatched` when it misses every video). A
video that the index already holds keeps its row, and is measured again when its size or
modification time changed. One that can no longer be read keeps its old measurement, and
the finding counts and names it. A scan with `--reassign` drops such a row when a scan
derived it, it has no `cm_per_pixel`, its entry has no outputs and the pattern matches
another video. A copy that was added after a calibration took its `cm_per_pixel` from the
scan, and so keeps its row: to drop it, clear the scale of the camera, scan with
`--reassign` and set the scale again. An image store under such a source is named as in the
sections above, takes `--match-mode`, and is not counted as missed.

#### By hand

A `MediaIndexScope` gives the files of a scope their entry and camera. For
`top.mp4` and `side.mp4` under `/data/pair`:

```python
from pathlib import Path

from mosaic.core.pipeline.media_index import MediaIndexScope

ds.write_media_index(
    [
        MediaIndexScope(
            files=(Path(f"/data/pair/{camera}.mp4"),),
            group="",
            sequence="trial03",
            camera=camera,
        )
        for camera in ("top", "side")
    ]
)
for row in ds.read_media_index():
    print(row["sequence"], row["camera"])
# trial03 top
# trial03 side
```

`camera` is `None` by default. A plain video then has `""`, and an image store follows
the rules above. A value, `""` included, replaces a store's serial or its indexed camera.
A store without a serial keeps its indexed camera when the scope states none. A store
does not share a camera with media of another serial or of none: it keeps its serial, and
a line on stderr says so. A camera should not be the serial of another store. A video
that states it becomes a clip of that store's camera without a message, and a store that
states it can lose it on a repeated write. A camera may not contain `/`, `\` or NUL.

The write is refused, and writes nothing, when:

- A file would become a clip of a store that outputs keep at its camera, such as a file
  without a camera beside a tracked store of camera `""`. Give the file a camera of its
  own.
- An explicit camera would change a store that [outputs hold](#what-outputs-hold) at its
  present camera. The message lists them.
- A camera holds `/`, `\` or NUL, and the file does not have that camera already.

Unsynchronized stores of two serials under one scope are refused too, unless one declared
set holds both serials.

#### Clips

Files of one `(group, sequence, camera)` are its clips. Files that are at an entry
already stay first, also in a scan with `--reassign`. New files of pattern sources follow
them in the order of the sources and, within a source, in the natural order of their
paths, so `3500.mp4` comes before `10500.mp4`. A clip that arrives late becomes the last
one. `rearrange_media` corrects the order. It only previews unless `apply=True`. Converted
labels of the sequence block it, as does an order that would leave a camera unreadable.
An applied reorder makes the sequence's rows assigned ones:

```python
from mosaic.core.media.rearrange import Arrangement, rearrange_media

order = Arrangement(
    group="",
    sequence="trial02",
    order_by_name={"0.mp4": 0, "3500.mp4": 1, "10500.mp4": 2},
)
print(rearrange_media(ds, [order]).would_proceed)
# True
rearrange_media(ds, [order], apply=True)
```

#### What a scan reports

Each finding is reported once per source, with a count and up to five paths
(`mosaic scan --json` lists them under `findings`).

| Finding | Reported when |
| --- | --- |
| `entry_pattern_missed` | the pattern misses some videos |
| `entry_pattern_unmatched` | the pattern misses every video of the source |
| `identity_kept` | rows keep the entry and camera that the index has, where `--reassign` would give others, or `--reassign` adds files behind clips against their natural order |
| `kept_with_outputs` | outputs keep a row as it was in a scan with `--reassign`, or keep a store at its camera |
| `file_left_out` | a file is not indexed, or an indexed one is not moved, because other files of its entry are elsewhere or kept by outputs, or a store there is kept without a camera |
| `camera_named` | a store that had no camera took one. With tracks or tracker runs of unknown camera, the message says what to do with them |
| `camera_unnamed` | a store with a serial, or a file of an entry that a pattern names, has no camera beside a named one |
| `calibration_unmatched` | a [camera calibration](#camera-calibrations) is stored for a camera that has left its recording. Reported once per recording |
| `clock_failed` | the [clocks](#camera-clocks) of an entry were not built. The media is indexed. Reported once per entry, or once for a clocks root that shares its directory or a clocks index that cannot be read, and the message says what to change |
| `file_moved` | a row whose file is gone was replaced by the row of the same content at a new path: a row of an absent source or one that `--only` leaves out, or one whose scale differs from that of the new row |
| `entry_also_kept` | a new labels file, or a new file of a tracks format that merges several, names the entry of a row of an absent source. Both rows stay |

`index_media` and `write_media_index` print them on stderr. A store that is still
recording can close a chunk between the scan's probe and its clock build. That scan then
reports `clock_failed`, and the next one repairs it. The `source` of a `clock_failed`
finding can be a source that `--only` left out.

#### Add a set or a pattern to a declared source

No command edits a source. Remove it, declare it again, and scan with `--reassign`:

```bash
mosaic sources remove -m dataset.yaml --kind media --id single
mosaic sources add -m dataset.yaml --kind media --path /data/single \
    --camera-set 23200005,23200006
mosaic scan -m dataset.yaml --kind media --reassign
```

```python
for row in ds.read_media_index():
    print(repr(row["sequence"]), repr(row["camera"]))
# 'rec' '23200005'
```

`sources remove` keeps the rows, and `sources add` declares the source again. An
ordinary scan moves no indexed image store or video because a set or pattern was added
or removed, and reports `identity_kept`. A [table that is not
stored](#tables-that-are-not-stored) stays readable after such a scan. One case differs:
a store of a removed set whose entry or group came from tracks that are gone too is
renamed without a report. A folder that was never scanned takes a new pattern at once.

`--reassign` also measures every file again, and derives again the rows that a
`MediaIndexScope` assigned. Outputs do not hold the entry of a store that a scope
assigned, nor the entry or the camera of a plain video that a scope assigned, unless a
pattern names or misses the video. Such a row is derived again, its outputs stay where
they are, and nothing is printed. Assign it again with a `MediaIndexScope` to bring it
back.

`--only <source>` limits `--reassign` to one source. Scan all sources that feed one
entry together: `--reassign` with `--only` on one of them can put clips in the wrong
order without a message.

#### What outputs hold

A later join, an explicit camera and `--reassign` leave a row where it is when the
change would strand outputs of this dataset. With `--reassign`, outputs hold the entry
of a video that a pattern names, misses or named before it was removed. They also hold
the entry of a store that a scan indexed, when a set was declared or removed for its
serial. They do not hold a store, or a video that no pattern names, that a scan indexed
and that takes the name or the group of imported tracks: any scan renames it, and its
outputs stay under the old entry.

| Change | Held by |
| --- | --- |
| Another entry for such a video or store, with `--reassign` | every output of the entry: tracks, imported ones included, converted labels, feature runs, media variants, tracker runs, frame runs, frame predictions and frame selections |
| Another camera of an image store | frame runs, frame predictions and media variants of the old camera, tracker runs and tracks that name it, tracks of camera `""` while no other media of a named camera is in the entry, and an [arena layout](#arenas) of the old camera where the new one finds none |
| Another camera of a plain video, through a pattern or its removal, with `--reassign` | the same, and every track of camera `""` |

Imported tracks and converted labels never hold a camera, and neither do feature runs or
frame selections. Where imported tracks or labels keep an entry, a pattern or set can
give the entry their name instead.

A reassigning scan moves such videos of one new entry together. While outputs keep one
of them, it keeps all of them. It also leaves out a new video of that entry
(`file_left_out`), one of a source without a pattern included.

A linked dataset's outputs hold nothing and are not found under a new entry name, until
the entry has its old name again. To list the outputs of an entry, a scan with
`--reassign` needs the tracking kinds. The CLI registers them. In Python, call
`mosaic.tracking.register_ops()` first. Without it, the scan keeps the rows when a
tracking folder has files. A change of camera marks imported tracks that were timed from
the media, and features that read the media, as drifted, and the next run makes them
again under the same id.

To change the camera of one store alone, index it with a `MediaIndexScope` that states
the camera. The other parts of its serial take it too.

#### Tables that are not stored

A conversion [without a stored table](guides/tracking/import.md#convert-without-storing-the-tables)
records the media that it was measured with. Any change of an entry's cameras or media
makes such a table refuse to be read, with `the media of the entry changed since the
table was measured`, until it is converted again:

```bash
mosaic convert-tracks -m dataset.yaml
```

Such a change is a second store that joins, a scan with `--reassign` after a set is
declared or removed, a pattern that adds a camera, or a camera that a `MediaIndexScope`
states. Not every such change prints a finding: removing a set and scanning with
`--reassign` prints none.

#### A second camera for a tracked recording

When a second camera joins a recording that was tracked, the tracks name no camera. Do
these in order:

1. Index the second cameras of all recordings that the tracks variant covers, in the
   entries that have the tracks. A scan does this when both stores give one name, such as
   `camA/rec` and `camB/rec` of a declared set. A tracked `rec.<serial>` stays in the
   entry of its full name. Give the other stores of the recording that entry with one
   `MediaIndexScope(files=(...), group=..., sequence="rec.<serial>")`. A declared camera
   set can stay, and one scope over two or more other stores needs it. Ordinary scans
   keep the stores there and can report `identity_kept` for the first store while the set
   is declared. Do not follow that with `--reassign`, which takes the other stores out of
   the entry again. A store that already has outputs under another entry leaves them
   there when a scope moves it. If those outputs are tracks of the same variant,
   reconcile moves nothing of the variant and reports `identity_shift_recompute`. The
   tracks of the first store then stay without a camera too. Before you apply in step 2,
   drop the variant's tracks of each such old entry with
   `ds.drop_entries(scope=Scope(entries=[("<group>", "<old sequence>")]),
   run_id="<id>")`, which keeps the table files. After step 2, track the second camera,
   which is needed in any case.
2. Run `mosaic reconcile -m dataset.yaml`, read its report, then run it with `--apply`.
   Both come before `mosaic sweep-tracking` or `mosaic reindex`, which can remove the
   records that tell the camera.
3. Track again per camera what reconcile lists. Also run again, per camera, a tracker
   run that has no tracks and tracks without a variant id.
4. Make the tables from those tracks (`resample-tracks`, `assign-arenas`,
   `assign-identities`) again.

Tracking again before the last second camera is indexed keeps the old variant from
moving. A variant that moved stays usable. It reads `complete-but-drifted` until the
tracker runs again for its camera, which publishes the same tables again from the kept
output without tracking. Tracks of `infer-pose` and `infer-points` over a store are
always listed, because their records name a file that is not in the media index. See
[Tracks of several cameras that name
none](guides/pipelines/keep-organized.md#tracks-of-several-cameras-that-name-none).

A frame run without a camera keeps the first store unnamed, as does a frame prediction
or a media variant of camera `""`, and the scan reports `camera_unnamed`. Remove them,
then scan with `--reassign`. When a `MediaIndexScope` assigned any media of the entry,
do not scan with `--reassign`. Instead, index the first store with a `MediaIndexScope`
that states its serial as `camera`.

A file without a camera cannot join a store that outputs keep at `""`. Tracks keep it
there only while no named camera is in the entry. A scan leaves the file out
(`file_left_out`), and `write_media_index` refuses it.

### Camera clocks

A clock gives each recorded frame of a camera a time in seconds on a session time that
the cameras of an entry share. It relates the cameras by time, where a frame number does
not: the `frame` of a camera counts its recorded frames, and after a dropped frame it
differs from the counter of the device
([Several cameras](concepts/tracks.md#several-cameras)).

An imgstore is timed from the counters or frame times that it records, without a
declaration. For a plain video, declare how it is timed under `clock` of its media
source:

| `kind` | Time of a frame | Needs |
| --- | --- | --- |
| `frame_number` | its counter times the period of one count | a store, or `reader: frametimes_npy` |
| `frame_number_offset` | the same, after `frame_number_offset` of the camera is subtracted from its counter | a store, and `frame_number_offset` for every camera of a store |
| `timestamps` | the recorded time of the frame | a store, or `reader: frametimes_npy` |
| `rate_offset` | the frame's index over the video's frame rate, plus `offset_s` | `offset_s` for every camera of a plain video |

`offset_s` adds seconds to the time of a camera and is optional except as the table says.
`clock_id` names the device clock. Cameras of one `clock_id` share its time. The default
is one for all `frametimes.npy` cameras, one for all `rate_offset` cameras, and one for
all stores of one synchronization mode whose times are all epoch times or all relative
ones.

Cameras of one `clock_id` must therefore count their time from one zero. `timestamps`
keeps the recorded time of a store or a `frametimes.npy`. `frame_number` and
`frame_number_offset` count a store from the smallest counter of the stores on the
`clock_id`. A `frametimes.npy` video under `frame_number` and a `rate_offset` video count
from their first frame. A `clock_id` that holds a camera of a counter kind beside one of
`timestamps` is refused unless each of its cameras has an `offset_s`, also where the
`clock_id` is a default one, such as that of two sources of stores. A `rate_offset` camera
beside a camera of another kind has its `offset_s`, which is its start in the time of the
`clock_id`. A `frametimes.npy` video beside a store on its `clock_id` has one too, also
where both are of one kind: under `frame_number` it is the seconds from the smallest
counter of the stores to the video's first frame, and under `timestamps` it is what the
file's times lack, which is 0 for a file that holds the stores' own clock. Epoch times in
every file and store need none. A build notes two cameras that can be paired and have no
time in common.

A counter kind assumes that one trigger drives the cameras. The cameras of a counter kind
on one `clock_id` share the period of one count. Cameras whose counts last differently
long, such as two stores that count their own frames at 10 and 20 fps, are refused;
`kind: timestamps` times them by their recorded times. A lasting change of the delay or
clock of one host during a recording can also be refused this way. `kind: timestamps` is
meant for cameras that each count their own frames, and for a counter that stood still or
missed triggers: other cameras on one trigger pair worse by their recorded times. The check of two count rates needs a difference that adds up:
between two stores, at four or more counts that both hold, so two stores of nearly equal
rates whose times jitter strongly can pass it. A `frametimes.npy` video beside a store is
compared over both whole recordings, so one trigger that changes its rate is still
refused when one of the two stops early.

Two cameras that count their own frames at one rate cannot be told from their periods,
and a counter that stands still or misses triggers changes no period. A build therefore
compares the times that two stores recorded at the counts that both hold, over all of
them, over the first 31 and over the last 31. With epoch times it notes a difference of
more than 0.75 of a period from what the declared `offset_s` accounts for. Stores whose
times are not epoch times have no common zero, so only a change of more than 0.75 of a
period from the start to the end is noted. The note is the only sign: the clock is built,
and `mosaic clocks report` does not repeat it. Each end is the median of 31 counts, so a
counter fault with 15 or fewer shared counts after it moves neither end and can go
unnoted. Without epoch times, a fault with 15 or fewer shared counts before it goes
unnoted too, although it shifts every later pair, and so does any fault where the two
stores share 31 counts or fewer.

For a change from start to end, `kind: timestamps` is right if each camera counts its own
frames, and needs the `offset_s` between the zeros of stores without epoch times.
`frame_number_offset` is right if one trigger drives the cameras and their counters
started differently. A slow steady change points to drifting clocks, and a sudden one to
a counter that stood still or missed triggers. `frame_number_offset` does not repair such
a counter. `kind: timestamps` does, where the recorded times of the two stores, with the
`offset_s` between their zeros, agree to well within half a period. The clocks of two
hosts that drift give the note too, while the pairs are right. An `offset_s` that was
right for `frame_number` is not right for the new kind: remove it with
`frame_number_offset`, and with `timestamps` keep only what the recorded times of the two
stores lack.

The maps `offset_s` and `frame_number_offset` are keyed by camera name, which for a Motif
store is its serial. Quote a serial in `dataset.yaml` to keep it text. A camera
without a name has the key `""`. A build notes a key of `offset_s` that names no camera of
the dataset, and a video whose source declares `frame_number` or `timestamps` without a
`reader`.

A store is always timed from the counters or frame times that it records. Without a
declaration a store of synchronization mode `framenumber` has the kind `frame_number`,
and every other store `timestamps`. A declared `kind` other than `rate_offset` replaces
that kind, also when it is declared with a `reader` for videos of the same source.
`clock_id` and the camera's `offset_s` apply to stores too. The build notes a
`rate_offset` or a `reader` declared for a store. To keep the kind that each store
records, give the videos a separate source.

#### Declare a clock

For a source that is declared already, add `clock` to its entry in `dataset.yaml` and run
`mosaic clocks build`.

`sources add --clock` takes a JSON file with the fields of `clock`. For videos under
`/data/arena-videos/<trial>/<camera>/0.mp4`, recorded on one hardware trigger, with a
`frametimes.npy` beside each camera's videos, write `trigger.json`:

```json
{"kind": "frame_number", "reader": "frametimes_npy"}
```

```bash
mosaic sources add -m dataset.yaml --kind media --id videos --path /data/arena-videos \
    --entry-pattern '^(?P<sequence>[^/]+)/(?P<camera>[^/]+)/[^/]+\.mp4$' \
    --clock trigger.json
mosaic scan -m dataset.yaml
# clocks: 1 built, 0 unchanged, 0 dropped, 0 undeclared, 0 failed
```

The source in `dataset.yaml` then has:

```yaml
      clock:
        kind: frame_number
        reader: frametimes_npy
```

`reader: frametimes_npy` reads a `frametimes.npy` of two rows: a whole, increasing number
per frame, and the time of the frame in seconds. All videos of one camera are in one
folder with one such file, which has one column per frame. A video of a variable frame
rate is refused, because its transcode resamples the frames that the file times.

Choose the `kind` by what drove the cameras:

- `frame_number` for cameras on one trigger. The counter of each camera is taken from
  the intervals between its times. A slow drift between the files therefore does not move
  a frame.
- `timestamps` for cameras whose clocks are synchronized. Cameras of one `clock_id` and
  period whose times drift more than a quarter of a period apart are refused, and the
  message names `kind: frame_number`. Cameras of different periods are not checked for
  drift, and a note says so.

```yaml
      clock:
        kind: timestamps
        reader: frametimes_npy
        clock_id: host
```

A camera that missed the first trigger cannot be seen from its times. The report shows it
as a `last counter` below that of the other cameras, if all cameras stopped together.
Correct it with an `offset_s` of one period for the late camera:

```yaml
      clock:
        kind: frame_number
        reader: frametimes_npy
        offset_s:
          side: 0.1
```

Where the counters of the stores started at different values, give for each camera the
counter at one common moment:

```yaml
      clock:
        kind: frame_number_offset
        frame_number_offset:
          "30000001": 1000
          "30000002": 4000
```

Nothing is subtracted from the counter of a `frame_number` store on the same `clock_id`,
such as one of another source that declares nothing. A build notes such cameras.

For videos without recorded times, `rate_offset` states when each camera started:

```yaml
      clock:
        kind: rate_offset
        offset_s:
          left: 0.0
          right: 0.25
```

Cameras of two clocks are placed on one session time only when each of them has an
`offset_s`. A video beside a store that is timed by `timestamps` with epoch times then
needs its start in epoch seconds. Beside a store that is timed by a counter, its
`offset_s` is in seconds since the smallest counter of the stores on that `clock_id`.

#### Build and report

A media scan builds the clocks of the entries of two or more cameras that it indexed or
changed. `mosaic clocks build` builds them again, and also those of an entry of one
camera that you name with `--entry` or `--group`:

```bash
mosaic clocks build -m dataset.yaml
mosaic clocks build -m dataset.yaml --entry trial01
mosaic clocks report -m dataset.yaml --entry trial01
```

`ds.build_clocks()` does the same in Python. An entry is built whole or not at all. The
build exits 1 when an entry fails, or when none of the cameras of a named entry
has a clock source. Such cameras are listed as `undeclared`. An entry that fails loses
its former clocks, except when a file or a source could not be read.

The `clocks` root needs a directory of its own. While another root is that directory, no
clock is built or read, and a media scan reports `clock_failed`. In a directory of its
own, a build changes only its own files. It deletes or replaces a parquet file that a
clock row names, or that has the columns of a payload. An entry whose payload would
replace any other file fails, and the message names the file. An `index.csv` without the
columns of a clocks index is kept too, and `make_portable` and `rewrite_index_paths` leave
it as it is.

The report reads the clocks and writes nothing:

```
'trial01'
  camera 'side'  frame_number, measured, clock_id frametimes_npy, period 0.1 s, 39 frames, 1 hole (longest 0.2 s), last counter 39
  camera 'top'  frame_number, measured, clock_id frametimes_npy, period 0.1 s, 40 frames, 0 holes, last counter 39
  pair 'side' 'top'  39 paired, 0 and 1 unpaired at 0.05 s, offsets median 0 s, 99th percentile 0 s
```

Two frames pair when each is the nearest to the other and they are no farther apart than
the tolerance, half the smaller period unless `--tolerance-s` sets it. Two cameras half a
period apart pair only their first frames. Near half a period, the jitter of the times
can leave about a third of the frames unpaired. The counts of the report show both.

A clock is refused, with the reason `clock_missing`, once its media, its declaration, its
first frame, its payload or the version of mosaic's clock rules changed. Run `mosaic
clocks build` for the entry. The reason also refuses a camera that the entry does not
have, as after a rename. No build adds that camera: track it again under its present name,
and name that in `views`, or leave it out of `views`. A feature that reads the clocks does
not notice a changed `frametimes.npy`. `mosaic clocks report`, a build and a media scan of
an entry of several cameras notice it. Build again after you replace one. A derivative
that keeps the video's frame count and rate leaves the clock current. One that does not
keep them needs a build after the transcode for a `rate_offset` clock, and a
`frametimes_npy` clock of that video is refused, because the file does not time the
derivative's frames. A video of a variable frame rate has no `rate_offset` clock until a
build that follows `mosaic run -m dataset.yaml --kind transcode --entries <entry>`.

#### JSON

`mosaic clocks build --json` prints what the build did. `mosaic scan --json` puts the same
object under `clocks`.

```json
{
  "built": [{"group": "", "sequence": "trial01"}],
  "unchanged": [],
  "dropped": [],
  "undeclared": [],
  "failed": [],
  "notes": [],
  "unused_declarations": []
}
```

Each item of `undeclared` has `group`, `sequence` and `cameras`, and each item of `notes`
has `group`, `sequence` and `message`. `unused_declarations` lists the ids of sources
with a `clock`: each of them indexes a camera of the entries looked at, and nothing of its
`clock` applied to any of these cameras. A store takes the declared `kind` other than
`rate_offset`, the `clock_id` and its `offset_s`. A video takes a `clock` that is
`rate_offset` or names a `reader`.

The `camera` and `source` of a failed entry can be `null`. Here a `frame_number_offset` map omits a camera:

```json
{
  "group": "",
  "sequence": "bout1",
  "camera": "30000002",
  "source": "stores",
  "message": "camera '30000002' of the media source 'stores': the declared frame_number_offset omits this camera (serial '30000002'). The entry's cameras are '30000001', '30000002'. Add the key \"30000002\", 0 included."
}
```

`mosaic clocks report --json` prints:

```json
{
  "entries": [
    {
      "group": "",
      "sequence": "trial01",
      "refusal": null,
      "cameras": [
        {"camera": "side", "kind": "frame_number", "provenance": "measured",
         "clock_id": "frametimes_npy", "period_s": 0.10000000000000002,
         "n_frames": 39, "n_gaps": 1, "max_gap_s": 0.2, "residual_s": null,
         "last_counter": 39},
        {"camera": "top", "kind": "frame_number", "provenance": "measured",
         "clock_id": "frametimes_npy", "period_s": 0.10000000000000002,
         "n_frames": 40, "n_gaps": 0, "max_gap_s": 0.0, "residual_s": null,
         "last_counter": 39}
      ],
      "without_clock": [],
      "pairs": [
        {"camera_a": "side", "camera_b": "top", "tolerance_s": 0.05000000000000001,
         "paired": 39, "unpaired_a": 0, "unpaired_b": 1, "median_offset_s": 0.0,
         "p99_offset_s": 0.0, "drift": null}
      ],
      "notes": []
    }
  ]
}
```

`refusal` is `null`, or the `reason` and `message` that refuse the entry's clocks.
`without_clock` lists the cameras without a clock in the report. The counts of a pair are
`null` when the two cameras are not placed on one session time. `drift` is `"checked"` or
`"not_checked"` for two `timestamps` cameras of one `clock_id` that `frametimes.npy` times,
else `null`.

## Entry names

Each sequence is an **entry**, named by a `group` and a `sequence`, and `group` may be
empty ([why](concepts/datasets.md#groups-are-an-optional-namespace)). An entry is a
recording of its own, unless its group divides one recording into sequences
([Divide a recording](#divide-a-recording)). Neither name may contain `/`, `\` or a
NUL character, because each has to work as a single directory name, and mosaic raises
`ValueError` rather than write one into an index. Join the levels of a hierarchy with
`__` instead, which `parse_hierarchy` splits back into named levels:

```python
from mosaic.core.helpers import parse_hierarchy

parse_hierarchy("day1__arena2", "trial07", ["day", "arena", "trial"])
# {'day': 'day1', 'arena': 'arena2', 'trial': 'trial07'}
```

An entry is stored under the key `<group>__<sequence>`, or `<sequence>` when the group
is empty, so `("", "day1__0900")` and `("day1", "0900")` would share one. mosaic
refuses to write an entry whose key another entry already has.

## Divide a recording

A recording split into several clips is one entry, whose frames are numbered across
its clips. Divide a recording only when you need its parts as separate sequences, such
as the hours of a day-long recording, and still want windowed features to read across
the boundaries between them
([why both are needed](concepts/features.md#reading-across-a-sequence-boundary)). The
recording is then a **continuous group**: the group is the recording's name, and each
part is one of its sequences. Every other group is a namespace, in which each entry is
one recording.

### Divide an imgstore when you scan it

A media source with a `division` divides each imgstore it finds into sequences of
whole chunks:

```python
from mosaic.core.manifest import MediaDivision, MediaScanSource

ds.add_scan_source(MediaScanSource(
    id="motif",
    path="/Volumes/motif/23036146",
    division=MediaDivision(frames=60000),
))
ds.scan_media()
```

```bash
mosaic sources add -m dataset.yaml --kind media --path /Volumes/motif/23036146 \
    --divide-frames 60000
mosaic scan -m dataset.yaml
```

- **The rule.** `frames` is a whole multiple of the store's `chunksize`. A store of
  10000-frame chunks divides every 60000 frames, and a scan refuses 65000. An hour is
  not a rule: at 20 fps it is 72000 frames, which is not a multiple of 10000. Chunk
  ids alone decide which frames a sequence contains.
- **The recording and its sequences.** By store (the default), each store is a
  recording named `<camera_serial>_<directory name>`, or the directory name when the
  store does not record a serial. With `--recording-by camera` (`identity="camera"`)
  every store of one camera serial is one recording, named by the serial, its stores in
  start order on one frame axis. `--recording-name` (`name=`) names the recording
  instead. A sequence is named by the UTC time of its first frame, `YYYYMMDDTHHMMSSZ`,
  from the store's `created_utc` or its frame times. A name, once written, is kept.
- **Partial sequences.** Only closed chunks count. A store whose last chunk is short
  has ended, and its last sequence is written. A store whose last chunk is full may
  still be recording, and its last, partial sequence waits until it closes. The scan
  lists it on stderr, and under `held_back` with `--json`.
  `mosaic scan --include-partial` (`scan_media(include_partial=True)`) writes it. A
  rescan measures each store again, keeps every sequence written before, and adds the
  sequences that have closed since. A chunk's index is written when the chunk closes.
- **Gaps.** A step between frames wider than ten frame intervals ends a sequence early,
  and the next starts after it. A store boundary ends a sequence too. The sequence
  before a gap or a boundary is not the neighbor of the one after it.
- **Camera sets.** A source that divides refuses a scan that finds a store of a declared
  [camera set](#several-cameras), so the stores of a set need a source of their own, in a
  folder that the dividing source does not take.
- **Refusals.** A scan refuses, before it writes anything: a rule that is not whole
  chunks, a store with a sync uuid or of a declared camera set, a store whose identity
  `write_media_index` assigned (scan with `--reassign` to divide it), a name another
  recording or an empty-group sequence has, and a group declared by hand with other
  sequences. A division whose chunk lacks an index is refused alone, and a store with
  a short interior chunk or a gap inside a chunk is refused whole. Each is listed under
  `refused` with its reason.
- **Dividing again.** A changed rule or name, a sequence that no longer reproduces, and
  the first division of a store indexed whole each divide the recording again, which is
  refused while the entries it replaces have outputs (tracks, labels, features, media
  variants and tracking runs). A store indexed whole replaces only its own entry, also
  when the other stores of its camera are divided. The refusal lists the outputs.
  Without outputs, `mosaic scan` and `write_media_index` divide the recording again and
  say so on stderr.
- **Undividing.** Indexing a divided store whole also divides its recording again: a
  scan without a division, a source whose division was removed, `--reassign` over the
  divisions a `write_media_index` scope assigned, and a scope without a division. It is
  refused while the entries of the divisions it replaces have outputs. Once it is
  written, a recording without a divided store left leaves `continuous_groups`.

Each sequence reads only its chunks, and its `first_frame` on the recording's frame axis
is the first frame of its chunks. A tracker, an `infer-*` op and a converter number a
sequence's table from its first frame on the recording's axis. Its `time` continues the
sequence before it at that sequence's frame rate, and after a gap or a store boundary
starts at the time the store's clock gives, which counts the gap. A sequence whose
neighbor before it is refused also starts at the clock's time. A table written then
keeps that time once the neighbor is written, which differs from the continued time
by the clock's drift, from microseconds to milliseconds, and the table does not read
as out of date. A converter reads the sequence's frames, numbered from 0, and a table
numbered on the recording's axis already is refused. The scan declares the recording continuous. `set_continuous_groups` refuses
to leave it out.

### Declare a recording divided by hand

1. **Number frames across the whole recording** when you convert. Each sequence starts
   at the sum of the frame counts of the files before it. The second half-hour of a
   30 fps recording starts at frame 54000. No built-in converter applies such an offset,
   and [your own converter](guides/tracking/write-a-converter.md) has to.
   Sequences that each restart at frame 0 cannot form a continuous group.
2. **Declare the group** once its sequences are indexed. Its name must not be empty,
   contain `__` or `:`, or be the name of a sequence in the empty group. The list
   replaces any earlier one, and is saved as `continuous_groups:` in `dataset.yaml`:

    ```python
    ds.set_continuous_groups(["rec1"])
    ```

3. **Measure the frame extents** if the tracks were converted before mosaic recorded
   them. Their extent reads blank, and a blank extent is refused:

    ```python
    ds.measure_frame_extents()
    ```

    ```bash
    mosaic measure-tracks -m dataset.yaml --apply
    ```

    The same command also fills `pair_frames` and `ids_per_frame` for each tracks table
    that lacks them: the ordered pairs of animals summed over the frames, and the mean
    number of animals present per frame. They are reported by `mosaic pipeline input-size`
    and recorded in a run's log, and do not affect a run's identity. A table with no `id`
    column records `none` and is not read again. `ds.measure_pair_frames()` does the same
    in Python. Without `--apply`, the command reports what it would measure.

    It also records each table's `table_digest`, a digest of the table's column names,
    Arrow types and values, for each row that lacks one. A feature compares it beside the
    table's source composition, so a table written again with other values recomputes the
    features that read it. This decodes every column of every such table, and takes
    longer than the other measurements together. A row written by an earlier mosaic
    records none and shows no change until it does. `ds.measure_table_digests()` does the
    same in Python.

Index each sequence's media under the group, one entry per sequence. A sequence reads
its own media, and starts at the summed frame counts of the sequences before it in a
natural sort on their names. Name the sequences so that they sort in recording order. A
tracks table that numbers them in another order cannot be drawn or cropped. A sequence
without media cannot be drawn, cropped or tracked, and neither can a sequence after it.
Every sequence of the group must also be recorded at one frame rate. When a sequence's
media changes length, the tracker tables of the sequences after it read as out of date,
and the next tracker run renumbers them.

### Overlap

A feature run with `overlap_frames` reads across the boundaries of a continuous group.
A division of a store reads only across a boundary whose frames continue. A gap, a
store boundary or a refused division ends the overlap. Sequences outside a continuous
group read only their frames, and the run prints one note to stderr counting them.

## Camera calibrations

A camera calibration says, for each camera of a rig, how it maps the world into its
image and where it stands. Tools such as [Anipose](https://anipose.readthedocs.io/)
measure it from videos of a calibration board. Mosaic imports their file and stores one
calibration for each recording. No step reads a stored calibration yet.

This is not the scale of a video in centimeters per pixel, which
[`set_media_calibration`](guides/media/prepare-media.md#calibrate-for-physical-units)
records for `scale-to-cm`. Setting one does not change the other.

A recording here has three cameras, `left`, `right` and `top`, in the
[media index](#several-cameras). `session1` is its name, as `mosaic describe --json` lists
it under `recordings`. Check the import first with `--dry-run`, then store it and look at
it:

```bash
mosaic calibration set calibration.toml -m dataset.yaml --format anipose \
    -r session1 --meters-per-unit 0.001 --axes x,z,-y --dry-run
mosaic calibration set calibration.toml -m dataset.yaml --format anipose \
    -r session1 --meters-per-unit 0.001 --axes x,z,-y
mosaic calibration show -m dataset.yaml
mosaic calibration show -m dataset.yaml -r session1
```

`set` prints where each camera stands, in meters, and the files that it writes. Compare
the positions with your setup. The distance between two cameras must be the one that you
measure. A camera that hangs higher must have a larger third number. A wrong unit shows
in the distances, and a wrong up axis in the third numbers. `show` lists
every stored camera. With `-r` it shows one recording. Both commands take `--json`, which
gives each camera file as `camera`, `path`, `image_size`, `image_size_source` and
`digest`. `set --dry-run` prints the digest that `show` prints after the write.

The same in Python:

```python
from mosaic.core.cameras import WorldTransform, read_calibration, to_world
from mosaic.core.dataset import open_dataset
from mosaic.core.recording import RecordingKey

ds = open_dataset("dataset.yaml")
system = read_calibration("calibration.toml", "anipose")
system = to_world(
    system, WorldTransform.from_axes(("x", "z", "-y"), meters_per_unit=0.001)
)
ds.set_calibration(system, [RecordingKey("", "session1")])

cameras = ds.calibration("", "session1")   # None without a calibration
print(sorted(cameras.cameras))
# ['left', 'right', 'top']
for stored in ds.calibrations():
    print(stored.sequence, stored.camera, stored.image_size)
```

An undivided recording is `RecordingKey(group, sequence)`, and a
[divided one](#divide-a-recording) is `RecordingKey(group, "")`.

### What can be stored

- **Format.** `--format anipose` or `--format esk`, one file at a time.
- **Camera names** as in the media index. Where the file names them differently,
  `--camera FILE_NAME=MEDIA_NAME` renames one, and `--skip NAME` leaves one out. Both
  repeat and take the name in the file. `NAME=` gives the camera without a name. In
  Python, `rename_cameras(system, {"cam_a": "left"}, skip=["cam_c"])` of
  `mosaic.core.cameras` does both.
- **Static cameras.** A camera of an ESK file without one fixed pose is left out, and the
  output names it. It needs no `--skip`. In a system that you build in Python,
  `set_calibration` refuses a moving camera.
- **Indexed videos.** Every calibrated camera needs videos in the recording, all of one
  size. Where the file states an image size, it must be that of the videos, because a
  resized or cropped video needs another calibration. A file without sizes, as ESK files
  are, takes them from the videos, and `set` says `from the media`. A media camera that
  the file lacks is listed and does not stop the import.

```bash
mosaic calibration set calibration_lettered.toml -m dataset.yaml --format anipose \
    -r session2 --camera cam_a=left --camera cam_b=right --skip cam_c \
    --meters-per-unit 0.001 --axes x,z,-y
```

### The world frame

A calibration is stored in meters, right-handed, with +Z up. No file states its unit or
which way is up. You state both, in one of three ways. The file's frame decides which
one is right:

- **`--axes`**, only when the file's axes are parallel to the vertical and to the arena.
  An example is a frame set on a calibration board that lay flat and square to the arena.
- **`--world-points`** otherwise. Take points whose positions the calibration tool gave in
  the file's frame, and measure the same points in the arena.
- **`--up`**, when you know only which way is vertical. The directions of world X and Y
  are then arbitrary.

A file can be in the frame of one of its cameras. Unless that camera is square to the
vertical and to the arena, `--axes` then stores a tilted world, and the image-point check
accepts it.

| Way | Input | Result |
| --- | --- | --- |
| `--axes x,z,-y` | the file axes that become world X, Y and Z, with `--meters-per-unit` | the axes |
| `--up 0,-1,0` | the up direction in the file's frame, with `--meters-per-unit` | up only. The heading of world X and Y is arbitrary |
| `--world-points points.csv` | three or more points in both frames that do not lie on one line | the unit, the axes and the origin |

`--meters-per-unit` is the length of one file unit: 0.001 for millimeters. Anipose files
usually use the unit of the calibration board, and ESK files usually meters.

`--origin X,Y,Z`, with `--axes` or `--up`, is the position of the file's origin in world
meters. Without it the file's origin is the world's origin.

`--world-points` takes a CSV with the columns `X`, `Y`, `Z` in the file's frame and
`X_world`, `Y_world`, `Z_world` in meters:

```
point,X,Y,Z,X_world,Y_world,Z_world
c0,0,0,0,0.0,0.0,0.0
c1,200,-50,0,0.2,0.0,0.05
c2,0,-100,200,0.0,0.2,0.1
c3,-200,0,-100,-0.2,-0.1,0.0
```

The output gives the residual of each point pair. Points that lie in one plane cannot
tell a rotation from a mirror image, and the output then says that the handedness was
not checked. In Python the three ways are `WorldTransform.from_axes`, `from_up` and
`from_points` of `mosaic.core.cameras`.

Without points whose positions the calibration tool gave, use the cameras as the points.
Run `set` with `--dry-run --axes x,y,z --meters-per-unit 1`: it then prints the position
of each camera in the file's units, although it labels them `m`. Measure where at least
three of the cameras, not on one line, stand in the arena, right-handed with +Z up, and
give both positions of each as `--world-points`. The result is as accurate as your
measurement. With three cameras the handedness is not checked.

### Check the calibration with image points

A file that was read wrongly can still look right. Mark a few points by hand in your
videos, and give their pixels with `--check-points`:

```bash
mosaic calibration set calibration.toml -m dataset.yaml --format anipose \
    -r session1 --world-points points.csv --check-points check.csv
```

The CSV has the columns `point`, `camera`, `x` and `y`, one row per point and camera.
`X`, `Y` and `Z` are optional and give the position of a point in the file's frame:

```
point,camera,x,y,X,Y,Z
p0,left,319.5,239.5,0,0,0
p0,right,319.5,239.5,0,0,0
p1,left,358.6,184.6,200,-50,0
```

- Name the cameras as in the media index, after `--camera`. A blank `camera` is the
  camera without a name. A blank `point` is refused. Rows of a camera that was skipped
  are left out and counted.
- A camera is checked from at least four points. The output names each camera that has
  fewer as unchecked. Without `X`, `Y`, `Z` a point counts only when three cameras have
  it.
- A camera whose median error is above 5 px is refused. The calibration is then not
  stored.
- The check cannot find a wrong unit or up axis, because the image points say nothing
  about either. [Compare the camera positions](#camera-calibrations) with your setup.

The check is optional. Without it the output reads `No check was made`, and
`--json` has `"check_points": null`. A camera with too few points has `null` in
`check_median_px`. In Python, call `check_calibration(system, points)` of
`mosaic.core.cameras` with a pandas table of these columns, before `set_calibration`.

**Both CSV files** are UTF-8 with a header row. Other columns and blank rows are ignored.
A row with more or fewer cells than the header is refused, except that the check points
may leave out trailing `X`, `Y`, `Z` all together. Names are text, so `0012` and `NA` are
names.

### Calibrating again

A second `set` for a recording replaces its whole rig. The output lists the cameras
replaced, and the cameras removed because the new file lacks them. `-r` repeats to give
several recordings the same calibration. Every check runs on all of them before anything
is written. `--dry-run` shows the result without writing.

### Sequences with a calibration of their own

A divided recording takes one calibration under its group name, and every sequence uses
it:

```bash
mosaic calibration set calibration.toml -m dataset.yaml --format anipose \
    -r night --meters-per-unit 0.001 --axes x,z,-y
```

It needs one video size for each camera over all sequences. Where the sizes differ, the
import is refused and names the sequences of each size. Calibrate each sequence from
Python instead, because `-r` names whole recordings:

```python
ds.set_calibration(system, [RecordingKey("night", "h01")])
```

A calibration stored for one sequence takes precedence there, also over a later import
for the whole recording. So does one stored before you
[declared the group divided](#declare-a-recording-divided-by-hand). `set` and
`show -r night` list these sequences. A later import does not change them.

A sequence reads its own cameras, plus those of the recording's calibration that its
videos have. All of them must come from one calibration, or `ds.calibration` raises
`CalibrationMismatch`. A sequence without videos, such as one with imported tracks only,
reads the recording's calibration.

### Stored files

`cameras/` contains one JSON file per recording and camera, and `cameras/index.csv`
records the digest of each. Do not edit them: a file that changed in any byte,
reformatted ones included, is refused. `set` again to repair it.

While another root, such as `media_raw`, names the directory of the `cameras` root,
calibrations are refused until `Dataset.set_root("cameras", ...)` gives it a directory of
its own and `Dataset.save()` records it.

A cut-off `set` can leave index rows whose files are missing or old. Reads then say
`Set the calibration again`, and the same command repairs it.

A scan that finds a stored camera gone from its recording reports
[`calibration_unmatched`](#what-a-scan-reports) and leaves the files as they are. `show`
marks such a camera `[not in the media index]`. Set the calibration again under the
present names, or remove it. The report reads only the committed version of the media
and cameras indexes, and without a stored calibration it does not read the media index.
On a network share where one of them does not match its record, the scan prints that the
calibrations were not compared, after a wait of up to a minute per index.

### Remove a calibration

A stored file is named `<recording>.<camera>.calibration.json`, or
`<recording>.calibration.json` for a camera without a name. `<recording>` is the group of
a divided recording, such as `night`. For one entry it is `<group>__<sequence>`, or the
sequence alone without a group. So `night.left.calibration.json` belongs to the recording
`night`, and `night__h01.left.calibration.json` to its sequence `h01` alone. A character
such as a space is percent-encoded, as in `day%201`.

1. Run `mosaic calibration show -m dataset.yaml`. Success means that no stored file is
   missing. If it fails because the calibration that you want to remove is damaged, step
   3 alone shows whether another file is missing.
2. List the files of the recording:

   ```bash
   mosaic calibration show -m dataset.yaml -r night
   ```

   Move the `.calibration.json` files of its cameras from `cameras/` to a folder outside
   it. The list shows the files of a sequence with a calibration of its own under
   `Sequences with a calibration of their own`. Move those only to remove the
   calibration of that sequence too. Leave the `.lock` files. If `show -r` fails on a
   damaged file, find the files by their names.
3. Count the rows to be dropped:

   ```bash
   mosaic reindex -m dataset.yaml --root cameras
   ```

   Go on only if the count equals the number of `.calibration.json` files that you moved.
   Otherwise stop, and move the files back. A higher count means that another file listed
   in the index is also missing, and step 4 drops its row.
4. Drop the rows:

   ```bash
   mosaic reindex -m dataset.yaml --root cameras --apply
   ```

Until step 4, moving the files back undoes the removal. After step 4 you can delete them.

After the removal of a sequence's calibration, the sequence reads that of its recording.

`mosaic reindex --apply` without `--root` and `mosaic reconcile --apply` also drop a
calibration row whose file is missing, and report the count. Nothing warns afterwards. If
all files of a sequence's own calibration were missing, the sequence reads the
recording's calibration, or none. If only some were missing, the rest is refused as
incomplete.

## Arenas

An arena is one tank of a camera's view. When each tank holds one animal, name the
tanks once per recording, and pair animals only within one tank. Declare a layout as
rectangles in the source video's pixels. Rectangles are half-open (`x0 <= x < x1`), lie
inside the frame and do not overlap. Arena names are entry-name tokens: no `/`, `__` or
`:`.

```python
from mosaic.core.arenas import ArenaLayout, Rect

ys = [0, 170, 346, 524, 702, 878, 1068]
strip = {  # each left tank shows a reflection of its neighbor at x 95 to 105
    f"A{row}": [Rect(x0=95, y0=y0, x1=105, y1=y1)]
    for row, (y0, y1) in enumerate(zip(ys, ys[1:]), start=1)
}
layout = ArenaLayout.grid(xs=[0, 506, 1012], ys=ys, exclude=strip)
ds.set_arena_layout(layout, group="23036146_20210219_112253")  # a divided recording
ds.set_arena_layout(layout, group="", sequence="pilot", camera="top")
```

```bash
mosaic arenas set -m dataset.yaml -r 23036146_20210219_112253 \
    --xs 0,506,1012 --ys 0,170,346,524,702,878,1068 --exclude-x 95,105
mosaic arenas show -m dataset.yaml
```

**One layout for many recordings.** `--tag NAME=VALUE`, in place of `-r`, declares the
layout for each recording that an entry with the [sequence tag](#sequence-tags) belongs
to in the latest revision of the tags, one key per recording:

```bash
mosaic arenas set -m dataset.yaml --tag setup=A \
    --xs 0,506,1012 --ys 0,170,346,524,702,878,1068
```

`--tag` repeats and `--tag NAME` names a `label`, with the grammar of
[`mosaic pipeline plan --tag`](guides/pipelines/run-and-see-what-ran.md#scoping). A
value is read by its tag's type, so `03` selects the number 3 of an `int` tag and only
the text `03` of a `categorical` tag. `--camera` sets the camera of every recording. A
divided recording that the tags select only in part is refused, naming the recording and
the values its sequences have, because the layout would also apply to the sequences left
out. Every recording is checked before any layout is written. A recording keeps its
layout when the tag is edited. Run the command again to declare the layouts of the
recordings that the new tags select. In MCP, `manage_dataset` `set_arenas` takes
`sequence_tags` in place of `recording`.

`--exclude-x x0,x1` excludes a vertical strip from every grid arena it crosses, and
`--exclude-y y0,y1` a horizontal one. Both repeat, and a strip whose lower edge is not
first or that crosses no arena is refused. Any other exclusion is declared in a layout
file, `mosaic arenas set --layout layout.json`, which holds an `ArenaLayout` as
JSON.

The grid names columns by letter and rows by number (`A1` to `A6`, `B1` to `B6`), each
arena with capacity 1. A divided recording takes one layout for all its sequences,
named by its group with an empty sequence. An undivided recording is named by its
entry. A layout for one camera takes precedence over a layout for every camera. Setting
a layout again replaces it.

The layouts are stored in `arenas/`, one JSON file per recording and camera, and
`arenas/index.csv` records each file's digest. A file edited by hand is refused when it
is read. Set it again instead.

**The layout's fields.** A layout file holds an `ArenaLayout` as JSON, and
`manage_dataset`'s `arena_layout` holds the same object, which the server validates:

- `space`: `"image_px"`, the only value, and `width` and `height`, the frame.
- `arenas`, each with `name`, `region` (`{x0, y0, x1, y1}`, half-open source pixels),
  `exclude` (rectangles inside the region whose rows are dropped), `capacity`,
  `boundary` and `rois`. The last two are below.

**A circular arena.** An arena may carry a `boundary`, its wall as drawn: a circle
`{"kind": "circle", "cx": 320, "cy": 240, "r": 200}` or a polygon
`{"kind": "polygon", "vertices": [[x, y], ...]}`, in source pixels. `kind` is always
written. The `region` stays the rectangle that holds the arena, and the boundary must
lie inside it once clipped to the frame. An arena without a boundary is bounded by its
region. `--circle CX,CY,R` declares one circular arena, whose region is the circle's
bounding box, and `--capacity` applies to it. `--circle` clips the box only at
`x, y >= 0` and takes the frame from the box. `ArenaLayout.single(..., width=, height=)`
clips to a frame you give, so use it for a circle that reaches past the camera's right or
bottom edge.

```bash
mosaic arenas set -m dataset.yaml -r flies01 --circle 320,240,200
```

```python
from mosaic.core.arenas import ArenaLayout
from mosaic.core.regions import CircleShape

layout = ArenaLayout.single(CircleShape(cx=320, cy=240, r=200), width=640, height=480)
```

**Regions of interest.** An arena may also carry named `rois`: a feeder, a nest, the
wall's outer ring. Each is a `Roi` of a `name`, a `shape`, a `placement` and an
`anchor`. A name is lowercase letters, digits and `_`, starts with a letter, and is at
most 32 characters. `none` is reserved, because `roi-occupancy` writes it for a position
inside no region. A shape is a `circle` (`cx`, `cy`, `r`), a `ring` (`cx`, `cy`,
`r_inner`, `r_outer`), a `rect` (`x0`, `y0`, `x1`, `y1`) or a `polygon` (`vertices`),
with `kind` written and float coordinates.

- `placement: "absolute"` (the default) takes the shape in source pixels, and the
  `anchor` stays `center`.
- `placement: "arena"` takes the coordinates as offsets from an `anchor` of the arena's
  boundary, so one definition fits every arena, wherever it sits in the frame. An `x`
  offset is a fraction of the boundary's half-width, a `y` offset of its half-height, and
  a radius of half its shorter side. For a circular boundary every unit is its radius.
  `center` is the boundary's center (a polygon's area centroid), and `top`, `bottom`,
  `left`, `right`, `top_left`, `top_right`, `bottom_left` and `bottom_right` are points
  of its bounding box. The `y` axis grows downward.

Four relative regions:

- `middle`, the disc of half the arena's radius, in a circular arena.
- `wall`, the outer fifth of a circular arena, where a wall-following animal walks.
- `nest`, the corner fifth of each side, in a rectangular arena.
- `inner`, the inscribed circle of a rectangular arena.

```json
[
  {"name": "middle", "placement": "arena", "shape": {"kind": "circle", "cx": 0, "cy": 0, "r": 0.5}},
  {"name": "wall", "placement": "arena", "shape": {"kind": "ring", "cx": 0, "cy": 0, "r_inner": 0.8, "r_outer": 1.0}},
  {"name": "nest", "placement": "arena", "anchor": "top_left", "shape": {"kind": "rect", "x0": 0, "y0": 0, "x1": 0.4, "y1": 0.4}},
  {"name": "inner", "placement": "arena", "shape": {"kind": "circle", "cx": 0, "cy": 0, "r": 1.0}}
]
```

`--rois FILE`, a JSON list of `Roi`, gives every arena of a grid or a circle those
regions, and `ArenaLayout.grid` and `ArenaLayout.single` take them as `rois`. A layout
file names its own, so `--layout` refuses `--rois`. `mosaic arenas show` prints each
arena's boundary kind and region names, and `--json` the whole layout. A layout that
fails validation is refused with the validator's message. A layout with a boundary or
regions is stored under a new digest, and a toolkit without arena boundaries refuses
the file.

**Time in a region.** The `roi-occupancy` feature reads the regions and writes, per row,
whether the animal is in each (`in_<name>`), its signed distance to each edge
(`dist_<name>`) and the first region that holds it (`roi`): see [Time in
regions](guides/analysis/features.md#time-in-regions). Every coordinate is in source
pixels, and so is every distance. The feature refuses a table that `scale-to-cm` or
`scale-to-bl` made. Read the pixel tracks, then scale the distances with `scale-to-cm`
and `columns=["dist_nest"]`. A chain that passes through `scale-to-cm` or `scale-to-bl`
in `convert` mode further upstream, such as `scale-to-cm`, then `trajectory-smooth`,
then `roi-occupancy`, is refused too, as a space mismatch, when the conversion run
recorded its output space. A chain stored by an earlier release records none and reads
as pixels, so run the conversion again before `roi-occupancy`.

**Assign the arenas.** The `assign-arenas` op reads a tracks variant and writes a new
one, as `resample-tracks` does. Each row gains `arena`, the tank that contains its body
center (`X`, `Y`). A row in an excluded rectangle, in no tank or without a position is
dropped, and above a tank's capacity in one frame the rows with the highest
`confidence` are kept. The run log counts the dropped rows of each entry. At capacity 1
each `id` becomes the tank's position in the layout, so one id names one tank in every
sequence of the recording, and an overlapped feature reads the same animal across a
division boundary. Frames are unchanged.

`source_tracks_run_id` names the tracks variant to read. `assign-arenas` requires it, and
so does `resample-tracks`. `mosaic inventory -m dataset.yaml --kind tracks-variant` lists
the variants as `tracks-variant/<run id>`, and the part after the slash is the id. In a
recipe, `{"step": "<id>"}` names the step that writes the variant. `""` names the tables
without a variant id, listed as `tracks-variant/`.

```bash
mosaic run -m dataset.yaml --kind assign-arenas \
    --params '{"source_tracks_run_id": "<tracks run id>"}'
```

A variant with no table among the run's entries is refused before any table is written.
When some entries of the run have no table of the variant, it writes none for them. A run
with a scope (entries, groups, sequences, a sequence tag or a saved selection) and every
recipe step report them in the run log (`entries_unmatched`). A direct run without a
scope does not.

Run the features on the assigned variant. A feature that pairs animals pairs only
within one arena, and a feature that measures across animals without arenas is refused
on a recording with several (see [Features](concepts/features.md#arenas)). Changing an
arena's region, exclude, capacity or name, or the frame, recomputes that recording's
assigned tables at the next run, and the features that read them. Adding or changing a
boundary or rois recomputes no assigned table, because the op assigns by region. Only a
feature that reads them, such as `roi-occupancy`, recomputes.

## Sequence tags

A sequence tag is a value that belongs to one sequence, such as `genotype`, `sex`,
`date` or `place`. A recipe attaches a sequence's tags to its rows with the
[`sequence-tag-columns`](guides/analysis/features.md#what-the-library-holds) feature.
Keep the design in a CSV with one row per recording or sequence and one column per tag,
and write it into the dataset:

```bash
mosaic sequence-tags import design.csv -m dataset.yaml
mosaic sequence-tags list -m dataset.yaml
```

`import` writes the whole table as the next revision under `labels_raw/tags/dataset/`,
and `list` shows each tag with its type, its values and how many entries hold each. Edit
the CSV and import it again to change the tags. At the next run, a step recomputes the
entries whose values of the tags it names changed, and every other entry and step keeps
its run.

**The key.** One column names each row's entries. Without `--key`, the header holds
exactly one of these forms, and a header that holds two is refused, naming them:

| Header                 | Names                                                                                                                                       |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `entry`                | An entry token, `group:sequence`.                                                                                                           |
| `group` and `sequence` | The two parts of an entry.                                                                                                                  |
| `sequence`             | An entry by its sequence. A sequence that exists in two groups is refused, naming both.                                                     |
| `recording`            | A recording, by the name of a continuous group or an undivided recording's entry token. The row applies to every sequence of the recording. |

`--key NAME=entry|sequence|recording` names the column and how its values read, for a
header that uses another name. The header must then hold none of the four forms. Two rows
that name one entry are refused, with their line numbers.

A row may name an entry that a scan found and no conversion has written yet, so the
design can be imported before the first run. An entry from a scanned file that names no
sequence, such as a file holding several, exists only after that file is converted. A row
naming one is reported as naming no entry, with the files that wait for a conversion.

**Types.** Every other column is a tag. A tag already in the table keeps its type. A new
tag's type is inferred from its non-empty cells: `bool` when every cell is `true` or
`false` in any case (pandas writes `True` and `False`), `int` when every cell is a whole
number without a leading zero (so `03` stays text), `float` when every cell is a finite
number, `categorical` when the column has at most 1024 distinct values of at most 64
characters, and otherwise `text`. An empty cell assigns nothing, and a column of empty
cells needs a declared type. `--type NAME=TYPE`, repeatable, declares a type, and is the
one way to change the type of a tag that exists. A value that its type refuses stops the
import before anything is written, and the message names the line and the column. A
column named `group`, `sequence`, `id`, `frame`, `time`, `individual` or `uid` is
refused, because a feature writes those.

**What an import changes.** A tag the CSV names takes the CSV's values on every entry,
so an entry with an empty cell loses the value it had. A tag the CSV does not name keeps
its values, unless `--replace` removes it. An import that changes nothing writes no new
revision.

**Rows that name no entry.** Each is a warning that gives the CSV's line, and the import
still writes the rows that matched. An entry that no row names has no value.

**Check before writing.** `--dry-run` prints which tags the import would add, change or
remove, writes nothing and takes no lock. `--json` prints the report as JSON.

**Where tags are edited.** Tags have one writer at a time. The import is refused on a
dataset that a service such as mosaic-api manages, and on a dataset whose latest
revision came from a project of that service, because the service's next save replaces
the whole table. Edit the tags there. The import is also refused when the latest
revision was saved by another dataset, as in a copy of a dataset that has its own
`uuid`, and when revisions saved by several datasets are indexed. An import is also
refused when another import wrote a revision after it read the table: import again.

A pipeline request records the revision it planned with, so every step of a request
reads the same table, whatever is imported meanwhile. `mosaic pipeline verify` plans the
recipe without the request, so it compares each tag-reading step with the latest table:
after an import that changed a tag the step names, the step of a finished request reads
as having no complete run. Submit the recipe again to compute it.

**Select and summarize by tag.** A tag chooses the entries of a plan, a run or a
summary: `--tag genotype=wt` on `mosaic pipeline plan`, `submit`, `run` and `verify` and
on `mosaic summarize`, and `{"sequence_tags": ...}` in `--scope`
([Scoping](guides/pipelines/run-and-see-what-ran.md#scoping)). `mosaic summarize` also
takes a tag as a `--by` or `--where` key
([Summaries across entries](guides/analysis/features.md#summaries-across-entries)).
`mosaic arenas set --tag` declares one layout for the recordings that a tag selects
([Arenas](#arenas)).

## Hold groups out of training

Give a group a role when some of the data must never train a model, so that a score on
it means something. A role is one of:

- `train`: what a model may learn from.
- `test`: held out. A fitted model may be applied to it and it may be scored, and no
  step may fit on it.
- `sealed`: held out, and scored only by you, once. Keep its labels outside the dataset
  until then.

```bash
mosaic splits set -m dataset.yaml train day1 day2
mosaic splits set -m dataset.yaml test day3
mosaic splits list -m dataset.yaml
mosaic splits remove -m dataset.yaml day3
```

The roles are saved as `splits:` in `dataset.yaml`, and `mosaic describe` shows them.
`ds.set_splits("test", ["day3"])` and `ds.remove_splits(["day3"])` do the same in
Python. A group names one role, setting it again replaces the first, and the empty
group cannot have one.

Mosaic checks a role when it plans a recipe. A step that fits on the entries it covers,
such as `extract-labeled-templates`, is refused when they include a `test` or `sealed`
group: scope it to the `train` groups with a step scope, and apply what it fitted to the
other groups
([how](guides/pipelines/chain-steps.md#score-on-held-out-data)). A group with no role is
never refused.

`splits` is a top-level key that moved no `manifest_version`, so an older mosaic opens the
dataset, keeps the key through a save, and does not enforce it. Do not rely on a role
with a version that predates it. An agent's tools read the roles and cannot write them
([why](agents.md#held-out-groups)).

## Save a selection

A command that names no scope covers the entries the dataset holds when it runs, so
adding a second day of recordings changes what a script written for the first day
computes. For a result that stays reproducible, save the entries once as a **selection**
and name it. A selection is frozen: it holds the entries it was saved with and does not
grow.

```bash
mosaic selection save -m dataset.yaml day1 --group day1 --note "first day, before day 2"
mosaic selection save -m dataset.yaml pilot --entries-file pilot.txt
mosaic selection list -m dataset.yaml
mosaic selection show -m dataset.yaml day1
mosaic selection delete -m dataset.yaml pilot
```

`save` takes its entries from one of `--group` (repeatable), `--tag NAME=VALUE`
(repeatable; the entries that hold the sequence tag, as in `mosaic pipeline plan`, and
beside `--group` the ones of those groups), `--entry group:sequence` (repeatable),
`--entries-file` (one `group:sequence` token on each line, or a JSON list of
`[group, sequence]` pairs) or `--from-scope`, which takes a scope as JSON such as
`'{"groups": ["day1"]}'` or `'{"sequence_tags": {"split": ["train"]}}'`. It refuses an
empty list and an entry the dataset does not hold, naming up to five. An entry the dataset
holds includes one that a scan found and no conversion has written yet, and one that only
the media holds, so `--group day1` also saves the scanned entries of `day1` and a
selection can be saved before the first run. A scanned file that names no sequence adds no
entry until it is converted, and a refusal names such files. `--note` keeps
free text with it. A name may not be empty, start with a dot, hold whitespace, `:` or
`@`, or be longer than 128 bytes, and two names that differ only in case count as one.
`save` refuses a name that exists, so replacing a selection is a `delete` and a `save`,
and the old name never means two entry sets. `list` and `show` only read. `show` prints
the selection's digest, a checksum of its entries, so two selections can be compared.
`list` shows a selection file that cannot be read with the command that deletes it. Both
`save` and `delete` are refused on a dataset that a service manages.

A selection is a file under [`.mosaic/selections/`](#dataset-folder-layout) and is part
of the dataset's record, so copy it with the dataset. An entry removed from the dataset
later stays in the file, and a scope that names it behaves as a list of entries that
names it, so `mosaic run` and `mosaic pipeline plan`, `submit` and `run`
[refuse it](guides/pipelines/run-and-see-what-ran.md) and name the selection. `mosaic describe` lists each selection with its entry count, date and note.

Name a selection as `@day1` or `{"selection": "day1"}` where you would name entries.
[Keep the entries when the dataset
grows](guides/pipelines/run-and-see-what-ran.md#keep-the-entries-when-the-dataset-grows)
lists the commands that take it. From Python, `selection_scope(ds, "day1")` from
`mosaic.core.selections` returns the `Scope` to pass as `scope=` to `load_run_matrix`,
`summarize_run`, `load_values` and `plan_pipeline`. An agent connected through the MCP
server can save a selection and name one, and cannot delete one
([why](agents.md#operations-the-server-leaves-to-you)).

A request file that names a selection holds a `selections` key, which an older mosaic
refuses to read, as it refuses a request that records a cleanup. A request made without
a selection is the file an older mosaic reads.

## Link a dataset

A dataset can read the derived data of another dataset instead of computing it again.
Declare the other dataset as a link:

```bash
mosaic links add -m dataset.yaml --id lab --path ../libraries/lab --provides models
mosaic links list -m dataset.yaml
```

The manifest then records the link under `links:`:

```yaml
links:
  - id: lab
    path: ../libraries/lab
    uuid: 6f1c...
    provides: [models]
```

`provides` names the kinds of derived data that the link serves: `models`, `features`,
`tracks`, `label-series`, `frames` and `labels`, the converted labels. Repeat
`--provides` to name several. A link declared without it serves every kind. A read of a
kind that the link does not provide skips the link, without opening it.

A read looks in the dataset first and then in each link that provides the kind, in the
order the links are declared. The dataset's data wins: a run, a tracks table or a label
revision in the dataset shadows the same one in a link, and an earlier link shadows a
later one. A model that the dataset lacks is looked up in each link that provides
`models`. `infer-pose --params '{"model": "<run_id>"}'` and a tracker's
`detect_model=<run_id>` work as they do for a local model. An entry's converted labels
come from the nearest dataset that holds a variant of the entry, so labels the dataset
converts for an entry win over a link's labels of that entry. A feature run, a tracks
variant, a converted labels variant or a frame run in a link is read in place, and a
pipeline reports it done instead of running it again. A step that produces each entry
independently, such as a tracker or a feature run, computes only the entries that no
link covers into the dataset. A step that reads its whole scope, such as
`assign-identities`, computes all of it into the dataset.

A link does not serve a tracks entry whose table is [not
stored](guides/tracking/import.md#convert-without-storing-the-tables). Reading it fails,
and the message gives the command that stores the table.

A link is read and not written. The dataset writes its outputs under its own roots, and
no path under a linked dataset is created, renamed, locked or removed. Links are
followed one level deep: a linked dataset answers for its own data, and the links it
declares are ignored. The link records the linked dataset's `uuid`. A different dataset
that later appears at that path is refused instead of used.

A linked dataset that cannot be opened, such as a disconnected disk or an unmounted
share, is offline. Mosaic warns once and reads the rest. It refuses a step with the
reason `link_unreachable` when the step depends on a kind that an offline link provides,
because reading the dataset alone would report data as not computed that the link may
contain. The refusal writes no output. Bring the disk back and run again. A training
that the dataset or a reachable link already finished is reused while a link is offline.

A dataset that links another reads data that the other removed as absent, and computes
it again at its next run, into its own roots.

`mosaic reconcile` also counts a linked dataset as offline when its `dataset.yaml` is
empty, does not parse, does not validate or has a newer manifest version, or when another
dataset is at the link's path. It lists the link in `errors` and goes on, and with
`--stop-on-error` an apply stops there.

`mosaic reconcile` changes only the dataset that it is given. Reconcile a linked dataset
by itself. When a tracks variant of the linked dataset moves to a new id, the features
that this dataset computed over it keep the old one. Compute them again.

To apply a classifier that a linked dataset fitted to this dataset's recordings, see
[score another dataset's recordings](guides/analysis/classifier-score-and-evaluate.md#score-another-datasets-recordings).

To train one model from several datasets, see
[train one model from several datasets](guides/tracking/train-a-pose-model.md#5-train-one-model-from-several-datasets).

### Build a dataset on another dataset's raw files

`Dataset.adopt_raw_rows(source, entries=None)` writes the raw index rows of a new
dataset to name the raw media, tracks and labels of `source`, and the derivatives that
those media rows name. Declare the link to `source` first:

```python
from mosaic.core.dataset import open_dataset
from mosaic.core.manifest import DatasetLink

ds = open_dataset("dataset.yaml")
source = open_dataset("../source/dataset.yaml")
ds.add_link(DatasetLink(id="source", path="../source"))
ds.adopt_raw_rows(source)
```

The call raises `ValueError` and writes no row when no link names `source`. The form of
the link's `path` sets the form of the adopted cells. Under a relative link, a cell for
a file inside the directory that the link's `..` steps lead to is stored relative to the
new dataset, which suits datasets that move together: with `../source`, that directory
holds both datasets, so a file beside `source` in it is relative too. A file outside
that directory, such as a file of a scan source elsewhere, is stored absolute. Under an
absolute link every cell is stored absolute, which suits a source on another mount, and
a [path map](#a-share-mounted-at-another-path) repairs it after the source moves. When
the link's path or a file's path passes through a symlink, such as a source reached
through a symlinked directory, the cell is stored absolute, as the resolved path. Move
the whole directory that the link leads to, not the new dataset and its source without
the rest of it: a relative cell that reaches beyond the two then names a missing file,
and a path map does not repair a relative cell.

## Details of an export and import

[Move or share a dataset](guides/pipelines/move-a-dataset.md) has the commands.

### What an export copies

- The dataset folder: its manifest, indexes, tracks, labels, features, models, recipes,
  requests and run logs.
- The raw files that sources and index rows name outside the dataset. They are copied in
  below `imported/`, and the sources of the copy point there. For example, the media
  source `videos` of `/data/videos` becomes `imported/media/videos/videos/`. Files that
  sources of several kinds read lie below `imported/shared/`.
- The file or folder behind each symlink that the export accepts. The copy has no links.

These stay out, besides what the guide lists:

- Mosaic's own empty lock files, and claim files, temporary files and rows that a commit
  has already taken. One lock file is left out although it is not empty:
  `.mosaic-example.lock`, which records a running fetch of an example. Any other file that
  ends in `.lock`, such as `uv.lock`, is exported. The report names each claim, temporary,
  `.mosaic-train` and `.mosaic-example.lock` file and counts the rest.
- Links that loop, sockets and other special files. Outside the raw folders also links
  to nothing. In a raw folder of the dataset such a link refuses the export.
- Empty folders, other than the folder of a source.

### Training sets

A training reads the paths that its YAML file names. A training set is every `data.yaml`
in the dataset folder, and outside the raw folders every other `.yaml` or `.yml` file with
`names` or `nc` and with `train` or `val`. An export handles one as follows.

- A `path:` line that names the folder of the file is removed, and a training in the copy
  reads the copy. A `data.yaml` in a raw folder keeps the line, unless mosaic wrote it.
  So does a file that would read differently without it. The report has a note for each
  line removed from a file of yours.
- The report lists every other absolute `path:`, `train:`, `val:` or `test:` under "Paths
  kept as recorded".
- A note names each path that leads back into the exported dataset, absolute or relative,
  and each split list with such a line. A training in the copy reads the images there and
  deletes their label caches. Edit such a file before you train in the copy.

### The dataset lock

The export takes the [dataset lock](#where-a-dataset-can-live) and needs write access to
the dataset folder. A dry run takes no lock. Only the export itself notices a job that
has it. A dry run that finds a reason to refuse exits 1. On Windows mosaic takes no such
lock. The export there notices only the jobs of submitted requests.

### Other refusals

| Refusal | What to do |
| --- | --- |
| Files below a folder that no export copies, such as `_tracking/` | Move them out of it, then correct the link or the index. |
| Files with a name that mosaic keeps for itself: its own lock files, `.mosaic-train`, claim and temporary files | Rename them, then correct the link or the index. |
| Label images on storage that the dataset reaches through a link | Move the images into the dataset in place of the link, then save the labels again. For labels claimed from another dataset, save them again there. |
| A folder named `imported` or `linked` that no export made | Rename it and scan again. A source in it has to be [declared again](#add-sources-and-scan). |
| Two sources that spell one folder differently, such as `Data` and `data` on a Mac or Windows disk | Write the source path the same way in both, and in each pattern or listed file. |
| Results that are not yet in the index | Run the `mosaic runs commit` commands that the message prints, then export again. A commit can wait up to 30 minutes for files to appear. If it asks for the expected entries, follow its message. |

The export also refuses an existing `--out`, a disk without enough space, a name that no
archive can hold, a manifest that is not `dataset.yaml`, `dataset.yml` or `dataset.json`,
a file that changes while it is copied, and a file or folder that it cannot read. The dry
run names every file and folder of the dataset that it cannot read, and then plans nothing
else. A file outside the dataset that cannot be read counts as a
[missing file](#missing-files). A dataset that links another is not exported in this
version. The message says which.

On a disk that ignores case, a wildcard part of a source pattern written in another case
than the folder, such as `dat*` for `Data`, finds nothing in the original, and can find
files in a copy.

### Links in raw folders

A scan of the copy has to find what a scan of the original finds. The export accepts these
links: a whole raw folder or source folder that is a link, and a link to one file or image
store under the same name. A link to a plain video may have another name. A source folder
outside the dataset that is a link has the name of its target; otherwise declare the
source at the target. It refuses others, such as a renamed link to a track file or one
file reached at two paths. Replacing a renamed link to a track or label file can give the
entry another name, and its results are then computed again.

### Missing files

`--leave-out-missing` covers files and source folders outside the dataset that are missing
or cannot be read. Their paths stay as recorded, and the report lists each under "Left
out" and "Paths kept as recorded". It covers no other refusal. A file that is missing
inside the dataset does not refuse an export.

### Import

The import refuses a file that is damaged, cut off or written by a newer mosaic, and then
leaves no folder behind. It also refuses a file whose manifest declares a root outside the
dataset folder, such as an absolute path or `../results`, because later commands would
write there. An export writes no such file. It also refuses names that this computer
cannot store. An export made on Linux can contain two names that differ only in upper and
lower case, and an import on a Mac or on Windows refuses it. Windows also refuses names
such as `CON` and names with a `:`.

A project file records a version for `PROJECT.json`, its first member, and one for
`CONTENTS.json`, its last. A version is raised for a change that an older mosaic would
misread, and the older one then refuses the file. A change that an older mosaic can
ignore raises no version, and neither does a new code for why a path was left out or
kept: an older mosaic prints such a code as it is. A change to the members themselves,
such as their kinds, names, order or headers or how the digest is stored, raises the
version of `PROJECT.json`, which is read first. The version of `CONTENTS.json` covers only
its own keys. In both documents `version` stays an integer and `format` never changes.

Scripts need `chmod +x` again after an import, because an import does not keep executable
bits.

The copy keeps the dataset's `uuid`. So it cannot be [linked](#link-a-dataset) with the
original. An MCP server that finds both serves only one of them. Give it the folder of the
one you mean.

An interrupted export or import removes the files that it wrote. A computer that stops or
loses power can leave a hidden file or folder ending in `.tmp` beside `--out`, and on a
disk without hard links an empty file at `--out` itself. Delete it.

### Running requests in a copy

A job that was running in the original is not running in the copy. A new submission of
the same work warns while such a request reads as running, and is refused under
`--refuse-duplicates` and for an agent. The `mosaic cancel --record-only` command that the
import prints records the unended steps `cancelled` and signals no process. It refuses
while the copied records are recent, and says when to try again. A plain `mosaic cancel`
on the computer of the original can stop the original's job.

### Working with a copy

- A scan with `--prune-unsourced` drops the rows of files under `imported/<kind>/_files/`
  and `imported/shared/_files/`, because no source claims them. Do not use it there unless
  you want that.
- A finished training step on a YOLO folder inside the dataset stays done in the copy. It
  does not plan as done when the data that it read was not exported, and the report has a
  note for each such step. With the original gone, it stays done when the YAML names its
  own folder. The report notes each YAML file and split list that leads into the original.
- A Lightning Pose preparation records `data.video_dir` in its `config.yaml` as an
  absolute path. Edit it before you train on that preparation again. The edit changes the
  file's size, and the training then usually gets a new run id.
- exFAT and FAT32 keep coarser file times. The next scan of a copy there measures its
  files again.

## Describe a dataset

```python
from mosaic.core.dataset_summary import dataset_summary
from mosaic.tracking import dataset_inventory

dataset_summary(ds, found=dataset_inventory(ds))  # what `mosaic describe --json` prints
```

```bash
mosaic describe -m ~/dataset/dataset.yaml
```

The summary gives the manifest's name, `uuid`, notes, tags, links, `splits` and
[saved selections](#save-a-selection), and counts the sequences, recordings, videos,
tracks variants, feature runs and trained models the dataset holds. `sequences` counts
the entries with a tracks table, and `recordings` counts over the entries of the media
and tracks indexes. It lists each recording with its kind, and a divided one with its
number of sequences and its first and last sequence in recording order: by their first
frames on the recording's axis, then by name. A recording divided from its stores also
gives its `division`: the frames of a sequence, the chunksize, whether it is one store
or one camera, the camera serial, the UTC starts of its first and last sequences, and
`n_breaks`, the boundaries where a gap, a store boundary or a missing sequence stops the
frames from continuing. `mosaic describe` prints that as one `division` line per
recording. The summary also lists the track schemas of the tables and the frame rates of
the videos. `mosaic sequences` lists each entry of the media and tracks indexes with its
label and, under `--json`, the recording it belongs to, whether it has a tracks table,
and for a sequence divided from a store its `first_frame` on the recording's axis, its
`frame_count`, its `start_utc` and whether it `follows_gap`. These four are `null` for
every other entry. The MCP `list_sequences` returns the same four fields. A division is
labeled by its start on the store's local clock, such as `2021-02-19 11:22:53 PST`, or
in UTC (`2021-02-19 19:22:53Z`) when the store lacks a `timezone_local`. A write labels
only a sequence without a label. A label you set is kept, and a later scan labels the
sequences written before it. A label you clear with an empty `set_display_name` is
written again by the next scan or division write. To find the datasets in a directory
and up to three levels below it, call `discover_datasets(root)` from
`mosaic.core.dataset_discovery`.

### Check the raw data

```bash
mosaic describe -m ~/dataset/dataset.yaml --raw
```

`--raw` adds a `raw_report` to the summary (`--json` prints it as that key; the MCP
`describe_dataset` takes `raw: true`). It checks the raw files and the tracks tables
from what the indexes and run-logs already record. It opens no tracks table and reads no
raw file, and it writes and creates nothing. Without `--raw` the report is left out,
because it reads every run-log and lists each source's folder. It reports:

- **Duplicates**: raw files that share a checksum, across the tracks and labels indexes,
  with the sources that take them and up to five paths. The same file copied into two
  folders is one set.
- **Unhashed files**: raw files with no checksum, from a source declared with `--no-md5`
  (`md5: false`), which no duplicate check can cover.
- **Pattern misses**: for each source with a group or sequence pattern, the count of
  files the pattern misses and the first ten paths. A source whose `src_format` has no
  converter is not checked.
- **Frame counts**: tracks tables whose frame count disagrees with their media, or that
  stop short of it, with the variant, the frames read and the media's frames.
- **Span outliers**: tracks tables whose span of frames is under half or over twice the
  median of their group and variant, which finds a table cut short or doubled. A late
  first frame is not reported, since an animal is often absent at the start.
- **Uneven time steps**: entries that a method read with unevenly spaced `time`, with
  the largest step and the latest run that noted it.
- **Missing sources**: declared sources whose path is missing. The report names them
  and skips them.

Every list holds at most ten items beside the count of the whole. An entry with several
tracks variants appears once for each. The report points to what to look at and changes
nothing.

## Dataset inventory

```python
from mosaic.core.pipeline.inventory import inventory_wire
from mosaic.tracking import dataset_inventory

found = dataset_inventory(ds)
inventory_wire(ds, found)  # the JSON that `mosaic inventory --json` prints
```

```bash
mosaic inventory -m ~/dataset/dataset.yaml
```

`dataset_inventory` reports every computed artifact, its identity, and its
**coverage** — which entries exist, not merely whether something does.
`inventory` from `mosaic.core.pipeline.inventory` reads the same way but reports
tracker runs, frame runs, trained models and prepared datasets only after
`register_inventory_contributors` or `register_ops` from `mosaic.tracking` has
run, and lists them as unavailable otherwise.

[Keep a dataset organized](guides/pipelines/keep-organized.md) covers the statuses it
reports and the commands that repair what it finds.
