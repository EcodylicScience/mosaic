---
name: mosaic
description: >-
  Use when code imports mosaic, when running the mosaic CLI, when editing a
  dataset.yaml, or when working with tracks, features, pipelines, trackers or pose
  models. Gives the workflow, where answers for the installed version live, and the
  dataset rules.
---

# Using mosaic in a project

You are working in the user's project, which uses mosaic (the `mosaic-behavior`
distribution, imported as `mosaic`) as a library and a CLI. This guide ships with the
installed mosaic and matches its version. The block after it names this installation's
`mosaic` executable, its Python interpreter and its documentation.

- **Do not modify mosaic's installed source**, including an editable install of a
  clone. Extend mosaic from the user's project through its plugin seams: a feature, a
  track converter, a label converter.
- **Report a defect upstream** at https://github.com/EcodylicScience/mosaic/issues with
  the command, the full error and the `mosaic-behavior` version, which
  `pip show mosaic-behavior` prints and `mosaic.version.installed_version()` returns. An empty
  string there means mosaic is running from a source tree that is not installed, and
  the report then needs that tree's commit. Work around it in the user's code
  meanwhile.

## Reading this guide in parts

The guide is long, and a tool that shows you a command's output may cut its middle.
Read it in parts and do not print it whole again: `mosaic agent guide | sed -n
'1,300p'`, then `'301,600p'` and so on, and `mosaic agent guide | grep -n '^##'` lists
each section with its line number. Through MCP, read the `mosaic://guide` resource, a
contents list, then only the part you need, `mosaic://guide/{section}`.

## Mosaic in brief

Mosaic runs trackers (TRex, SLEAP, Lightning Pose, Ultralytics) or imports tracks other
tools made, standardizes every table to one schema, and computes **features** from it:
kinematic, social, collective-motion and spectral measures, embeddings and clusters,
supervised behavior classifiers, identity models and annotated videos. Before tracks
exist, it samples frames for annotation and trains pose models.

## The workflow end to end

```bash
mosaic init study --name "Experiment 1"
mosaic sources add -m study/dataset.yaml --kind media --path /data/day1 --extensions .mp4
mosaic scan -m study/dataset.yaml
mosaic track trex -m study/dataset.yaml --set detect_type=background_subtraction --set track_max_individuals=4
mosaic run -m study/dataset.yaml --feature speed-angvel
mosaic inventory -m study/dataset.yaml
```

For tracks made elsewhere, skip `mosaic track`. Declare them as a `--kind tracks` source
with `--patterns` and `--src-format`, scan, then run `mosaic convert-tracks -m
study/dataset.yaml`, with `--workers N` to convert N raw files at once. The same work
from Python, in a script (the guard keeps the scan's worker processes from running it
again):

```python
from mosaic.behavior.feature_library import SpeedAngvel
from mosaic.core.dataset import new_dataset_manifest, open_dataset
from mosaic.core.manifest import MediaScanSource, TracksScanSource
from mosaic.core.pipeline.inventory import inventory
from mosaic.tracking import run_trex
from mosaic.tracking.trex import TrexParams


def main() -> None:
    ds = open_dataset(new_dataset_manifest("Experiment 1", "study"))
    ds.add_scan_source(
        MediaScanSource(id="day1", path="/data/day1", extensions=(".mp4",))
    )
    ds.scan_media()
    run_trex(
        ds, TrexParams(detect_type="background_subtraction", track_max_individuals=4)
    )
    # For imported tracks, in place of run_trex:
    # ds.add_scan_source(TracksScanSource(id="day1-tracks", path="/data/day1",
    #                                     patterns=("*.npz",), src_format="trex_npz"))
    # ds.scan_tracks(); ds.convert_all_tracks()
    result = ds.run_feature(SpeedAngvel())
    inventory(ds)


if __name__ == "__main__":
    main()
```

Reopen a dataset with `open_dataset("study/dataset.yaml")`. The bare `Dataset(path)`
constructor reads nothing, and every accessor on it fails.

## Finding answers for this version

Prefer these sources, in this order, over memory and over the website. The website
follows mosaic's main branch, which may differ from this installation.

1. **The local docs**, when the block below names a directory. A pip install carries
   no `docs/`, and the block then names the website instead. The directory, when it
   exists, also says which file each site URL in this guide maps to.
2. **`mosaic --help`** and `mosaic <verb> --help`.
3. **The registries:** `mosaic features list`, `mosaic features describe <slug>` (a
   table of its params; `--detail schema` adds the JSON Schema), `mosaic pipeline
   catalog <name>` (the same for any op), `mosaic tracking list`, `mosaic tracking
   describe <kind> --json`, and `mosaic pipeline catalog --json`, which also says why
   a feature is unavailable here and what to install.
4. **The help cards** on choosing a parameter's value: `mosaic features help <name>`,
   or through MCP the resource `mosaic://help/{name}`. `<name>` is a card, a parameter
   (`individual-wavelet.f_max`) or a step type, and `mosaic features help` lists them.
   Only some parameters have a card. Read the card before you propose a value for a
   covered parameter, and tell the user when its basis is a starting point.
5. **The generated reference** (https://ecodylicscience.github.io/mosaic/reference/):
   features with their class paths, ops, media steps, the CLI and the track formats.
6. **`help(obj)`** or the docstring in the source. No Python API reference is published.

When `mosaic` is not on `PATH`, run `<python> -m mosaic` with the interpreter below.

## Python entry points

- `mosaic.core.dataset`: `open_dataset`, `new_dataset_manifest`, and `Dataset`, whose
  methods scan (`scan_media`, `scan_tracks`, `scan_labels`), convert
  (`convert_all_tracks`, `convert_all_labels`), run (`run_feature`) and read
  (`load_tracks`).
- `mosaic.core.manifest`: `MediaScanSource`, `TracksScanSource`, `LabelsScanSource`.
- `mosaic.core.scope`: `Scope`, which narrows a feature run or a pipeline, to
  entries (`Scope(entries=[(group, sequence)])`) or to whole groups
  (`Scope(groups=["train"])`). An entry may name a camera,
  `(group, sequence, camera)`. In Python, `plan_pipeline`, `submit_request` and
  `run_pipeline` then narrow the recipe's per-camera steps to the named cameras. A
  feature run and every op but `export-store` refuse such a scope. On the command line
  only `mosaic run --kind export-store --scope '{"entries":[["g","s1","a"]]}'` takes
  one. The pipeline verbs and the MCP tools do not.
- `mosaic.behavior.feature_library`: the feature classes, such as `SpeedAngvel`,
  `HeadingFeature` and `ScaleToCm`. `Inputs` and `Result` from
  `mosaic.core.pipeline.types` chain one feature onto another. An input names a
  storage directory under `features/`: pass the `Result` a run returned, or
  `<slug>__from__<inputs>`, since a bare slug is refused.
- `mosaic.tracking`: `run_trex`, `run_sleap`, `run_litpose`, `run_ultralytics` and
  `extract_frames`. Each tracker's parameter model is in `mosaic.tracking.<tool>`.
- `mosaic.core.pipeline.inventory`: `inventory`. `mosaic.core.pipeline.graph`:
  `load_recipe`, `plan_pipeline`, `run_pipeline`.
- `mosaic.core.pipeline`: `load_values` reads columns of runs and labels into one
  frame, aligned row by row. Name a column with `ResultColumn` and labels with
  `GroundTruthLabelsSource`, both from `mosaic.core.pipeline.types`. It keeps the rows
  that every source has, and `keep="first"` keeps every row of the first tracks or
  result source, with null where another has none. A `RowsUnmatchedWarning` counts the
  rows left out: tell the user. `tags=["treatment"]` adds sequence tags as columns.
  `plan_values(ds, sources)` checks the schemas and reports missing entries for
  selected tracks and result columns. Read its `.iter_values()` one entry at a
  time, or call `iter_values(ds, sources)` for a single pass.
  `load_run_matrix` reads one finished run's columns as an array, in float32 unless
  you pass `dtype=np.float64`. `load_run_table(ds, result, "confusion.parquet")` reads
  a table that the feature declares, such as the confusion matrix of `evaluate-labels`,
  as a frame at its stored dtypes.
- `mosaic.core.evaluation`: `align_predictions_to_labels` pairs a run's rows with
  their labels, `classification_scores` scores predicted classes,
  `cluster_label_scores` a clustering, and `select_scored_rows` chooses the
  perspective of pair rows to score.

## Installation

Commands and environments are on https://ecodylicscience.github.io/mosaic/installation/.

- Mosaic installs from PyPI as `mosaic-behavior`, imported as `mosaic`. Never run
  `pip install mosaic`, which is an unrelated project. `ffmpeg`, `av` and `py-opencv`
  come from conda-forge before `pip install "mosaic-behavior[all]"`, which keeps one ffmpeg
  build in the environment. On macOS use conda and do not add pip wheels of `av` or
  OpenCV. On macOS also take `pytorch torchvision scikit-learn xgboost faiss-cpu` from
  conda-forge and install `"mosaic-behavior[deep-learning]"` instead of `[all]`, so one
  OpenMP runtime is loaded. `OMP: Error #15` at import means two are.
- A pip environment upgraded from mosaic 0.18.0 or earlier holds both `opencv-python` and
  `opencv-python-headless`, which share the files of `cv2/`. Repair it with
  `pip uninstall -y opencv-python opencv-python-headless && pip install "opencv-python-headless>=4.7,<6"`.
  Uninstalling only one of them breaks `import cv2`.
- An extra named in an older install command may be retired. pip only warns and
  installs the base without it. Check the retired names on the installation page.
- Install the `feral` extra in a separate environment, since its exact pins downgrade
  mosaic's dependencies.
- TRex, SLEAP, Lightning Pose, Ultralytics, POLO, keypoint-MoSeq, VAME and lmt-analysis
  each run in an environment the user builds, and mosaic finds each through the
  variables the installation page lists. The Ultralytics, POLO, keypoint-MoSeq, VAME and
  lmt-analysis environments are built from files in the mosaic repository that a pip
  install does not carry, so they need a clone. Do not install Ultralytics into
  mosaic's environment.
  TRex loads a POLO point model only in a second TRex environment that holds the POLO
  fork of Ultralytics, which `MOSAIC_TREX_POLO_CONDA_ENV` names.
- Licenses differ. keypoint-MoSeq is for non-commercial research and academic use
  only, and mosaic refuses to start it until the user sets the acceptance variable.
  Setting it is the user's assertion. Ask, and do not set it yourself. TRex needs a
  paid license for company use. Ultralytics is AGPL-3.0.

## Dataset files

A dataset is a directory with `dataset.yaml` and named roots
(https://ecodylicscience.github.io/mosaic/dataset/). `mosaic agent guide` names the
dataset that encloses the working directory. When none does, it lists the datasets one
level below, so a project holding `study/dataset.yaml` shows it there. Look no deeper
than that without asking the user.

- The user's files go in `media_raw/`, `tracks_raw/` or `labels_raw/`, or stay where
  they are as a declared source. Mosaic writes everything else.
- Do not write into `tracks/` (including `tracks/<variant>/appearance/`), `labels/`,
  `features/`, `models/`, `media/`, `frame_predictions/`, `selections/`, `clocks/` or
  `_tracking/`.
  Produce outputs through `run_feature`, `mosaic run` and the ops, which keep the
  indexes and run ids consistent.
- A table the user copied into `tracks/<variant>/` or `labels/<kind>/<variant>/` has no
  index row. Record it with `index_tracks_variant` or `index_labels_variant`, which
  convert nothing and refuse a variant that a conversion or another producer indexed
  (https://ecodylicscience.github.io/mosaic/dataset/#index-tables-already-in-the-dataset).
- Do not hand-edit an `index.csv`, delete a `*.lock` file, or edit `.mosaic/`. Keep
  `.mosaic/claims/`, the only record of which entries are known to fail,
  `.mosaic/rows/` and `.mosaic/index-generations/`, which hold the index rows of
  attempts not yet committed and the record of each commit, and
  `.mosaic/selections/`, the user's saved entry sets (see Bringing data in). Never
  delete a selection: it is the user's record of which entries an analysis used. Keep
  `.mosaic/reconcile/`: `renames.json` is the only record of the present id of a run that
  `mosaic reconcile` renamed, and `moves/` holds its unfinished moves and renames. Read a
  present id with `read_rename_history` (`mosaic.core.pipeline.rename_history`).
- Change `dataset.yaml` with `mosaic sources`, `mosaic tags`, `mosaic notes` and
  `mosaic links`, or the matching `Dataset` methods. A top-level key added by hand
  survives. A newer `manifest_version` raises `ManifestVersionError`. Upgrade mosaic
  then, and leave the version as it is.
- `splits` in `dataset.yaml` gives a group the role `train`, `test` or `sealed`. Read it
  with `describe_dataset` or `mosaic splits list`. Only the user sets it, with `mosaic
  splits`. Never write it, even when it blocks a plan, because it is the record of
  which data no fit may see.
- Derived and temporary folders cost only time to delete. Reclaim space with `mosaic
  sweep-tracking`, `prune-media` and `prune-joined`. `mosaic reindex` drops index rows
  whose files are gone. All four are dry runs until given `--apply`. For a finished
  project, `mosaic prune-exports` also deletes the current `export-store` videos, which
  `prune-media` keeps, and `export-store` makes them again. It is a dry run until given
  `--apply`. Apply it only when the user asks and no queued job reads the exports. For superseded
  feature runs, plan with `mosaic pipeline plan --cleanup superseded`, which lists
  them, and submit with `--cleanup superseded --expect-plan <fingerprint>`. The plan
  also lists the saved recipes whose requests wrote runs. Give a digest to `--retire`
  on the plan and again on the submission to reclaim the runs that recipe wrote in
  storages the new recipe no longer names.
  To reclaim the runs of a recipe without submitting a new one, run `mosaic pipeline
  retire --retire <digest> --keeper <recipe>`, which is a dry run, show the user its
  plan, then repeat it with `--apply`. Each `--keeper` is a pipeline that stays, and its
  runs are kept. When an entry holds two tracks variants, pass `--tracks-run-id` (the
  variant the keeper's pipeline was submitted with) on both runs, otherwise the keeper
  keeps every run of its storages there (`keeper_unresolved`) and nothing is retired.
  `--tag` is resolved again by `--apply`, so a tag edited after the dry run changes the
  entries it judges: repeat the dry run before you apply. By default a retirement still
  keeps the newest superseded run of each storage and any run under 24 hours old. If the
  user wants those runs reclaimed too, offer `--keep-newest 0 --min-age-hours 0` and let
  the user approve it. A retirement also keeps every run of a feature that costs much to
  fit again.
- Give a recipe a `name` and keep it across the recipe's versions. A cleanup can then
  remove the runs of its earlier versions, and it keeps every run that a request of
  another recipe recorded, unless you retire that recipe. An unnamed recipe is a version
  only of itself.

### Moving or sharing a dataset

Copying the folder leaves behind the files that sources read from elsewhere.
`mosaic export -m dataset.yaml --out ../NAME.mosaic` writes the dataset with
those files to one file, and `mosaic import ../NAME.mosaic --out FOLDER` makes
a dataset of it. `--out` of an export lies outside the dataset folder
(https://ecodylicscience.github.io/mosaic/guides/pipelines/move-a-dataset/).

- Run the export with `--dry-run` first and show the user its report: what is
  copied in, what stays out, the notes and every refusal. Do not move, rename
  or delete files to get past a refusal without asking. `--leave-out-missing`
  covers only files outside the dataset that are missing or cannot be read.
- A note names each outside source folder with files that no scan takes, links to
  nothing or linked subfolders that the export does not enter. None of them is
  exported. A source that lists its files gets no note.
- Import only a file that the user trusts, and have them review its feature
  definitions and models before a run.
- A request that had not ended in the original can read as running in the copy.
  Do not cancel it with `mosaic cancel --execution-id`, a plain
  `mosaic cancel --request` or the `cancel_request` tool: on the same computer
  that can stop the original's job. Use
  `mosaic cancel --request <id> --record-only`, which the import prints. It
  signals no process and refuses while the copied records are recent.
- Do not delete an original before the user has read the notes and the "Left
  out" and "Paths kept as recorded" lists (`--json` gives them whole).
- In the copy, do not run a scan with `--prune-unsourced` unless the user wants
  the rows under `imported/<kind>/_files/` and `imported/shared/_files/` gone.

## Bringing data in

- An **entry** is a `(group, sequence)` pair. Neither name may contain `/`, `\` or NUL.
  Join hierarchy levels with `__`, which `mosaic.core.helpers.parse_hierarchy` splits.
- `group` may be empty. It is a namespace, and it does not define analysis groups. To
  run over an arbitrary set, pass `Scope(entries=[(group, sequence), ...])` or
  `--entries group:sequence`. `groups` and `sequences` combine as a cross product.
  `mosaic run`, `mosaic pipeline plan|submit|run`, `plan_recipe` and `submit_pipeline`
  refuse an entry, group or sequence that the dataset does not hold, and name it. Each
  `--entries` or `--entry` takes one entry: repeat the option.
- A run, plan or read with no scope covers the entries the dataset holds when it runs,
  so more entries change what an earlier command computes. A recipe covers the entries
  that have tracks. One with a tracker or `infer-*` step also covers the videos without
  tracks, with no scope or under `groups`, and so tracks them, also beside imported
  tracks. A global fit then gets a new run id. To leave videos out, narrow the request,
  not the tracking step alone, which refuses the steps below it. In a recipe that also
  converts raw files, or that tracks an entry converted earlier, give each step that
  reads the tracks a `tracks` reference. A video added while such a request runs is not
  in it: submit again. **Before a dataset grows,
  save the entries an analysis used as a selection**:
  `mosaic selection save NAME --group G` (or `--tag NAME=VALUE`, `--entry`,
  `--entries-file`, `--from-scope`, with `--note`), and in the MCP `manage_dataset` with
  `save_selection`, `selection_name`, `entries` and `note`. A selection may name scanned
  entries that no conversion has written. It never changes,
  and a name that exists is refused. Name it in every later plan and read:
  `--entries @NAME` of `mosaic run` and `mosaic prerequisites`, and `--entry @NAME` of
  `mosaic summarize`, `mosaic inventory` and `mosaic pipeline plan|verify|run|submit`. A
  flag that takes JSON uses `{"selection": "NAME"}` alone in its object: `--scope` of
  `mosaic run` and `mosaic prerequisites`, and `--step-scope`
  `STEP={"selection": "NAME"}` of `mosaic pipeline plan|verify|run|submit|score`. In
  Python, pass `selection_scope(ds, "NAME")` from `mosaic.core.selections` as `scope=`.
  `mosaic track` and `mosaic preview` take no selection and read `@name` as a sequence
  of the empty group, which `:@name` also spells. `mosaic selection list` and `show`
  read one. Delete none: the user deletes with `mosaic selection delete`. A plan or a
  read with no scope that cautions that a run covers fewer entries than the dataset now
  holds is telling you to pass a selection. Show the user the caution. A request made
  through a selection cannot be read by a mosaic that predates selections.
  (https://ecodylicscience.github.io/mosaic/dataset/#save-a-selection)
- To read another dataset's derived data instead of computing it again, link that
  dataset: `mosaic links add --id ID --path PATH`, or `Dataset.add_link` from Python.
  `--provides` (repeatable) names the kinds the link serves, from `models`, `features`,
  `tracks`, `label-series`, `frames` and `labels` (converted labels), and every kind by
  default. The manifest records the link under `links:`, and `mosaic links list` prints
  the kinds of each link. A link is read and not written, the dataset's data wins over a
  link's, and a linked dataset answers for its data alone, one level deep. To build a
  copy on another dataset's raw files, declare the link to the source first, then call
  `Dataset.adopt_raw_rows(source)`, which refuses without the link. The form of the
  link's path sets the form of the adopted cells: absolute under an absolute link, and
  under a relative link relative for a file inside the directory that the link's `..`
  steps lead to and reached through no symlink, and absolute otherwise. Give a relative
  link for datasets that move together. A classifier on a copy reads the source's
  converted labels without converting them again. Converting an entry's labels on the
  copy writes the copy's own variant, which wins over the source's for that entry.
  (https://ecodylicscience.github.io/mosaic/dataset/#link-a-dataset)
- To score this dataset's recordings with a classifier that another dataset fitted,
  link that one with `--provides features` and run a recipe that repeats the steps
  computing the classifier's input, with the same params. Give every step that fitted
  something there (scaler, PCA and classifier alike) `"model": {"feature": ...,
  "run_id": ...}` with that dataset's storage name and run id, from
  `mosaic pipeline plan --json` on it, and leave out the template steps that only fed
  those fits. A fit left unnamed is fitted again on these recordings, without an
  error, and the predictions are then wrong. Under a link of every kind, name your own
  entries with `--entry`. A missing column is named in the run log alone.
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-score-and-evaluate/#score-another-datasets-recordings)
- A scan replaces the rows its sources claim and keeps every other row. A files source
  (`mosaic sources add --file ...`) claims only the paths it lists, and indexes each
  that exists, whatever its suffix. A source whose path is missing, or whose folder is
  empty or cannot be listed, keeps its rows through a scan, except the row of a file that
  a media scan finds at a new path (`file_moved`). No scan prunes a label series:
  `mosaic sources remove --kind labels --id ID --drop-rows` drops the rows of its source
  and removes the source's declaration.
- Cameras that record one entry: synchronized Motif stores share a `synchronizationuuid`
  and need no declaration. Declare `--camera-set SERIAL,SERIAL` (`camera_sets`) for
  stores of cameras that record together without one, and `--entry-pattern REGEX`
  (`entry_pattern`) for plain videos whose paths name the entry, with named groups
  `sequence`, optionally `group` and `camera`. A store without a sync uuid and of no set
  has camera `""` while it is its entry's only camera. To add either to a declared
  source, `mosaic sources remove`, `sources add` and
  `mosaic scan --kind media --reassign`, which also derives assigned rows again. Outputs
  do not keep an assigned row in its entry, and nothing is printed. Ask the user before a
  `--reassign` over assigned media that has outputs. Scan all sources that feed one entry
  together. Do not name a camera by another store's serial. What each finding asks for:
  `entry_pattern_missed` or `entry_pattern_unmatched`: fix the pattern or the file
  names. `identity_kept`: show the user, and scan with `--reassign` only if they want
  the move. When it says that videos were added behind clips, `rearrange_media` corrects
  the order, not another scan. `kept_with_outputs`: the message names the outputs. Ask
  before removing any, and never remove imported tracks or labels for a camera.
  `file_left_out`: follow the message (`--reassign`, or a `MediaIndexScope`).
  `camera_named`: follow its numbered steps if it has any, in order, and do not run
  `mosaic sweep-tracking` or `mosaic reindex` first. `camera_unnamed`: follow the
  message. Ask before removing any outputs that it names. `calibration_unmatched`: a
  stored camera calibration has a camera that has left its recording. Ask the user
  for the names, then set it again under them, or remove it as the message says.
  Ask the user before you drop tracks with `drop_entries`.
  Once an entry's cameras or media change, a tracks table that is not stored is read
  again only after `mosaic convert-tracks`.
  (https://ecodylicscience.github.io/mosaic/dataset/#several-cameras)
- Camera clocks give the frames of an entry's cameras one session time. A store needs
  no declaration. For plain videos, declare `clock` on the media source (`sources add
  --clock FILE`, or `manage_dataset` `add_source` with `clock`): `kind` `frame_number`
  (one trigger) or `timestamps` (synchronized clocks), each with `reader`
  `frametimes_npy`, or `rate_offset` with `offset_s` per camera. A scan builds the
  clocks of entries of several cameras. `mosaic clocks build` builds them again, after
  a transcode or an edit of the declaration, and `mosaic clocks report` shows frames,
  holes and pairs. `frame` is not the device's counter after a drop. A `clock_failed`
  finding says what to change. A `clock_missing` refusal says what to do.
  (https://ecodylicscience.github.io/mosaic/dataset/#camera-clocks)
- To assign media that shares a folder to several sequences, give
  `ds.write_media_index()` one `MediaIndexScope(files=(...), group=..., sequence=...)`
  per sequence and folder (`mosaic.core.pipeline.media_index`). The files stay where
  they are, and only their rows are replaced. A `directory` scope instead assigns every
  media file under the folder to one sequence.
- A media scan probes files in worker processes that import the calling script again.
  In a script, put `ds.scan_media()`, `ds.index_media()` and `ds.write_media_index()`
  under `if __name__ == "__main__":`. Without the guard each worker runs the script's
  code above the scan call again, in parallel, before it ends: a manifest edit, a
  feature run or a file write there happens once more per worker. The scan then warns
  and probes one file at a time. The CLI and notebooks need no guard.
- Read a scan's `findings` (`mosaic scan --json`, or `manage_dataset` `scan`): a source
  whose path is missing, a dangling link, an empty folder with indexed rows or a folder
  that cannot be listed, a listed file that a rule skips, a group
  pattern that matches no file and a `group_pattern_missed` finding each name their
  source. An empty index after a scan is a finding to read, not a result. A file that a
  group pattern misses is not indexed: the finding gives the `count` and a `sample` of
  paths, so fix the pattern and scan again. `--group-pattern` searches the file stem;
  `--group-path-pattern` searches the path below the source, for a group that is a
  folder, or several: its capture groups are joined by `_`. A group may not hold `__`
  (the entry key's separator) or end in `_`, and a scan stops at a folder name that
  does, indexing nothing. `--sequence-path-pattern` does the same for the sequence,
  when every recording has one file name and its folders tell them apart: its
  capture groups, joined by `__`, are the sequence.
  Anchor it with `^` and `$`. A file it misses is not indexed and is reported as
  `sequence_path_pattern_missed` (or `..._unmatched`). It is refused beside
  `--multi-sequences-per-file` and for a format that merges files into a sequence.
  (https://ecodylicscience.github.io/mosaic/guides/tracking/import/#naming-a-sequence-from-its-folders)
- A scan refuses two tracks files that name one entry when their format does not merge
  several files into one sequence, the stem-named ones too, and writes nothing, because
  a conversion keeps one table per entry. The error names both files and their sources.
  Rename one, narrow a source's patterns so one is not scanned, or add a
  `--sequence-path-pattern` that takes the sequence from more of the path. A scan of a
  large corpus on a slow share is faster with `mosaic scan --checksum-workers N`, which
  changes no row.
- `mosaic describe --raw` (`describe_dataset` with `raw: true`) adds a `raw_report`
  built from the indexes: duplicate raw files, files with no checksum, files a group or
  sequence pattern misses, tracks tables with an odd frame count or span, uneven time
  steps and missing source paths. Read it after a scan, before converting, instead of
  writing a script that walks the raw files.
- Two tracks or labels sources may share a folder when they take no file in common. A
  scan refuses a file that both take, and names it. Narrow one source's patterns or add
  `exclude_patterns`. A restricted `mosaic scan --only SOURCE --prune-unsourced` is
  refused when a source it leaves out shares a folder with it.
- `mosaic sources remove --drop-rows` drops the rows of the files the source's walk
  finds, a link's target included, and keeps a row no walk found, such as a reference to
  another dataset's file. The row of a link deleted before the source was removed
  stays. After the last source of a kind is removed, `mosaic scan --kind KIND
  --prune-unsourced` drops every row of that kind (`--json` lists `pruned_rows`); a scan
  of every kind leaves a kind with no source alone.
- `mosaic convert-tracks --json` reports `written` and `current` beside `converted`. A
  second conversion into a dataset that holds the first reports the first as `current`
  and rewrites nothing. `failed_entries` lists each raw file or sequence that did not
  convert, in raw index order, as `key` (the entry's key, or the raw file's path when
  the failure reached no entry), `entry` (`group` and `sequence`, or `null` when the
  failure reached no entry), `source` (the raw file, when the failure is of one) and
  `error`. `convert-labels --json` lists the entries that have no tracks as `key`,
  `entry` and `error`.
- `mosaic convert-tracks` takes `--entries`, `--groups` and `--sequences` as `mosaic
  run` does, read against the raw files and not the media. A name that the dataset does
  not hold is refused before anything is converted, as `not_found` under `--json`. A name
  that a file holding several sequences may hold is accepted until the file is read. If
  the file does not hold it, the command converts the rest and exits 1: `convert-tracks
  --json` lists the names under `not_found`, and `mosaic run` fails as `not_found`. A
  scope that selects no raw file is refused too. In a recipe, a `convert-tracks` step
  takes a step scope, and the request's scope narrows it too: it converts the entries
  both select. A step that reads its tracks must be narrowed to entries the conversion
  is. Scope a conversion of files that hold several sequences (CalMS21) by `groups` or
  `entries`. A scope by `sequences` alone, a blank group or `--group-from infile` reads
  every such file, so the step never reads complete, a rerun stalls and a step that
  depends on its scope is refused until `--allow-partial`.
- A conversion refuses a table that lies outside its entry's indexed media, as an entry
  error: a frame at or past the recorded frame count plus 2 frames for each clip (a
  division of a stored recording takes no margin and its table must be numbered from 0),
  or a body center more than 5% of the picture outside it. Two raw files of one format
  that name one sequence are refused too, apart from `trex_npz`. Give one file per
  sequence, numbered across its clips. A run that loses entries finishes as `partial`: a
  step that does not depend on its scope computes the entries that converted, and one
  that does is refused until `--allow-partial`. A file of several sequences that loses
  some of them still reads complete, and its entry errors and `partial` status report
  the loss.
- Do not run two `mosaic convert-tracks` of one tracks variant at once. Each can remove
  the other's staged tables, which fails those entries, and a rerun converts them.
- A recording split into clips is one entry, with frames numbered across its clips.
  Divide a recording into the sequences of a continuous group only for parts kept as
  separate sequences, following
  https://ecodylicscience.github.io/mosaic/dataset/#divide-a-recording.
  Index each sequence's media under the group, or divide an imgstore at scan with
  `mosaic sources add --kind media --divide-frames N` (a multiple of its chunksize),
  which writes one sequence per division and declares the group. `mosaic scan` lists
  a sequence still recording under `held_back` until `--include-partial`. A
  sequence's tracks frame `f` is media frame `f - first_frame` of that media, and
  extract-frames indices count from 0 in it. `overlap_frames` reads neighbors only
  inside a continuous group. Other entries read only their frames, and the run
  notes how many on stderr. `mosaic describe` counts the recordings, names the
  divided ones and prints each store division's rule, span and breaks
  (`describe_dataset`: `division`). `mosaic sequences --json` and `list_sequences`
  give each entry's recording, a media-only entry included, and a division's
  `first_frame`, `frame_count`, `start_utc` and `follows_gap`. A division's label is
  its local wall-clock start.
- Classifiers: https://ecodylicscience.github.io/mosaic/guides/analysis/train-a-classifier/.
- Labels: https://ecodylicscience.github.io/mosaic/guides/analysis/import-labels/.

### Arenas and sequence tags

- Tanks of one camera's view are **arenas**. Declare them once per recording
  (`mosaic arenas set -r <recording> --xs ... --ys ...`, `ds.set_arena_layout`,
  `manage_dataset` action `set_arenas`) as half-open pixel rects, then run the
  `assign-arenas` op (it refuses a centimeter or world-frame table), naming the tracks
  it reads in `source_tracks_run_id`, and every feature on the variant it writes. Its
  rows gain `arena`, rows in an excluded rect or no arena
  are dropped and counted (`rows_dropped`), and at capacity 1 each `id` is the tank's
  ordinal in every sequence. Run it before any overlapped feature or any feature that relates
  individuals on a multi-tank recording:
  https://ecodylicscience.github.io/mosaic/dataset/#arenas. Pair features then
  pair only within one arena. A run fails `nearest-neighbor`, the group metrics,
  `social-motion-summary`, `attention-target`, `nn-delta-response` and
  `nn-delta-bins` on an entry of several arenas
  (https://ecodylicscience.github.io/mosaic/concepts/features/#arenas). One circular
  arena is `mosaic arenas set --circle CX,CY,R`. An arena may also carry a `boundary` (a
  circle or polygon) and named `rois`: `--rois FILE`, a JSON list, gives every arena of a
  grid or circle the same ones, and `mosaic arenas show` lists each arena's boundary and
  region names.
- One layout for many recordings is `mosaic arenas set --tag NAME=VALUE` in place of
  `-r`, or `sequence_tags` of the `set_arenas` action: each recording that an entry with
  the tag belongs to gets the layout
  (https://ecodylicscience.github.io/mosaic/dataset/#arenas). A divided recording that
  the tags select only in part is refused, and a later edit of the tags leaves the
  layouts as they are.
- Per-sequence tags such as a genotype, sex or date live in one table of the dataset. A
  user keeps them in a CSV with one row per recording or sequence, and
  `mosaic sequence-tags import design.csv -m dataset.yaml` (`manage_dataset` action
  `import_sequence_tags`) writes it as the next revision of the table, while
  `mosaic sequence-tags list` (`list_sequence_tags`) shows each tag's type, values and
  entry counts, and the MCP answers `result_too_large` for a listing above 40,000
  characters, which the command prints whole with `--json`. Use `--dry-run` to see the
  changes first, `--type NAME=TYPE` for a type that inference gets wrong and
  `--key NAME=entry|sequence|recording` when no header column is named `entry`,
  `sequence`, `group` with `sequence`, or `recording`. A row that names no entry is a
  warning with its line, and the other rows are written. A file the scan found counts as
  an entry before its conversion when its raw row names a sequence, so import the design
  and save selections before the first run. A scanned file that names no sequence (one
  holding several) has its entries only after its conversion.
  `--replace` also removes the tags that the CSV does not name, and asks the user
  through MCP. Through MCP, write the CSV inside the server's recipe roots (or its
  source roots) and pass its path; a path outside both answers `outside_roots`. A dataset that mosaic-api manages, or whose tags came from one of its
  projects or from another dataset, refuses the import: edit the tags there. After an
  import, a tag-reading step is due again for the entries whose values of its named
  tags changed. Run the recipe again. `mosaic pipeline verify` skips a fit that is due
  again until the step runs, and then refits it from the table revision its run read.
  https://ecodylicscience.github.io/mosaic/dataset/#sequence-tags
- To select entries by tag, give `--tag NAME=VALUE` (repeatable, `--tag NAME` for a
  `label`; excludes `--entry`; with `--group` it keeps the selected entries of those
  groups) to `mosaic pipeline plan`, `verify`, `run` and `submit` and to
  `mosaic summarize`. Or give `{"sequence_tags": {"NAME": ["VALUE"]}}` alone in a
  `--scope`, a `--step-scope`, or the `entries` and `step_entries` of `plan_recipe`,
  `submit_pipeline` and `get_inventory` (`[]` names a label). A request records the
  entries and the revision of the tags it read, and its run ids equal those of the same
  entries named one by one
  (https://ecodylicscience.github.io/mosaic/guides/pipelines/run-and-see-what-ran/#scoping).
- To summarize by tag, `mosaic summarize` takes a sequence tag as a `--by` or `--where`
  key, and `--tag-revision N` reads an earlier revision of the tags. Its JSON records
  `tag_keys` and `tag_revision`, as `preview_output` does with `sequence_tags` and
  `tag_revision`. A pool of values is one more tag that the user writes into the CSV
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#summaries-across-entries).
- A camera calibration (the intrinsics and poses of a rig; the media scale in
  centimeters is separate) is set by the user with `mosaic calibration set`, who knows
  the unit and the up axis
  (https://ecodylicscience.github.io/mosaic/dataset/#camera-calibrations).
- Time in a region of an arena: run `roi-occupancy` with `rois` naming regions
  stored on the arenas or defined inline. Each row gains `in_<roi>`, `dist_<roi>`
  in pixels and `roi`, the first region holding it. Read pixel tracks, not a
  `scale-to-cm` or `scale-to-bl` result (refused): scale the `dist_*` columns
  afterwards. Without a declared boundary, `boundary="estimate"` fits one to the
  positions. The time in a region is `sequence-aggregate` with `duration` of
  `in_<roi>` and `threshold: 0.5`, and the share of the time in each region is
  `sequence-aggregate` with `share` over `roi`.
  `center_angle` adds `arena_center_angle` about the boundary's center, or about
  `angle_center` in pixels, and `arena_center_angle_step`, the change since the
  id's previous frame, NaN on its first row and after a gap. `rois` may then be left
  out, and no region column is written:
  https://ecodylicscience.github.io/mosaic/guides/analysis/features/#time-in-regions.

## Track tables

The rules are in https://ecodylicscience.github.io/mosaic/concepts/tracks/.

- A conversion can leave the tracks tables unstored: `mosaic convert-tracks --store
  source`, `Dataset.convert_all_tracks(store="source")`, or `"store": "source"` in the
  params of a `convert-tracks` step. Each read then converts the raw file again.
  Features read such an entry as usual. Do not open files under `tracks/` yourself. Use
  `load_tracks`. Unset `store` keeps what each entry has and stores a new one, also in
  the new variant that other params or a converter upgrade give. `source` keeps a table
  that is already stored, unless with `--overwrite`, which removes it. It suits large
  raw files in a compact format that few steps read and that stay reachable. Do not
  choose it for the user where several features read the same recordings, with
  `overlap_frames` or a recording series, or where the raw share is slow or not always
  mounted.
  - Cost: each step that reads tracks converts again, neighbors included. A conversion
    holds the whole table in memory, and `TMPDIR` needs room for about one table per
    worker. `plan` (`plan_recipe`) states the conversions per entry, the memory and the
    entries whose raw file is unreachable.
  - Refused: `trex_npz` formats and files of several sequences, at conversion.
    `resample-tracks`, `assign-arenas`, `assign-identities`, labels placed by time,
    `upgrade-tracks`, `tracks_to_yolo_pose` and linked datasets need a stored table:
    convert with `--store table` (`"store": "table"`).
  - `SourceReadFailed` names the entry, the cause and the command to run, such as after
    a changed raw file or converter. Finished results are still served.
  - Before the user copies or archives the dataset, or opens it in mosaic-api or its
    app, say so: it computes again only with its raw files, those report the tables of
    such entries as missing, and mosaic up to 0.33.0 refuses to open it.
  - https://ecodylicscience.github.io/mosaic/guides/tracking/import/#convert-without-storing-the-tables
- A package can declare its own track schema. A table's `std_format` then names it, and
  `std_format_base` and `std_format_space` record its built-in base and its space. A
  machine without the package reads the table by them. When a step refuses a table of an unknown schema,
  or warns that nothing checks its unit, ask the user to install the package that
  declares the schema (entry point group `mosaic.track_schemas`), or to convert the
  table again with `--overwrite`.
- A spatial column is in the space of the table's schema, and `X`/`Y` are the **body
  center**, for every tracker. A tracker, and a 2D converter whose source records pixels,
  writes **video pixels**. For centimeters, record the scale with
  `ds.set_media_calibration(...)` (`recording=` and `camera=` narrow it) and run the
  `scale-to-cm` feature. A file keeps its scale through a rescan, a
  `ds.write_media_index()` and a reorder, also with new content, so record it again after
  a video is replaced by one of another scale. A changed or cleared calibration makes the
  next run recompute that sequence, and a feature reading the output recomputes it too. A
  `scale-to-cm` run from before the toolkit recorded its scale notices a recalibration
  only after you run
  it once directly. For body lengths, run `body-length` and then `scale-to-bl`
  referencing it. With `mode="convert"` each returns a track table in that unit and
  records its space (`plane_cm`, `body_lengths`) in the run's `params.json`, so a step
  that computes in pixels, or a planar step reading body lengths, is refused with
  `schema_family_mismatch`, at plan for a stored run too. Do not rescale a tracks table
  yourself. The overlay and the crop features refuse a table recorded in centimeters
  (`trex_v1`, `mosaic_cm_v1`) and one in the world frame. `mosaic upgrade-tracks`
  converts a `trex_v1` table to pixels.
- To cluster each animal's posture over pixel or centimeter tracks, run
  `pose-egocentric` with the `origin` keypoints and a `heading` (front, rear) or
  `lateral` (left, right) pair, then the template chain and `global-kmeans`. It writes
  `ego_x{k}` and `ego_y{k}` in the image-plane frame, `x` right and `y` down, and
  `ego_y` is the subject's left only in a view that is not mirrored. It refuses a table
  of unknown space and one whose columns disagree with its space, each entry failing
  with the remedy, and it does so when the step runs, not when it is planned.

### Tables from particular tools

- A 3D table (`mosaic_world_v1`, from the `zebrafish_3d_workflow_csv`,
  `zebrafish_3d_workflow_h5`, `sdannce_mat` and `synthetic_3d` converters) is in
  **meters** in a right-handed world frame with +Z up, and `Z` is the body center's
  height. The media calibration does not apply to it. A source in centimeters or
  millimeters is scaled to meters on import, and converting values back to the source
  unit can change the last bit of some of them, so convert bin edges to meters instead.
  Run `pose-egocentric` (keypoints in each animal's body frame, in 3D here),
  `pair-world` (distance, bearing and elevation between animals, in float64),
  `keypoint-kinematics` (per-keypoint speeds in m/s), `pair-posedistance-pca` with
  `dimensions: 3` and `body-length` with `dimensions: 3` (the length along a keypoint
  chain in 3D) on it. A planar feature refuses it with `schema_family_mismatch`, as a
  recipe does when it is planned or, for tracks the recipe itself writes, when the step
  starts. `pair-posedistance-pca` at its default `dimensions: 2` accepts the table when
  planned and fails when the step runs, with a message that names `dimensions: 3`: the
  fit fails, or each entry of a step that applies a `model` fails. `pair-world` refuses
  a pixel or centimeter table, and `pose-egocentric` runs on one in the image plane. A
  feature whose computation does not depend on the space (`keypoint-kinematics`,
  `label-statistics`) or that reads no spatial column (the aggregates) accepts every
  space. So do the steps that read only the results of earlier steps (such as
  `global-kmeans`, `global-tsne`, `arhmm` and `xgboost`) and the two wavelets. `feral`,
  `hidra`, `vame`, `kpms` and the identity models stay planar. Before planning on
  world-frame tracks, find the step types that compute in `world_m` with
  `describe_step_types(track_space="world_m")` or
  `mosaic features list --track-space world_m`. Each step type lists its `track_spaces`,
  and an op, which computes in none, passes the filter.
- A Tracktor table (`tracktor_corrected_tsv`, `tracktor_raw_csv`) is timed by the file's
  `seconds_total`, because the recording drops frames and no frame rate gives a frame's
  time. The raw format reads that time from the corrected `.tsv` beside it. The table
  is in pixels, so scale it with `scale-to-cm` and an explicit `cm_per_pixel`.
  A table's `frame` is the release's frame minus 1, and `first_frame` counts in the
  release's numbering, so its default 62 makes frame 61 the first row
  (https://ecodylicscience.github.io/mosaic/guides/tracking/import/#tracktor-tables-carry-their-own-time).
  A conversion drops the rows whose position is `NA`, and `keep_empty_frames` keeps them
  (with `first_frame: 0` for the early frames). `carry` on `tracktor_corrected_tsv`
  writes columns the files record: `seconds_diff`, `pos_x_wma`, `pos_y_wma`,
  `travelled_dist_diff`, `angle_diff_based`, `age` and `N`, and the arena center from
  the raw table as `arena_center_x` and `arena_center_y`, each as
  `{"column": "pos_x_wma"}` with an optional `name`. `scale-to-cm` and `scale-to-bl`
  scale the carried lengths, and `tracktor_raw_csv` refuses `carry`.
- A MATLAB idTracker `trajectories.mat` is read by `idtracker_matlab_mat` into
  `mosaic_v1` pixels, with ids that follow the animals. Index it with `--patterns
  'trajectories.mat'`, because the default patterns read no `.mat`. A study with one
  `trajectories.mat` per folder names its sequences with `--sequence-path-pattern`, or
  the scan refuses two files that name one entry. A conversion keeps every frame by
  default (`keep_empty_frames`, false drops a fish-frame whose position is not finite).
  `identity_probability` adds `id_prob` (NaN where the file has no `probtrajectories`),
  and `body_length` adds `tracker_body_length` in pixels from the `bodylength` of the
  `datosegm.mat` beside the file, and refuses a recording without that file or field.
  The rate is `fps`, else the companion's `framerate` (one value; an array of several
  distinct values is refused), else the media's, else `fps_default`. A promoted
  correction has no companion, so it is timed by `fps`, the media or `fps_default`, and
  refuses `body_length`. A MATLAB v7.3 file, or one that would load to more than
  `MOSAIC_RAW_ARRAY_LIMIT_BYTES`, is refused.
- An idtracker.ai 5 or 6 `trajectories.csv` is read by `idtrackerai_csv` into `mosaic_v1`
  pixels, with ids that follow the animals. A session holds three kinds
  (`with_gaps_csv/`, `without_gaps_csv/`, `validated_csv/`), each with its own
  `trajectories.csv`. Index one kind with a pattern such as
  `--patterns 'validated_csv/trajectories.csv'`, because the default patterns also
  index `id_probabilities.csv` and `areas.csv`, and name each sequence from its session
  folder with `--sequence-path-pattern
  '^session_([^/]+)/trajectories/validated_csv/trajectories\.csv$'`, or the scan
  refuses files that name one entry. A conversion keeps every frame by default
  (`keep_empty_frames`). `identity_probability` adds `id_prob` from the
  `id_probabilities.csv` beside the file (NaN where idtracker.ai made no
  identification, and on every row without the file), and `body_length` adds
  `tracker_body_length` in pixels from the `body_length` of the `attributes.json`
  beside it, and refuses a recording without that file or key. The rate is `fps`, else
  the companion's `frames_per_second`, else the media's, else `fps_default`. A file
  whose header is not `[seconds,]x1,y1,...,xN,yN` is refused naming the header
  (version 6 writes the `seconds` column, which is not read). An idtracker.ai 6
  `trajectories.h5` is read by `idtrackerai_h5` with the same params and table, from the
  file alone: `trajectories`, `id_probabilities` and the `frames_per_second` and
  `body_length` attributes. Index it with `--patterns 'trajectories.h5'`.
- A Live Mouse Tracker database is read by `lmt_sqlite`, one `.sqlite` per entry, into
  `lmt_v1` (pixels). The `Z#` heights are in millimeters, and `scale-to-cm` does not
  scale them; pass `cm_per_pixel` 10/57 to it for mice. Detections of an animal the
  database did not identify and detections on paused frames are dropped and counted,
  and `keep_unidentified` keeps the first. A file with a `-journal` or `-wal` beside it
  is refused. `convert-labels --source-format lmt_sqlite --kind lmt_events` and
  `--kind id_tags` read the same files. `--source-format` defaults to `calms21_npy`, and
  without it no converter is found. An event name the converter does not know
  is refused until it is named in `extra_event_names` or `skip_event_names`, and only
  `label-statistics` reads an `lmt_events` file. The `rebuild-lmt-events` op copies each
  database into the dataset and rebuilds its events on the copy with lmt-analysis, which
  runs in an environment the user builds. The raw file is not written, and the op needs
  twice the file's size free on the dataset's disk, so ask the user before the run. Pass
  `lmt_analysis_commit` (the full commit of the checkout), then pass the run's id as
  `rebuild_run_id` to `convert-tracks --json` and to
  `convert-labels --source-format lmt_sqlite --kind lmt_events`, and both read that
  copy. The dataset then holds two tracks variants, so pass the `variants` entry that
  `convert-tracks` reported to `convert-labels` as `--tracks-run-id`
  (https://ecodylicscience.github.io/mosaic/guides/tracking/import/#rebuild-the-events-with-lmt-analysis).
  Without the environment, `trajectory-smooth` with `speed_threshold` set writes
  `bad_frame`, the quality mask
  (https://ecodylicscience.github.io/mosaic/guides/tracking/import/#without-lmt-analysis),
  or the user rebuilds copies by hand and converts them without `rebuild_run_id`
  (https://ecodylicscience.github.io/mosaic/guides/tracking/import/#rebuild-by-hand).
  `write_lmt_sequence_tags` (in `mosaic.core.track_library.lmt`) writes the CSV for
  `mosaic sequence-tags import`. The whole import:
  https://ecodylicscience.github.io/mosaic/guides/tracking/import/#live-mouse-tracker-databases.
- Synthetic tracks come from a TOML file of generator parameters, one file per sequence,
  read by `synthetic` (2D, `mosaic_v1`, pixels) and `synthetic_3d` (3D,
  `mosaic_world_v1`, meters). The file declares every generator parameter, and the
  converter's `relabel_after_gap` sets the id policy: an individual returning after a
  dropout or frame gap takes a new id, and the tracks then record that ids do not follow
  animals:
  https://ecodylicscience.github.io/mosaic/guides/tracking/import/#synthetic-tracks.
- A window file cuts frame spans out of the tracks of another dataset and writes each as
  an entry. Its format follows the source's schema (`window_mosaic_v1`,
  `window_trex_v2`, `window_mosaic_cm_v1` or `window_mosaic_world_v1`), the source needs
  `--multi-sequences-per-file`, and `carries_tracklets` must match what the source's
  tracks index records. A window keeps its source's frames and times, and
  `convert-tracks --overwrite` rewrites it after the source is converted again:
  https://ecodylicscience.github.io/mosaic/guides/tracking/import/#windows-of-another-dataset.

### Time, labels and keypoints

- `align-views` puts the tables of several cameras of an entry on the frames of
  `reference_camera` by the camera clocks. Make that the camera the labels were made
  on. Labels placed on that camera's tracks cover only its frames: a row beyond them
  reads as the file's background class, and reading it warns, in a recipe run in the
  log only and not in the status. `mask` that class in the labels source to leave such
  rows out, with every other frame of the class. The step takes `"inputs": []` and
  `views`, such as `{"step": "<id>", "cameras": "all"}`. Read the notes of `mosaic
  scan` and `mosaic clocks build` first: a counter that started differently or stood
  still pairs wrong frames. The columns, the refused tables and the cases that are not
  detected:
  https://ecodylicscience.github.io/mosaic/guides/analysis/features/#line-up-several-cameras.
  Run `temporal-stack` and the wavelet features per camera before it: a frame without a
  partner is a row of nulls that blanks the window around it without a warning.
- A step that pairs the frames of an entry's cameras by their clocks records, for
  each entry, how many frames of each camera pair have no partner, in a
  `views_unpaired` event of the run-log. `mosaic status` and the status tools of a run
  or request report `entries_views_unpaired`, the entries with at least one such frame,
  and list the first 20 in `views_unpaired`: the entry and, for each pair, the two
  cameras, `paired`, `unpaired_a`, `unpaired_b` and `tolerance_s`. `mosaic status`
  prints a line for each. The run does not become `partial`, also when an entry's
  cameras pair on no frame. The count covers the entries that the attempt computed
  since it last started, so a step that reuses or resumes a result can read 0 although
  frames have no partner: read the attempt that computed them. When a request ends,
  call `get_request_status` once with `brief: false`, because its default leaves out a
  step that finished cleanly, and tell the user about a nonzero count.
- A table that dropped frames is read by its `time` column. A feature that differences
  positions divides by the seconds between rows and takes no `fps`: `speed-angvel`,
  `collective-motion-metrics`, `trajectory-smooth`, `social-motion-summary` and the pair
  and response features. `speed-angvel`'s `max_step_s` gives a step over that many
  seconds no speed and starts a new series. A method that reads rows as evenly spaced
  (the Savitzky-Golay features, the wavelets, `temporal-stack`, `hidra`,
  `approach-avoidance`'s `smooth_window_sec`) measures one rate from `time` and warns,
  naming the largest gap and `resample-tracks`. The row windows of `trajectory-smooth`
  (`savgol_window`, `expand_frames`, `long_run_frames`) and of `speed-angvel`
  (`smooth_window`, `step_size`) stay in rows and warn the same way, without a rate;
  `trajectory-smooth` fills a position at its `time`, not its row. The warning is a
  `time_irregular` event of the run-log, so `mosaic status` and the status tools of a
  run or request report `entries_time_irregular` and list the first 20 in
  `time_irregular`: the entry, the feature, the largest step and the frames it lies
  between. The run still `finished`. `temporal-stack` takes an explicit `fps` to skip
  the measure. Run `resample-tracks` first to give it a uniform grid: it interpolates on
  `time`. A BORIS label event in seconds maps to the last frame of the entry's tracks
  whose `time` is at or before it, so convert the tracks before the labels (a recipe
  runs a `convert-labels` step after its steps that write tracks). Name the tracks
  variant the features will read with `tracks_run_id`, for example the `resample-tracks`
  one: the labels are placed on that variant's frames, and the labels variant names it,
  so each tracks variant has its own labels. Without `tracks_run_id` the conversion uses
  the variant the entries the labels name have, and refuses entries on different ones.
  An entry with no tracks in that variant gets no label file and is reported as a failed
  entry (`partial`); convert its tracks and run `mosaic convert-labels` again. So is an
  entry whose tracks are all of unknown camera, while `tracks_run_id` is unset:
  reconcile first, or name the variant. A resubmitted pipeline runs the step only when
  some raw file has no entry whose label file was converted from that file as it is now,
  and a run then converts every lost entry. A file with another converted entry is not
  planned unless another file makes the step run, so run `mosaic convert-labels` again
  for it.
- A step that reads a behavior scoring's revisions (see Reading results with labels) can
  leave labels out, and does not become `partial`. The run-log gets a `labels_left_out`
  event for each entry that loses any, with the revision's key and number and three
  counts: `unlinked_events` (an event whose individual or partner has no linked object
  in the tracks variant), `self_partner_events` and `overlap_frames` (frames that
  overlapping categories leave unlabeled). `mosaic status` prints a line for each, and
  the status tools of a run or request report `entries_labels_left_out` and list the
  first 20 in `labels_left_out`. A nonzero count means the step trained or scored on
  fewer labels than the scoring contains. Tell the user. In Python, `load_values` issues
  one `LabelsLeftOutWarning` (`mosaic.core.pipeline`) for each such entry. A run and
  `load_values` refuse a source whose events are all unlinked in the tracks variant, and
  the message names `tracks_run_id`: name the variant the scoring was linked to. When it
  says that the linked variant has no tracks here, the scoring needs a new revision that
  links the current id, saved in the app that wrote the scoring or with
  `write_scoring_revision` (`mosaic.core.annotations.projection`), which takes the
  events of every sequence of the scoring. A run alone refuses a source whose revisions
  hold no sequence of its entries, and the message names the revision and the entries
  asked for: scope the run to entries the scoring scored. `load_values` reads every
  frame of such a source as unlabeled.
- A merge that drops rows or leaves entries out of a run does not mark it `partial`. The
  run-log gets a `rows_unmatched` event for each entry and input position with dropped
  rows. It gets one `entries_unmatched` event when the run's scope names entries that an
  input lacks, or when entries whose tracks are of unknown camera are left out, with or
  without a scope. A `resample-tracks` or `assign-arenas` run with a scope, and every
  recipe step of the two, gets one for the entries that have no table of its source
  variant. A direct run without a scope does not. `mosaic status`, `mosaic run` and the
  status tools report `entries_rows_unmatched` (entries with dropped rows) and
  `entries_unmatched` (entries left out), for a `mosaic run --kind` op too. On an
  undeclared step a nonzero count means the output has fewer rows or entries than the
  inputs. Tell the user, and declare `join` where every row of input 0 must stay. A step
  with `join` keeps every row of input 0. There `entries_rows_unmatched` counts the
  entries where `extra: "drop"` dropped later-input rows that matched none. Input 0 loses
  nothing.
- Velocity, speed and heading angle come from features. The `mosaic_v1` schema refuses
  them in a tracks table. Run `speed-angvel`, or `heading` with its method chosen.
  `speed-angvel` writes `angvel` only over a table with an `ANGLE` column. Without one,
  write it with `derive-columns`, as `arctan2` of the front keypoint minus the rear one.
  A plan cautions at the step when `angvel` will or may be missing.
  `speed-angvel` refuses the output of `heading`, which has no positions.
- Keypoints are optional. Features defined on keypoints refuse a table without them.
- `track-subsample` with `method: kmeans` or `clips` clusters each row's pose in the
  animal's own frame and refuses a table without keypoints, or with fewer finite rows
  than it needs, naming the count. The orientation comes from `front_idx` (default 0)
  and `rear_idx` (default 1), never from an `ANGLE` column. `kmeans` keeps animal rows,
  so a frame can keep some of its animals. A `clips` clip is `clip_len` consecutive
  frames of one animal. Use `uniform` to keep every animal of a frame, on any table.
- A keypoint index is the number in the column name: `3` is `poseX3` and `poseY3`, on a
  table numbered from 1 or missing a keypoint as on one numbered from 0, and
  `keypoint_names[3]` names it. A feature refuses an index whose columns the table lacks,
  naming the columns it lacks and the keypoints it carries. `heading` with its default
  `front_idx` 0 and `rear_idx` 1 refuses a table numbered from 1. `movement-smooth` and
  `movement-filter-interp` take no `keypoint_names` (removed: it never reached their
  output), and a recipe that sets it is refused.
- `frame` counts media frames from 0 across an entry's clips (imgstore: `frame_index`).

### Converters and raw files

- A label format mosaic does not read needs a label converter. A package installed in the
  environment can declare one in the entry point group `mosaic.label_converters`, under
  the name `<src_format>.<label_kind>` (quoted in `pyproject.toml`, such as
  `"acme__ethovision_csv.behavior"`), and `mosaic scan`, `mosaic convert-labels` and the
  queue's workers find it wherever the package is installed. A converter registered in a
  notebook is not found by them:
  https://ecodylicscience.github.io/mosaic/guides/analysis/import-labels/#converters-for-your-own-format.

- A format mosaic does not read needs a converter. A package installed in the environment
  can declare one (its format is named like `acme__ctrax_mat`), and the CLI and the
  queue's workers find it wherever the package is installed. A converter registered in a
  notebook is not found by either:
  https://ecodylicscience.github.io/mosaic/guides/tracking/write-a-converter/.
- A converter refuses a raw file it cannot load without unpickling or within
  `MOSAIC_RAW_ARRAY_LIMIT_BYTES`, and `convert-tracks` reports it as an entry error and
  in `failed_entries`.
  A CalMS21 `.npy`, a BORIS `.pkl` and a DeepLabCut `.h5` of an unrecognized layout
  load only with `MOSAIC_TRUST_PICKLED_FILES=1`. Never set that variable yourself. When
  a refusal names it, use the JSON or CSV form of the data (CalMS21 `.json`, BORIS
  aggregated CSV/TSV, DeepLabCut CSV), or ask the user whether they trust the file's
  source, since only the user sets the variable:
  https://ecodylicscience.github.io/mosaic/guides/tracking/import/#files-mosaic-will-not-unpickle.
- A SLEAP, DeepLabCut, Ultralytics, zebrafish 3D workflow CSV or HDF5, s-DANNCE `.mat`
  or idTracker `trajectories.mat` file records no frame rate. `convert-tracks` times
  each entry at `--params '{"fps": ...}'`, else the rate its indexed media measured,
  else `meta.fps_default`. An idTracker entry takes the `framerate` of the
  `datosegm.mat` beside its file before the media's rate, and an idtracker.ai entry the
  `frames_per_second` of its `attributes.json`. An entry with none fails. The
  run reports `partial` and exits 0, or `failed` and exits non-zero when every entry
  fails: scan the media, set `fps_default`, or pass `fps`. A dataset of the published
  zebrafish 3D tracks (Zenodo 18569873) ships no media, so it sets `fps_default: 140`.
  The published s-DANNCE files (`sdannce_mat`, indexed with `--patterns '*.mat'`) run at
  50 Hz, so their dataset sets `fps_default: 50`. The release publishes a dyad session
  as two files, one per focal animal. Index one file per session, or its animals appear
  twice. A table timed at the media's rate is converted again after a re-probe changes
  the entry's media, except on a dataset whose media root is `media`, where it stays
  current. There, convert it again with `--overwrite` and compute each feature over it
  again, for example with `mosaic run --overwrite`, because the features read the table
  as unchanged. An older mosaic never read the media's rate for SLEAP, DeepLabCut or
  Ultralytics. It timed a table at `fps`, else `fps_default`, else 30 fps. Convert again
  any table converted without `fps` or `fps_default`.
- A zebrafish 3D workflow `.h5` is read by `zebrafish_3d_workflow_h5` into
  `mosaic_world_v1` meters, with ids counted from 0 as the file indexes its fish.
  `arrays` picks `smooth` (the default), `raw` or `both`: under `both` the raw body
  points follow the smooth ones as further keypoints, and `X`, `Y` and `Z` stay the
  smooth center. It keeps every fish on every frame by default, and
  `keep_empty_frames: false` drops a fish-frame with no value. The CSV format drops
  such a row by default, and `keep_empty_frames: true` keeps it.
- A `sleap_analysis_h5` conversion writes detections only. Pass
  `--params '{"keep_empty_frames": true}'` for a row per track on every frame of the
  file, with NaN where the track is absent, which per-frame counts and presence
  fractions need. Every conversion records the file's frame count in the tracks index's
  `frames_read`, and `measure-tracks --apply` fills it for an older conversion.
- A `sleap_slp` conversion reads a SLEAP labels file (`.slp`) or package (`.pkg.slp`)
  of one video and needs `pip install "mosaic-behavior[sleap-io]"`, which `all` leaves
  out. A package converts as the `.slp` it packages and `x.pkg.slp` is entry `x`, so
  the tracks scan refuses `x.slp` beside it unless `--exclude-patterns '*.pkg.slp'`
  keeps one; a file of several videos is refused. Each track is one `id`, named in
  `track_name`. The rate is `fps`, else the provenance value under `rate_key` (DooM:
  `frames_per_second`), else the entry's measured media rate, else `fallback_fps`. A
  file read with none of them fails.
- An `nwb_pose` or `nwb_position` conversion reads a Neurodata Without Borders file
  (`.nwb`) and needs `pip install "mosaic-behavior[nwb]"`, which `all` leaves out.
  `nwb_pose` reads ndx-pose `PoseEstimation` containers in pixels, one `id` per
  container, named in `track_name`. `nwb_position` reads `SpatialSeries` in
  centimeters, and a container of several series is refused until `series_pattern`
  names the `keypoint` group and, for several animals, an `individual` group. A file
  can state its unit wrongly, so the `unit` param (`"m"`, `"cm"` or `"mm"`) overrides
  it. The file records its own time, so no frame rate is set. See
  [NWB files](https://ecodylicscience.github.io/mosaic/guides/tracking/import/#nwb-files).
- Read raw `.h264` streams (Raspberry Pi) only through mosaic, which measures their
  frame count. Other readers misjudge a bare stream.
- Run `mosaic upgrade-tracks` on TRex tables an older mosaic wrote in centimeters.
- A TRex `.npz` with neither a `time` array nor a positive `frame_rate` is refused by
  `trex_npz`, `trex_npz_scaled` and `trex_npz_cm` with `FrameRateUnknownError`. Re-export
  it from its `.results` with a current TRex, or add a `frame_rate` array holding the
  rate of the video TRex read.
- TRex tables an older mosaic tracked are timed at TRex's whole-number frame rate, not
  the media's measured one. Run `mosaic track trex` again with the same `--set`
  values. It tracks from the cached conversion and publishes a retimed table under a
  new variant.
- After an update changes how a tracker's output is converted, `mosaic track
  <tracker> --republish` with the same `--set` values rebuilds each table from the
  output a finished run kept, without running the tracker. It replaces the table
  under the same variant. An entry whose working directory was swept is refused.
  The same command without `--republish` tracks it again and reuses the entries that
  finished. Do not use `--overwrite` for that: it clears and tracks every entry.
- A tracks row records a digest of its table's column names, types and values
  (`table_digest`). A feature that read a table recomputes after the table is written
  again under its row with other values, by a republish, a tracker run with
  `--overwrite`, an inference run or a conversion with `overwrite`, and serves from
  its cache when the values are the same. A row an older mosaic wrote has no digest,
  so a feature over it cannot tell, and `mosaic measure-tracks --apply` records it. It
  decodes every table, so it takes longer than the rest of that command. A feature
  recomputes once when its row first records a digest. Every host that commits to a
  dataset (queue workers, compute images, the API's mosaic) has to run a mosaic that
  knows the column, because an older one blanks it when it writes the index.

## Running features

- A run is named `<version>-<10 hex>`, a hash of its parameters, inputs and frame range.
  The same call again computes nothing, except that a feature with its own output check
  computes an entry that fails it: a media feature (`overlay`, `egocentric-crop`,
  `interaction-crop-pipeline`) renders again an entry whose video or frames are missing.
  `--overwrite` (`overwrite=True`) recomputes each entry's output but loads a stored fit
  and never fits again. To change a result, including a model, change a parameter.
  Editing output files breaks the cache. To check that a stored result is the one its
  recipe produces, see `mosaic pipeline verify` below.
- A fit step fits again under its run id when the inputs its fit read have changed: a
  training entry converted again from changed sources, a declared root or an upstream
  run moved under one, a training entry gone from the dataset, a fit it reads fitted
  again, or, for a definition, a table of a run it names computed again with other
  content. The run prints a line to stderr when it starts, and the entries of the fit and
  of each step that applies it recompute. A fit saved before mosaic recorded its inputs
  is served with one warning, and `--refit` records them. `--refit` (`refit=True`,
  `Pipeline.run(refit=("<step>",))`) fits a feature step again on request, once per
  request, and `--overwrite` still loads the stored fit. A step that applies a model
  ignores `--refit`. `mosaic run` refuses `--refit` with `--kind`, `--probe` or
  `--step-entries`. A fit stored in a linked dataset, whose inputs changed here, is
  refused as `linked_fit_drifted`. `--refit` fits it into this dataset, except a
  definition with neither `fits = True` nor `scope_dependent = True`: `mosaic run
  --refit` does not fit it and a plan refuses `--refit` for its step. Ask the user
  whether to declare `fits = True`. Fitting can take
  hours (`kpms`, `vame`, `feral`). Ask the user before you pass `--refit`.
- A tracks variant, op run or model is named `<kind>.<version>-<10 hex>`, such as
  `convert-trex_npz.0.3-6bb5efbf05`. That string is what `tracks_run_id=`, `media=`,
  `model=` and `data=` take.
- An entry with two tracks variants raises an error naming them. Pass `tracks_run_id=`
  to `run_feature` (`--tracks-run-id` on `mosaic run`), or `run_id=` to `load_tracks`
  and `drop_entries`. `""` names tables converted before mosaic recorded variants.
  A tracker sweep holds such entries, and its op steps run because they read no tracks.
  In a recipe, a feature that reads tracks with no `"tracks": {"step": <id>}` is
  refused with `variant_ambiguous` while any entry of the dataset has two variants,
  even outside the request's scope. Name the variant for the whole request with
  `tracks_run_id=` (`submit_request`, `run_pipeline`; `--tracks-run-id` on `mosaic
  pipeline plan`, `submit` and `run`; `tracks_run_id` on `plan_recipe` and
  `submit_pipeline`), or pin the step to the step that produced it. Add that step if
  the recipe lacks it, since a step whose output exists is complete.
- `resample-tracks` and `assign-arenas` require `source_tracks_run_id`, the tracks
  variant to read, in a run and in a recipe. `mosaic inventory -m dataset.yaml --kind
  tracks-variant` lists the variants as `tracks-variant/<run id>`, a recipe can name the
  step that writes one with `{"step": "<id>"}`, and `""` names the tables without a
  variant id (`tracks-variant/`). A variant with no table in scope is refused before any
  table is written. When some entries of the run have no table of the variant, it writes
  none for them. A run with a scope (entries, groups, sequences, a sequence tag or a
  saved selection) and every recipe step report them in `entries_unmatched`. A direct run
  without a scope does not. A recipe reference in this field to a step that writes no
  tracks is refused. A result that was made without a source stays on disk. A run that
  names the source computes a new one beside it. After such a run, a read of that entry
  that names no variant is refused, because the entry holds the old variant beside the
  new one: name the new one with `tracks_run_id`.
- A feature that follows `id` across frames (`speed-angvel`, the smoothing and windowed
  features; `describe_step_types` gives each step type's `follows_ids`) is a problem at
  `inputs` when it reads tracks whose row records no tracklets, such as `infer-pose`
  output or a SLEAP conversion that said its tracks are not named. The ids of such
  tracks restart each frame, so a difference or a window over one id mixes animals. Use
  tracks that carry tracklets, by `tracks_run_id` or a `tracks` reference to a tracker
  that produces them, or use a step that reads each row alone, such as `heading`. A
  blank answer is not refused. When converting SLEAP tracks that follow an animal, set
  `tracks_named`. `speed-angvel`'s `segment_col` (for example `cam_id`) stops a step
  crossing a camera switch, so a track interleaved across cameras gets no speed between
  them.

### Derived columns and movement

- `derive-columns` appends columns computed from the arithmetic of other columns, so a
  unit change or a threshold needs no code. `columns` is a list of `{name, expr}`
  entries run in order, and an entry may read an earlier one: `[{"name": "speed_m",
  "expr": "speed * 30 / 100"}, {"name": "fast", "expr": "speed_m > 0.5"}]`. An
  expression is numpy arithmetic over whole columns: `+ - * / // % **`, the comparisons,
  `&`, `|` and `~` on booleans, `x if c else y`, `abs`, `sqrt`, `exp`, `log`, `floor`,
  `ceil`, `sin`, `cos`, `deg2rad`, `rad2deg`, `arccos`, `arctan2`, `minimum`, `maximum`,
  `isnull`, `notnull` and `fillna`, and the constants `pi`, `nan` and `inf`. A number is
  a float, and operators of equal precedence run left to right, so `speed * 30 / 100`
  is `(speed * 30) / 100`. A missing value propagates. An ordering or equality
  comparison with one is false and `!=` is true, so test `isnull(x)` first when a
  missing position should stay missing. The output is the input with each new column
  after every input column. A name that the input already has, a metadata column's
  name (`group`, `sequence`, `frame`, `time`, `id`, `id1`, `id2`, `perspective`,
  `arena`), `pi`, `nan` or `inf`, a repeated name and an expression that reads a later
  entry's column are refused. The feature runs in any track space
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#row-arithmetic).
- `track-coverage` summarizes how much of a recording holds animals, one row per entry
  (per arena with an `arena` column). `rules` is a list of `{name, columns, mode}`
  entries, default one named `xy` over `X` and `Y` with `all`: a row passes when every
  column (`all`) or at least one (`any`) is finite. The span is every frame from the
  table's first to its last, and a frame without a row finds no id present. It writes
  `n_ids`, `n_frames` and `n_frames_with_rows`, and per rule `<name>_frames_all` (every
  id passes), `<name>_frames_none` (no id passes), `<name>_n_gaps`, `<name>_gap_mean`
  and `<name>_gap_max` over the gaps, the runs of consecutive frames where no id passes.
  `gap_quantiles` (each 0 to 1, with `quantile_method`, `linear` by default, which needs
  them) adds `<name>_gap_quantile_<text>`, named as the aggregates' quantiles are, and
  `gap_thresholds` adds `<name>_gaps_over_<t>`, the gaps longer than `t` frames. With a
  `time` column it writes `time_step_median` and `time_step_max`, between consecutive
  frames that have rows. Follow it with `derive-columns` for a percentage, such as
  `xy_frames_none / n_frames * 100`. It refuses a null `arena` in an input that has the
  column. It reads ids that name one animal over time and runs in any track space
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#recording-coverage).
- `collective-motion-metrics` writes `hull_perimeter` when its `hull_perimeter` param is
  true: the perimeter of the convex hull of each frame's (or subgroup's) finite
  positions, whatever `area_method` says, `none` included. It is NaN below three
  distinct positions and for collinear points. Unlike `area` and `density`, it does not
  follow `min_individuals`: it is written whenever three distinct positions exist. The
  hull takes the points in the order of their ids with repeated positions kept, so its
  last digit can differ from a perimeter computed over the sorted distinct positions,
  the points `area` uses
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#what-the-library-holds).
- `body-length` reports the median, over each individual's rows, of the length along a
  keypoint chain. `statistic` (`median`, `mean`, or `percentile` with `percentile` from
  0 to 100) changes the statistic, and `per: sequence` pools every row of the entry so
  that every individual records one value. `segment_statistic` applies the statistic to
  each segment over the rows where that segment is finite and sums them in chain order.
  It runs on a world-frame table with `dimensions: 3`, measuring in 3D over `poseX`,
  `poseY` and `poseZ`, and with `source: keypoints` refuses such a table under the
  default `dimensions: 2`. `dimensions: 3` and `segment_statistic` need
  `source: keypoints`
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#what-the-library-holds).
- `movement-smooth` with `rolling_edges: zero_padded` takes the rolling mean as
  `np.convolve(x, np.ones(window) / window, mode="same")` of each individual's series of
  each coordinate, in float64, with the samples beyond an end counting as 0. It needs
  `method: rolling`, `statistic: mean` and an odd `window`, and refuses `min_periods`,
  an `fps`, and a `polyorder` or `savgol_mode` off its default, none of which it reads.
  A NaN sample makes NaN every output whose window covers it and a series shorter than
  `window` is NaN throughout, so run `movement-filter-interpolate` first to smooth
  across gaps. The step is planned only where `movement` is installed
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#what-the-library-holds).

### Aggregates, neighbors and events

- `frame-aggregate`, `sequence-aggregate` (one row per sequence) and
  `individual-aggregate` (one row per individual) reduce each of `columns` by each of
  `aggs`, writing `<column>_<agg>`, so one step gives a summary of several measures.
  They give one row per arena when the input has an `arena` column, and `subgroup_col`
  splits the rows by a column such as a tag (null values are dropped). A list of columns
  splits by every combination of their values, the output listing them in the order
  given after `arena`, and a row null in any of them is dropped. A list of one column is
  that column, and a repeated column is refused.
  `frame-aggregate`'s and `sequence-aggregate`'s `sum` and `count` over pair rows take
  `pairs`: `once` reads one row per pair (perspective 0), `each_perspective` every
  ordered pair row. Under `auto`, the default, a recipe's plan picks `once` when every
  column, binned columns included, is one its producer declares symmetric, such as
  `AB_dist`, and neither `filter_expr` nor `subsets` is set. It picks every row
  otherwise, and the plan's step shows the rule in `pairs`. A direct run (`mosaic run
  --feature`, `run_feature`) has no recipe to resolve `auto` and reads every row, so a
  symmetric column counts each pair twice. Set `pairs` to `once` there.
  `individual-aggregate` has no `pairs`: over pair rows it reads every row of each focal
  `id1`, so a directional column such as `A_speed` belongs to its focal. `threshold`
  turns a column into whether it passes `threshold_op` (`>` by default, `>=`, `<` or
  `<=`), and a missing value stays missing, so `mean`, `count` and `duration` leave it
  out. `sequence-aggregate` and `individual-aggregate` also take `duration` (the seconds
  in which a column has a value, or passes the `threshold` comparison) and `share` (the
  fraction of the seconds in which a column holds each value, one
  `<column>_share_<value>` column per value; `categories` fixes the columns, so set it
  before summarizing across entries). Both weigh a row by its `time`. `pairs` governs
  `duration` as it governs `sum` and `count`. For a summary per time window, set `bin_s`
  (seconds) on `sequence-aggregate` or `individual-aggregate`: a row goes to the bin
  `floor(time / bin_s)`, anchored at time 0, and the output has a row per entry or
  individual and bin with `bin_start` and `bin_end`. A bin that no row starts in is not
  written, and `duration` and `share` split a row that crosses a bin edge by its
  seconds. `frame-aggregate` refuses `bin_s`. Aggregations skip a missing value, so fill
  or cap one that should count in the feature that writes it, as `event-response`'s
  `recovery_time_s` does for a latency. `first_pass` needs `threshold` and gives, as
  `<column>_first_pass`, the smallest value of `order_col` (default `time`) among the
  rows that pass the comparison, such as the time a value first exceeds a level, and NaN
  for a group where no row passes. Set `order_col` to another numeric column, such as a
  stimulus time or a lag, to order the rows by it, and only with `first_pass` in `aggs`.
  A row whose `order_col` is missing is skipped, and every row is read under any `pairs`
  rule. `subsets` maps names to filters in the syntax of `filter_expr`, applied after
  it, and reduces the rows each keeps, so several windows or conditions come from one
  step. Subsets may overlap, and the output has a text column `subset`, after the
  subgroup columns, with the name. `duration` and `share` weigh a row by the seconds
  from before the filters. A subset that keeps no row of the entry has a blank row for
  each group, so each entry has a row per subset. `subset` may not be a kept or subgroup
  column, and an input with one is refused. `value_bins` splits the rows by the values
  of numeric columns: a list of `{column, edges, closed_last}`, where `edges` is a list
  of at least two finite, strictly increasing numbers, or `{linspace: [start, stop,
  num]}` or `{arange: [start, stop, step]}` as numpy reads them (at most 10000 edges),
  and a number may be the text `pi` or `-pi`. A row goes to bin `searchsorted(edges, x,
  side="right") - 1`; with `closed_last` (default) a value on the last edge is in the
  last bin, as in `numpy.histogram`, and without it the last bin is half open, as in
  `numpy.digitize`. A row outside every bin, or with a null value, is dropped, and with
  several columns a row needs a bin in each. The output has a nullable integer
  `<column>_bin` per entry, after `subset` and before `bin_start`, and the binned column
  may also be in `columns`. With `dense: true` every bin is written for each combination
  of the other keys that has a row, `0` for `sum`, `count` and `duration` and NaN
  otherwise, and `sequence-aggregate` writes the full grid for an entry with no row in
  any bin. `<column>_bin` may not be a kept or subgroup column, a kept column may not
  differ between the bins of a group under `dense`, and `dense` needs `value_bins`.
  `circmean` and `circstd` reduce a column of angles in radians: `circmean` gives the
  mean direction in `[-pi, pi)` and `circstd` the circular standard deviation
  (`scipy.stats.circmean` and `circstd`), each over the group's non-null values in
  input row order, and NaN for a group with none. They read every row under any `pairs`
  rule and are refused with `threshold` and with `transform: "abs"`. To summarize
  angles in degrees, first make a radian column with `derive-columns`
  (`deg2rad(angle_deg)`). They make one SciPy call per group and run much slower
  than `mean` over many small groups.
  `quantile` with `quantiles`, each from 0 to 1, writes a column
  `<column>_quantile_<text>` for each, where the text is the quantile as a percent
  without trailing zeros and with the point written `_` (0.95 gives `95`, 0.995 gives
  `99_5`). The value is `numpy.quantile(values, q, method=quantile_method)` over the
  group's non-null values, `linear` by default, and NaN for a group with none. It reads
  every row under any `pairs` rule. Each of `quantile` and `quantiles` needs the other,
  `quantile_method` other than `linear` needs `quantile`, and no two quantiles may give
  one text. A `keep_columns` or `subgroup_col` entry named like a column an aggregation
  writes (`x_mean`) is refused. Every column in `columns`, `keep_columns` and
  `subgroup_col` must be in the input, and a recipe lacking one is refused when it is
  planned
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#what-the-library-holds).
- `neighbor-delta-response` writes one row per focal, neighbor and frame, with the
  neighbor's offset in the focal's frame (`neighbor_x` along the heading, `neighbor_y`
  to its left) and the focal's windowed response (`dx`, `dy`, `dt`, `dangle`,
  `dspeed`). `x_col` and `y_col` name the position columns. `reference_cols`
  (`[vx, vy]`) replaces the heading as the frame's direction with a vector per focal
  row, and a row whose vector is zero or missing is left out. `response_cols` (`[ax,
  ay]`, the focal's row) writes `response_par` and `response_perp`, the vector along and
  across that direction, and leaves out a focal row where either is not finite.
  `partner_cols` (`[vx, vy]`, read from the neighbor's row in the same frame) writes
  `partner_par`, `partner_perp` and `partner_norm`, NaN where the neighbor has no value.
  Each list is two distinct columns. `delta_response: false` skips the windowed delta,
  so no `dx` to `dspeed` column is written and `time` and the speed column are not read.
  The window then no longer limits the rows, and a non-default `diff_numframes`,
  `wrap_angle`, `divide_dangle_by_frames` or `scale_dangle_by_fps` is refused.
  `neighbor_columns` lists numeric columns that each pair row carries for both
  individuals, `<column>` from the focal's row and `neighbor_<column>` from the
  neighbor's row in the same frame, float64 and NaN where the neighbor has no value. A
  column whose output name the feature already writes, such as `dist` (`neighbor_dist`),
  is refused. `time_shuffle` moves the neighbor's `partner_cols` and `neighbor_columns`
  values with its position
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#what-the-library-holds).
- `neighbor-map` maps where neighbors sit around a focal individual: it reads
  `neighbor-delta-response` (set `delta_response: false`) and writes one row per bin of a
  square grid with `count`, `observations` and `density`, the neighbors per focal
  observation and squared unit. `half_width` has no default, because it is in the unit
  of the offsets. For a map in body lengths, run `body-length` and `scale-to-bl` with
  `mode: convert` before `neighbor-delta-response`. For the map expected by chance, set
  `time_shuffle` there. `y_center` is positive on the focal's right over image
  coordinates, where y points down
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#what-the-library-holds).
- `event-response` gives one row per individual and event: the mean of `value_column`
  (default `speed`, from `speed-angvel`) over `baseline_s` before the onset, its minimum
  and mean over `response_s` after, and `recovery_latency_s`, the time from the onset to
  the first value at or above `recover_fraction` times the baseline after the response
  window's minimum (NaN with `recovered` false when it does not return, and `recovered`
  null when the baseline or the response has no value). `recovery_time_s` is the
  censored time for a survival analysis: the latency when it recovered, the time
  observed without recovering when not, NaN when `recovered` is null. `event` counts an
  individual's own onsets under `onset_column` and `labels`, so join one stimulus across
  individuals on `onset_time`. A single low sample sets the minimum, so filter a noisy
  value first: `speed-angvel` writes `speed_smooth` under `smooth_window` (set
  `value_column` to it), and `trajectory-smooth` smooths the positions before
  `speed-angvel`. Give exactly one source of onsets: `onset_times`, `onset_column` (its
  rising edge; `onset_value` names the active value of a text column, `Y` for Tracktor's
  `stimuli`, and the column must reach the step through an input such as `tracks` beside
  the `speed-angvel` result), or `labels` with `onset_classes`. Windows and latency read
  the `time` column in seconds, never a frame rate. Reduce its rows with
  `individual-aggregate` or `sequence-aggregate`.
- `pair-series-correlation` gives two rows per pair of individuals of one arena (`id1`,
  `id2`, `perspective`): the correlation of `value_column` over the frames on which both
  have a value, and `n_samples`, their count. `value_column` defaults to `ANGLE`, which
  a tracks table lacks, so run `heading` first. `method` is `pearson` or `circular` (the
  Fisher-Lee correlation of two angles in radians). A pair with fewer than `min_samples`
  frames, or a series that does not vary, is NaN. With `max_lag_s`, `peak_correlation`
  and `peak_lag_s` give the largest correlation over the lags within it and the lag in
  seconds, positive when `id2` follows `id1` (its sign flips on perspective 1). Lags are
  whole frame steps, and a table with uneven steps logs a warning: `resample-tracks`
  first. `sequence-aggregate` over `correlation` summarizes a sequence.

### Reusing fits and partial runs

- To reuse a fit over other sequences, pin its step to the finished run:
  `pins={"<step id>": "<run id>"}` on `submit_request` or `run_pipeline`
  (`--pin STEP=RUN_ID`, repeatable, on `mosaic pipeline plan`, `submit` and `run`;
  `pins` on `plan_recipe` and `submit_pipeline`). The pinned step does not run, the
  steps below it read that run, and a failure above it does not block them. Only a step
  that fits over its scope takes a pin: a template step, or `arhmm`, `kpms`, `vame` or
  `pair-posedistance-pca` without a `model`. A pin is refused before anything is written with `pin_unknown_step` (no
  feature step of the recipe has that id),
  `pin_not_fitted` (pin the template step that the fitter reads instead, or leave the
  step unpinned), `pin_run_missing` (the step's storage holds no such run; check the run
  id) or `pin_run_unfinished` (finish the run or pin another). A step reading the
  pinned step through `inputs` is a problem at `inputs`; read the fit through `model`.
- A step bound to a run (`bind`) reads nothing above it. A step that only bound steps
  read, such as a fit above one, is `unread` in the plan: its `asked` is 0, the request
  does not compute its run, and a run records it finished with no run id instead of
  computing it. A step that any unbound step also reads, and a step with no steps below
  it, still run.
- To fit a step again, add `--refit STEP` (repeatable) to `mosaic pipeline plan`,
  `submit` and `run`. The request records it, and a run with `--request` refuses the
  flag. Give the same flag to the plan and to the submission. The plan marks the step in
  `refit` (`on request`, then what changed), reads it incomplete and asks for its whole
  target. The plan refuses a pinned or bound step and any name that is not a fitting
  feature step. `plan_recipe` also names a step whose fit is due a refit, with what
  changed, in the step's `refit`, a line of text.
- To apply a whole finished fit to other sequences, name its request instead of pinning
  by hand: `applies_request_id="<request id>"` on `submit_request` or `run_pipeline`,
  with the same recipe and a new scope (`--applies-request <request id>` on `mosaic
  pipeline plan`, `submit` and `run`; `applies_request_id` on `plan_recipe` and
  `submit_pipeline`). The plan lists the locked steps in `locked_steps`. Give the plan's
  flags again to the submission. mosaic pins each fitted step to that request's run and
  reads its tracks variant. It is refused with `apply_request_missing` (no such request
  in this dataset; check the id), `apply_request_unfinished` (wait for it to finish, or
  name one that has), `apply_step_changed` (a step that fits or feeds a fit differs from
  the named recipe in its feature, inputs, `tracks`, params, `run` or `scope`; params
  compare as written, and a key restated at its default counts as a change; restore the
  step, or submit without the field to fit again. A locked step that reads
  `"cameras": "all"` is also refused so when the entries have other cameras than those
  the named request recorded: plan over entries of the same cameras, or fit again) or
  `apply_tracks_changed` (leave `tracks_run_id` unset to read the fit's tracks). Do not
  pass `pins` beside it: the CLI exits 2 and the MCP tools refuse the arguments.
- A step whose tool the machine running it lacks ends as `tool_unavailable`, with the
  tool and a `cause` in its error (`mosaic run --graph-request` exits 65). Planning and
  submitting already report such a step type as a problem, so this reaches a worker
  whose installation differs from the submitter's. With `cause` `environment`, install
  the tool's extra or build its environment on that worker. With `license`, tell the
  user the license is not accepted there and let them decide; do not set the
  acceptance variable. The request's other steps run. A deployment words it "{tool} is
  not set up on this deployment." or "{tool}'s license is not accepted on this
  deployment."
- A run that loses some entries finishes as `partial` and names them in
  `result.failed_entries`. Check it before any global fit, since a fit over fewer
  entries is a different result. Losing every entry raises, in `transcode` too.
  `mosaic pipeline run --json` lists each such step under `partial` with its failed
  entries. Under `--request`, `verdict` reads `partial`, `status` stays `finished` and
  `ran` includes the partial steps. The exit code is 0.
- A request with `allow_partial` that left out an entry after three failed attempts
  reads `partial` too, and `mosaic wait` exits 1. `mosaic pipeline status`, and the
  `partial` list of `pipeline run --json`, list the entry at each step computed
  without it, with the step whose failures led to it
  (`entries_excluded`, `excluded_entries`). Count distinct `key`s. An exclusion
  names no camera: `speed@b` can list an entry that `speed@a` left out.

### Inputs, rows and entries

- A global fit reads every numeric payload column of its input unless the `columns`
  param of `extract-templates`, `extract-labeled-templates`, `arhmm` or
  `temporal-stack` names the measurements to fit.
- A template step (`extract-templates`, `extract-labeled-templates`) writes only its
  sample, and each entry's table is empty. A consumer reads the template step's inputs
  and takes the sample through `templates`. A labeled run records each entry's `split`
  in `template_provenance.parquet`.
- `global-tsne` with `map_rows: false` fits and writes no rows, so a step reading its
  rows is refused. Map them with a second `global-tsne` step whose `model` is
  `{"step": "<fit id>"}`. Give it the fit's `perplexity` and the `mapping` settings
  meant for it: it takes neither from the fit, and an omitted `perplexity` is 50.
- `global-kmeans` needs a template row for each cluster. Validation refuses a `k`,
  100 by default, above the rows that its `extract-templates` step can write. That is
  `n_templates`, except that a set `pool.size` decides under the `random` strategy and
  also limits `farthest_first`. The recipe is judged as written, so where a request
  binds that step to a larger run, set the step's params to match it.
- Inputs combine at one entity level, with one exception. A step whose feature emits
  `as-input` or `pair` reads a per-individual input after a pair-level input 0, with
  each column joined onto the pair rows as `<column>__id1` (the focal) and
  `<column>__id2` (the other). Put the pair input first; the reverse order, and any
  other consumer, is refused. Name the kept measurements in the consumer's `columns`
  param, since the join doubles the individual table for every partner. A table that
  names nobody (no `id`, `id1` or `id2`) and shares no `frame` or `time` with the other
  input, such as a `sequence-aggregate` output, joins by its bins (`bin_start` and
  `bin_end`), its `arena` or the entry, with one row per key: an `individual-aggregate`
  beside a `sequence-aggregate` gives each individual's row the recording's value, or
  its bin's. One that shares `frame` or `time` joins on them like any input. Put the
  input with the finest rows first. A table that names nobody and has bins or an arena
  that the other input lacks is refused, unless the other input also names nobody, has
  no bins or arena, and has one row.
- A step of several inputs keeps the rows and the entries that every input covers.
  Declare `"run": {"join": {"missing": "keep", "extra": "drop"}}`
  (`join=InputJoin(...)` in `run_feature`) where input 0 is the table to keep whole.
  `missing` is `keep` (the default: the later input's columns are empty there) or
  `refuse`, for a row of input 0 that a later input lacks. `extra` is `refuse` (the
  default) or `drop`, for a row of a later input that none of the earlier rows matches.
  A later input must be unique on the join keys. The step then runs the entries of
  input 0. An entry without an output of a later input, or with rows that break the
  declaration, fails alone and the run ends `partial`. `join` is refused at `run.join`
  on a step of one input, on `evaluate-labels` (it stacks its inputs) and on
  `interaction-crop-pipeline` (it joins its inputs on the frame alone). A position that
  would widen individual rows onto pair rows fails each entry as `JoinRefused`, and
  validation reports it at `run.join` where the declared columns guarantee it. A later
  input's integer and boolean columns become nullable. When two inputs write a column,
  the later one is numbered `<column>__<position>`, as `speed_median__1` for input 1. A
  param named `speed_median` reads input 0's. Validation cautions where a param names
  such a column.

### Behavior models, pairs and spectra

- `label-statistics` writes one row per individual, or per `(id1, id2, perspective)` of a
  pair table without `id`. A `labels` column (`{"column": "cluster"}`) without `states`
  collects them from every entry in scope that the input has (a pipeline step refuses a
  missing one without `--allow-partial`, a direct run does not warn): an added sequence
  recomputes the whole step, one unreadable entry fails the run, and two runs can differ
  in columns. Name `states` where runs are compared. Set `transitions: false` for many
  states, since `k` states add `k (k - 1)` columns. When `labels` names a run that was
  computed again under its run id, refit (`refit=True`, `--refit`); `overwrite` keeps the
  old states
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#what-the-library-holds).
- `arhmm` reads each individual, or each ordered pair and perspective of a pair table,
  as its own sequence, and writes `id1`, `id2`, `perspective`, `group` and `sequence`
  beside its states, so `fit-label-map` can score them (`prediction_column: syllable`).
  To segment `vame` latents with a Gaussian HMM, chain `vame` into `arhmm` with
  `n_lags: 0`: each state is then a Gaussian with its own mean and covariance.
  An `arhmm` fit warns about each nearly constant input column (standard deviation at
  most 0.001 of its root mean square) and fails when every column is one.
  `lightning-action` trains and predicts on each `(id1, id2, perspective)` as a
  sequence of its own, from the entries of its `templates` run's train split. Its scope
  is not part of its run id: the `templates` run names the training set, so a wider
  request is the same run, which applies the stored fit to the new entries. The first
  request must hold the training entries and is refused otherwise. It takes `cv_folds`
  and the other `cv_*` settings as `xgboost` does, with the same folds, and each fold
  costs one more GPU training run.
  `sequence-classifier` (`[deep-learning]`, GPU worker) is the same kind of step with a
  registered network as `head` (`tcn`, `gru`, `mlp`, `transformer` or `unet`, options
  in `head_config`). A `transformer` attends within blocks of `window` frames and their
  neighbors, so a long series predicts in one pass, and it reads
  `kernel_size // 2 + (layers + 1) * window - 1` frames on each side. A `unet` halves
  the frames at each of `depth` levels and reads at most
  `(4 * (kernel_size // 2) + 1) * (2 ** depth - 1)` frames on each side.
  `head_config` `stages` above 1 adds refinement stages, each a default `tcn` on the
  logits before it with a loss of its own, and `label_smoothing` smooths the targets. It
  takes `cv_folds`, `cv_seed` and `cv_group_by` as `xgboost` does, with the same
  folds. A head registered in Python with `register_head` is visible to that process
  only, not to the CLI or a queue worker. A package that declares an entry point in the
  `mosaic.sequence_heads` group (its name the head's name, its object a `HeadSpec`)
  gives `head` an installed head that every process with the package finds. A fitted
  network predicts on `device` when CUDA is available there and on the CPU otherwise
  (`apply_device` `auto`; `cpu` or `cuda` force one), at `n_threads` threads.
  `perspective` (an int, unset by default) on pair input predicts that perspective alone:
  the other series cost no network pass and the output holds only its rows, which
  `evaluate-labels` and `tune-threshold` read with the same `perspective`. Unset, the run
  keeps its run id.
  `init_from` (`{"step": <id>}`) starts the fit from another `sequence-classifier` run's
  network and standardization. The head, its options other than `dropout` and `columns`
  must match, the labels may contain a subset of its classes, and the fit is refused
  when that run, or one it started from, trained on an entry this run withholds.
  Where no step of a recipe fits that run, give its `run_id`: a warm start is itself a
  fit, so an `init_from` naming only the feature is then refused.
  `probability-ensemble` averages or blends the `prob_<class>` columns of classifier
  runs: `weights` is `uniform`, a list, or `fit`, which chooses them on the members'
  out-of-fold probabilities and refuses a member fitted without `cv_folds`. It writes
  the members' fold table when they all have the same one, so an average of
  cross-validated runs can be a member of a blend. A list or `uniform` weights fit nothing,
  so those members need no fold table, and mixed members are averaged without one.
  `multi-head-classifier` (`[deep-learning]`, GPU worker) trains one network for
  behaviors that overlap on `multi_label_v1` labels, with a `category` per entry (from
  the group prefix, a column or none) and `heads` per category or shared. It writes a
  `prob_<behavior>` column per behavior, a `category` column and, on pairs, self rows
  (`id2` and `perspective` of `-1`). Its `head` is the network. To tune, apply or score
  one behavior, set `head` (the behavior) and `head_category` on `tune-threshold` and on
  a one-member `probability-ensemble`, with `default_class` 0, then `evaluate-labels`
  with `classes: [1]`. `blend: "behaviors"` on `probability-ensemble` averages
  multi-head runs behavior by behavior, such as seeds.
- `feral` trains a video classifier from a `templates` run and a `labels` kind, not
  from paths, and reads its videos from its input step, whose crops are `mp4v` clips
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-feral/).
- `hidra` runs HiDRA's pretrained mouse heads without labels (Linux; `hidra-predict` in
  its own environment, located by `MOSAIC_HIDRA_BIN`; weights fetched once). It needs
  `keypoint_map` and `heads`, and a scale: `pix_per_cm`, or each entry's media
  calibration when it is unset. It takes two to four mice per arena and one frame
  rate, and writes `prob_<action>__<lab>` and `call_<action>__<lab>` per ordered pair
  (https://ecodylicscience.github.io/mosaic/guides/analysis/hidra/).
- Per-keypoint movement in the body frame comes from `keypoint-kinematics` with
  `heading` for the animal itself, and from `pair-keypoints` for its partner, whose
  keypoints and velocities it places in the focal's frame. `pair-egocentric` averages
  the keypoints it selects into one center per animal.
- A pair row is keyed `(frame, id1, id2)`: `id1` is the focal and `id2` the other.
  `perspective` is derived from the ids, 0 when `id1` is the lower id and 1 on the
  mirror row, and `-1` with an `id2` of `-1` on a `multi-head-classifier` self row. Keep
  the column beside the ids: mosaic reads it as part of a row's identity.
- `pair-egocentric`, `pair-position`, `approach-avoidance` and `pair-posedistance-pca`
  write no row for a frame where either animal has no row after cleaning, and report
  the loss. `interpolation.keep_untracked_frames: true` keeps a frame while one animal
  is tracked: the untracked animal's values are interpolated linearly across the gap,
  and each animal gets a 0 or 1 tracked column (`A_tracked` and `B_tracked`, or
  `id1_tracked` and `id2_tracked`). A sequence model then cuts its runs only where
  neither animal is tracked, and reads the flags when it reads every payload column.
  A fit that lists `columns` has to name them. `pair-posedistance-pca` fits on the
  frames where both are tracked. Unset, run ids and output are unchanged.
- `individual-wavelet` gives each individual the log power of the columns `cols` names
  at `n_freq` frequencies from `f_min` to `f_max`. Wavelets of speeds and signed
  velocities (`keypoint-kinematics`) improved a classifier on CalMS21, and wavelets of
  posture PCs did not. The band should suit the frame rate and the behavior: 0.5 to 15
  Hz served 30 fps mouse video, and the default is 0.2 to 5 Hz. A pair model reads
  individual wavelets through a join to pair rows. A dropout (a missing frame or a NaN,
  such as a keypoint the tracker lost) blanks each frequency for half its wavelet's
  support on each side: about 40 s at 0.2 Hz and 1.6 s at 5 Hz with the default wavelet.
  Raising `f_min` shortens it. `method: motionmapper` with `omega0` (5 in MotionMapper)
  computes MotionMapper's Morlet log amplitude for either wavelet feature, and a NaN or a
  missing frame then blanks about 32 s at 0.2 Hz and 1.3 s at 5 Hz on each side. A table
  that holds only every n-th frame (a tracker's `frame_step`, a decimated media variant) is
  all NaN in either wavelet feature, which logs a warning: run `resample-tracks` first and
  compute the features from that variant. `edge: reflect` mirrors each series at its ends instead of
  padding with zeros and changes only rows within that reach of an end. Set
  `kernel: fourier` only to match results made with the Fourier form of the transform
  (mosaic before 0.29.0); near half the frame rate its values read the whole series,
  `edge` and a missing value reach farther, and `series: "recording"` refuses it
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-sequence-networks/).
- Set `series: "recording"` on `arhmm` or `individual-wavelet` when the data is a
  divided recording (the sequences of a continuous group). A state or a coefficient then
  does not depend on where the recording was cut. The default `"entry"` keeps every run
  id and output, and a run of a divided entry under it prints a note that its result
  depends on the cut. Under `"recording"` the wavelet reads each individual on the frame
  axis of the recording part (the sequences between breaks). A frame the individual
  lacks is missing, and a coefficient whose support covers one is NaN. An `arhmm` run is
  a stretch of consecutive rows with finite inputs. A missing frame, a non-finite input
  and a part's end each end it, the run does not fill a value in, and a run of `n_lags`
  rows or fewer is left out of the fit and stays without a state. The fit and the apply
  print the rows left out per reason, the model bundle records the fit's counts as
  `excluded`, and each applied entry prints how many of its rows lack a state. A pose
  table with per-keypoint NaNs or dropped frames forms many short runs.
  `resample-tracks` puts dropped frames on a regular grid as rows of NaN and does not
  fill a hole. Fill the holes before `arhmm`, for example with `max_gap` on
  `pose-egocentric` or with `movement-filter-interpolate`, or keep `"entry"`. The step
  reads the sequences that its windows and runs cover, those outside its scope included.
  It refuses, naming the cause, sequences of one part sharing or restarting frame
  numbers, sequences with different steps, a table without `frame`, and `overlap_frames`
  (validation reports that at `run.overlap_frames`). It refuses too when an upstream run
  without a readable `params.json` is missing a sequence of a divided recording the step
  reads, since the step cannot tell an edge from an absent sequence. Run the upstream
  step again so that it writes its `params.json`, or run the step under `"entry"`. When
  the upstream run was asked for a sequence and has not written an output of it, the
  entries that read it fail with an `entry_error` naming it and the run ends `partial`.
  Compute that upstream sequence, or run the step under `"entry"`. A sequence outside
  the upstream run's scope ends the part like a break. A cached entry recomputes when a
  sequence it read changes, is added or has a break filled, and `mosaic status`,
  `mosaic pipeline plan` and `Pipeline.run` report it stale. Suppose an entry stopped at
  an upstream run's edge sequence X. Once X is asked of that run, the entry recomputes,
  whether or not the run has X yet. Until the upstream computes X, the recompute fails
  with an `entry_error` naming X, and the run reports `partial`. When that upstream
  run's `params.json` cannot be read, status reports the entry stale. An
  `overlap_frames` run drifts with its neighbors the same way
  (https://ecodylicscience.github.io/mosaic/concepts/features/#reading-an-individuals-series-across-a-recording).
- A label of `-1` means unlabeled: no annotation covers the row. Templates leave it
  out and scoring drops and counts it. Never read it as a class. A pair row takes the
  label of its own direction, so a CalMS21 label marks only the resident-focal row.

### Custom features

- A custom feature must be deterministic, with typed Pydantic parameters:
  https://ecodylicscience.github.io/mosaic/guides/analysis/write-your-own-feature/.
- A package installed in the environment can declare features in the entry point group
  `mosaic.features`. Their names are `<namespace>__<name>`, such as `acme__tail-beat`,
  and every command and recipe takes them as it takes a built-in's. A process without
  the package refuses the name. The refusal names the group, and why the entry point
  was refused when it was. Restart a running MCP server after installing a package.
- A feature that the CLI, a recipe or a queue worker must run, or a measure no step type
  computes, is a definition stored in the dataset: a Python file declaring the feature
  class, whose `name` is the definition's name, stored with `mosaic features define
  <name> <file.py> -m <manifest>` (from Python, `define_feature(ds, name, source_bytes)`
  in `mosaic.core.pipeline.definitions.define`). Code that several definitions share
  goes in helper files, each imported relatively (`from .excursions import X`) and
  given with `--helper excursions.py`, once per file (Python: `helpers={"excursions":
  bytes}`). Each version keeps a copy of them, so after an edit define each feature
  again. `mosaic features helpers -m <manifest>` lists which versions use which file.
  A definition with helpers is stored through the CLI or Python, not through
  `manage_dataset`. A recipe step's `feature` and `mosaic
  run --feature` then name `def:<name>`, or `def:<name>@<digest>` for one version (12 to
  64 hex characters, which `mosaic features list --manifest <manifest>` shows). A bare
  `def:<name>` is the current version when the recipe is planned, and the plan pins its
  digest. Defining the same files again reuses their version, other files add one, and
  each version gives different run ids. `mosaic features list`, `mosaic features
  describe` and `mosaic pipeline validate` know the dataset's definitions only with
  `--manifest`. Do not edit `feature_definitions/` by hand. The rules for the code
  follow. A check at definition tests them as far as it can and lists every finding in a
  refusal. The author keeps the version bump, determinism in `apply` and the
  environments that other machines run in:
  - relative imports for the helper files given with it and absolute imports for
    everything else (`mosaic.behavior.feature_library.helpers`), importing only what
    the environment has, without `register_feature`. Every helper given must be
    imported, its name is its file's stem in lowercase, digits and `_`, no global of
    the feature's file takes that name, the feature class stays in the feature's file,
    and the files hold at most 1 MiB together;
  - `series_columns` and `iter_series` imported from `mosaic.core.individuals`, which
    declares them (`mosaic.behavior.feature_library.helpers` no longer exports them):
    `from mosaic.core.individuals import iter_series, series_columns`;
  - deterministic at import and in `apply`, with `version` bumped when the meaning of
    the output changes;
  - `parallelizable`, `scope_dependent`, `accepts_overlap`, `emits`, `consumed_roots`,
    `fits` and `costly_fit` as class constants, set outside `__init__`, and
    `temporal_reach` an int or `None`;
  - `track_spaces` as a class constant when the feature reads tracks, since an
    undeclared one computes in `image_px` and `plane_cm` only and a plan over
    world-frame tracks refuses it with `schema_family_mismatch`, which `define` cannot
    see. Use `frozenset({"world_m"})` for a feature that reads `Z`, and
    `frozenset(TRACK_SPACES)` (`mosaic.core.spaces`) only for one whose result does not
    depend on the units or on the number of axes, or one with a `dimensions` param that
    refuses a table of the other kind when it runs, through `refuse_dimension_mismatch`
    (`mosaic.behavior.feature_library.helpers`);
  - params with a default on every field, typed from scalars, `Literal`, `list`,
    `tuple`, `dict` with `str` keys, unions of these, toolkit config models such as
    `PoseConfig` and models defined in the definition's files from the same types, with
    `Declared` and constraints at the top level of a field (`Annotated[list[str] | None,
    Declared(...)]`) and no `Result`, `ArtifactSpec` or labels field, except a run
    reference and `model` (both below). A class that fits declares `fits = True`;
  - a param's label, if it has one, as `Declared(..., descriptive_name="...")`: two to
    five words in sentence case, at most 40 characters, without the unit or a closing
    period. It is for a client that draws a form: the params schema publishes it as
    `x-mosaic-descriptive-name`, and a client without support for it shows the field's
    name. The parameter table of `mosaic features describe` adds a `name` column when a
    field has a label, and a param row of the MCP server then has a `descriptive_name`.
    The label is part of the files, and adding one makes a new version, as
    any edit does. A label inherited from a toolkit `Params` appears only in versions
    defined after the toolkit has it. A sidecar with a label has format version 4 or
    later, which an older toolkit refuses;
  - a param's suggested values, if it has some, as `Declared(..., examples=[...])`.
    `Field(examples=...)` is refused. A sidecar with examples needs version 4 too;
  - to extend a built-in feature, subclass its class and its `Params` and add only what
    changes. The guide on writing a feature lists the built-ins that pass the checks, such
    as `EgocentricCrop`; the others are refused for a validator, a reference to another
    run or a type that a definition may not declare;
  - no `focus_parameters` on a params class. A definition that sets it in one of its
    files is refused;
  - no validator, serializer, computed field, alias, `model_config`, `model_post_init`
    or `__init__` on a params model;
  - `TrackInputs` as the inputs class for a feature that reads `X` and `Y`, and
    `Inputs[TrackInput | Result]` (the template's) otherwise, so the feature reads
    tracks, another feature's output or both. A recipe refuses a `TrackInputs` class
    after a feature that writes no `X` and `Y`, such as `keypoint-kinematics`;
  - to read another run's table, a top-level params field (not `model`) typed
    `Result | None = None`, as `bouts: Annotated[Result | None, Declared(...)] = None`.
    A recipe names a step that has inputs or reads camera views,
    `"params": {"bouts": {"step": "bouts"}}`, and elsewhere the value is
    `{"feature": "<storage>", "run_id": "<run id>"}`.
    `dependency_lookups["bouts"]` maps `(group, sequence)` to the parquet file of that
    entry in the run, and lacks an entry without a row. The table is not merged with the
    inputs. Its frames must be those of the camera that the step's inputs are of,
    because two cameras count their frames apart: the plan states a caution at
    `params.<field>` where they differ (a table of `align-views` is on the frames of its
    `reference_camera`). `apply` reads the table of the entry it computes and of no
    other, and `fit` the tables of its stream, because a row records the referred row of
    its entry alone. With `overlap_frames` or a series read, look up the table by each
    row's `group` and `sequence`, and do not let the output of one entry depend on marks
    made on another entry's rows: a change of that entry's table is not noticed. State
    in the table's docstring whether a bout's `stop` frame is included. A step without
    inputs may not name a run (`definition_invalid`; give the step an input or leave the
    field unset). A reference without a run id, to an absent run or to a run without
    output (a run over neither inputs nor camera views is one) is refused with
    `definition_reference_missing` (`unpinned`, candidates in `detail.candidates`;
    `missing`; `no_output`), and an entry without a row while a features link is offline
    with `link_unreachable`. A referred run computed again recomputes the entries whose
    tables changed and makes a fit over them again. An entry to compute whose referred
    file is gone fails, and a fit over it stops. A built-in's reference is not checked
    for a changed table. A toolkit older than this refuses the definition;
  - to apply its own fit in a later step, a feature that sets `fits = True` declares
    `model: Annotated[DefinitionModel | None, Declared(...)] = None`
    (`mosaic.core.pipeline.types`) and reads the fit's state in `load_state` from
    `artifact_paths.get("model", run_root)`. The recipe fits in one step and names it
    as `model` in another, `"params": {"model": {"step": "fit"}}`, both over the same
    inputs. A step given a `model` applies it, and a `load_state` that reads
    `run_root` alone is refused with `definition_model_refused` (`not_loaded`). Params
    written by hand name the fit's run id, `{"feature": "def.<name>__from__<inputs>",
    "run_id": "<run id>"}`, the fit's storage folder. A `model` without a run id is
    refused with `definition_model_missing` (`unpinned`) and its `detail.candidates`
    list the fits of the version. A fit of another version is refused with
    `definition_model_refused` (`other_version`): fit again, or pin the step to
    `def:<name>@<digest>`. `load_state` reads only the files `save_state` wrote: a
    digest of those files recomputes the apply's entries when a fit is written again
    under the same run id. A fit over some entries sets `scope_dependent = True`. Its
    run id then names them and differs from the run id of a fit over every entry.

  A definition is Python that runs with the privileges of whoever runs a step naming it,
  with no sandbox. Planning, validation and every other read import none of it. `mosaic
  pipeline verify` imports the pinned version of each `def:` step it refits, as a run
  does, and a step loads only that step's definition at its pinned version. Read
  `feature_definitions/<name>/<date>_<digest>.py`, and every file in
  `<date>_<digest>/` beside it, before running a dataset's definition that the user did
  not write. Definitions are unavailable to a `Dataset` built in code
  with roots that omit `feature_definitions`.

## Trackers, pose models and annotations

Start at https://ecodylicscience.github.io/mosaic/guides/tracking/run-a-tracker/ and
https://ecodylicscience.github.io/mosaic/guides/tracking/train-a-pose-model/.

- Tracker settings are `--set key=value`, and `mosaic tracking describe <kind> --json`
  lists them.
- A sequence that several synchronized cameras recorded is one entry, and a tracker or
  an `infer-*` op reads one camera of it per run. Name the camera with the `camera`
  setting (`--set camera=<serial>` on `mosaic track`, `"camera"` in the `--params` of
  `mosaic run`), as the media index's `camera` cell names it. Unset, a direct run
  fails such an entry with `camera_required`, which names its cameras; ask the user
  which to track. A recipe needs no `camera`: the plan copies the step per camera (see
  Pipelines and inventory). A run whose scope names an entry that lacks the camera
  fails it with `camera_absent`, and an unscoped run leaves it out. Each camera gives a
  run id and a tracks variant of its own, on its own frames, so name the variant that a
  feature reads with `tracks_run_id` (`--tracks-run-id`). The overlay, the crops,
  `scale-to-cm`, `hidra` and `feral` over a sequence video use the camera of the
  tracks. The overlay, the crops and `feral` fail such an entry with `camera_unknown`
  when no single camera is known for its coordinates, and the message says what to
  change. `preprocess` and `extract-frames` write every camera
  (https://ecodylicscience.github.io/mosaic/concepts/tracks/#several-cameras).
- Tracks from before the `camera` setting name no camera on such an entry. A read that
  names no variant leaves them out and says so: a feature run in `entries_unmatched`, a
  plan in a caution, `list_sequences` in `tracks_note`, `mosaic pipeline run`, `submit` and
  `score` and the tool `submit_pipeline` in `unknown_camera`, `mosaic pipeline verify`,
  `input-size` and `settle` on standard error. A verified step's reason names the
  entries that it did not compare. `mosaic pipeline status` does not show them later.
  `mosaic describe --json` and `describe_dataset` list them in `cameras_unknown`. Tracks
  that `resample-tracks`, `assign-arenas` or `assign-identities` made from such tracks
  are left out when the entry has no other variant to read; beside one, such as the
  moved one, the read refuses: name the variant. Reconcile does not move them: run the
  op again over the moved or tracked-again variant (`source_tracks_run_id`). Tell the
  user when you see the report. Until then, a plan of a recipe tracks such an entry
  again, once per camera. The remedy is `mosaic reconcile --apply`, before any
  feature. Propose it with its dry run first, and run no `mosaic reindex` or `mosaic
  sweep-tracking` before it: they can remove the records that tell the camera, and a
  variant can then move to the wrong camera or has to be tracked again. The dry run
  names on standard error each scoring whose revisions link a variant that moves. Before
  the apply, a new revision of that scoring has to link the new id beside the old one,
  or its labels map to no tracks. The app that wrote the scoring saves it, or
  `write_scoring_revision` with the events of every sequence, as the page below shows. A
  variant that it reports as `identity_shift_recompute` to track again is tracked once
  per camera with `--set camera=<serial>` (`"camera"` in the `--params` of an `infer-*`
  op), `--entries` naming the entries of several cameras, and its old settings. Name the
  variant that a feature then reads with `--tracks-run-id`. Update the ids of moved
  variants in scripts, `source_tracks_run_id`, the `tracks_run_id` of `convert-labels`,
  `bind` and `pins` from the `--json` report, and read its `errors`: the command exits 0
  with them, and running it again finishes the pass. In Python, call
  `mosaic.tracking.register_ops()` before `ds.reconcile`. Details:
  https://ecodylicscience.github.io/mosaic/guides/pipelines/keep-organized/#tracks-of-several-cameras-that-name-none.
- TRex detects with YOLO unless `detect_type` says otherwise, and refuses that without
  a `detect_model`, a `train-pose` or `train-points` run id or weights path. State
  `detect_type=background_subtraction` when the user has no detection model. Unset,
  `track_max_speed` is a quarter of the video width per second, in the units of
  `cm_per_pixel`, so a video converted without a scale allows a quarter of its width in
  pixels per second. Give the number of animals as `max_tracks` (and `max_instances` to
  cap detections) for SLEAP, and as `track_max_individuals` for TRex. `max_tracks` needs
  no `candidates_method` beside it: unset, that resolves to `local_queues`.
- A browser cannot play an imgstore. `mosaic run --kind transcode --params
  '{"target": "playback"}'` writes one mp4 for each store, or each division of one, and
  links it as that row's playback file. The `analysis` target refuses a store, which
  mosaic reads directly. `mosaic inventory` counts a store without a playback file
  under `needs_transcode:image_store`.
- TRex, SLEAP and Lightning Pose read one file. A multi-clip entry or an imgstore
  needs an `export-joined` or `export-store` run first. A join is labeled at its first
  clip's frame rate. For another label, make a variant with `preprocess`, params
  `{"steps": [], "codec": "h264", "fps": <rate>}` (the default `av1` is refused without
  steps), and name it in the tracker's `media`. Under a label that is not the recording
  rate, the tracker's per-second columns are dropped
  ([parameters](https://ecodylicscience.github.io/mosaic/reference/ops/#preprocess)).
  Before a tracker, an `infer-*` op, `extract-frames` or `preprocess`, run `mosaic
  prerequisites` with the `--kind`, `--params` and scope flags of its `mosaic run`
  command. For `mosaic track <kind>`, pass `--kind <kind>` and give its `--set`
  settings as one `--params` object, such as `--params '{"media": "<run_id>"}'`. Of a
  tracker's settings, the verb reads only `media` and `camera`, so name the camera of
  an entry of several. It prints the runs that the op needs, in order, each with its
  command, then each refused entry with its cause, and then the command of the op. It
  does not run them, and `--json` prints the same as one object. A run that lacks a
  join or an export stops and names the command. After an upgrade changes the join
  recipe, re-join and then run `mosaic prune-joined --apply`.
- A YOLO or POLO model runs at the number in `imgsz` in the `ultralytics` tracker,
  `infer-pose`, `infer-points` and `predict-frames`. Under `"auto"`, the default, it
  runs at the size recorded with the mosaic training of a model named by its training
  run id, and at 640 for any other model, a weights path included. A number in `imgsz`
  must be above 0. A run made at the old default of 640 on a model trained at another
  size is repeated with `imgsz` 640, which gives its old `run_id`. A model trained at
  640 keeps its `run_id`.
- A media variant (a cropped, trimmed or re-encoded copy, from the `preprocess` op) is
  tracked by passing its run id as `media` (`--set media=<run_id>`). Its tracks are
  published in the source video's pixels and frames. Do not add crop offsets. A frame
  window cannot be combined with `media`.
- A `sleap` run is silent while it predicts, so it allows each entry
  `max(idle_timeout, s_per_frame x frames)` of silence, with 0.05 s per frame on a GPU
  and 1 s on a CPU (`device` `cpu`, or `auto` where no CUDA device is visible). The
  timeout error names the frames, the per-frame budget, the device and `idle_timeout`.
  Raise `idle_timeout` on a slower device.
- `input_scale` and `runtime="tensorrt"` make a `sleap` run faster, and each
  has a refusal beside it
  (https://ecodylicscience.github.io/mosaic/guides/tracking/run-a-tracker/#faster-sleap-inference).
  Each choice changes what the model computes and makes a new variant. Tell the
  user, and compare it with `runtime="checkpoint"`, the default.
  - `input_scale` takes one model, and a top-down pair refuses it. For a faster
    pair, train the centroid model with `train-sleap`'s `input_scale`
    (https://ecodylicscience.github.io/mosaic/guides/tracking/train-a-pose-model/#settings-of-each-head).
    `train-sleap`'s `filters` and `filters_rate` set a unet's width. They are refused
    with `base_model`, `convnext` and `swint`.
  - `export-sleap` stores a model, or a centroid then centered-instance pair,
    as ONNX, the portable form that a TensorRT engine is built from, and
    `runtime="onnx"` runs it through ONNX Runtime. Do not claim a speed for it.
    It needs `input_height` and `input_width`, the size of the media that the
    run reads. It bakes in `peak_threshold`, `max_instances` and `input_scale`.
    A `sleap` run with `runtime="onnx"` or `"tensorrt"` names the export by run
    id. It refuses another `peak_threshold`, a `max_instances` above the
    export's, an `input_scale`, frames of another size and a `runtime` that
    does not match the model. sleap-nn marks its export experimental. Tell the
    user to check an export's results against `runtime="checkpoint"` before
    relying on them. Do not quote an accuracy or a speed.
  - With sleap-nn below 0.4.0, the scaled frame height and width must be
    multiples of each model's `max_stride`, and a frame that fails is refused.
    Crop or pad the media. The instance `crop_size` of a top-down pair, scaled
    by the centered-instance model's scale, must be a multiple of its
    `max_stride` too. Train the centered-instance model again with such a
    `crop_size` in `sleap_overrides`. `runtime="checkpoint"` runs either case
    as it is.
  - `runtime="tensorrt"` needs an NVIDIA GPU, `sleap-nn[export-gpu,tensorrt]`
    and, below sleap-nn 0.4, TensorRT 10. `precision` is `fp32` or `fp16`. The
    run refuses `fp16` on a card without fast fp16, `bf16`, and `cpu` or `mps`.
    The engine is built at the first entry that predicts. It is cached in
    `MOSAIC_SLEAP_ENGINE_CACHE`, outside the dataset and outside every run id.
    Two builds of one engine can differ in the last digits.
  - `export-sleap` and `train-sleap` refuse sleap-nn 0.4.0 and later, its
    pre-releases included.
- A `sleap` run whose only model is a centroid model publishes a table of one
  keypoint.
- `train-sleap` needs a `head` and refuses a request without one. Use `single_instance`
  when every labeled frame holds at most one animal, the `centroid` and
  `centered_instance` pair otherwise, and `bottomup` for one model of many animals.
  `suggested_sleap_heads` in `mosaic.tracking.sleap.training` gives the choice from the
  most animals on one labeled frame. A `centered_instance` or `multi_class_topdown`
  model is the second half of a top-down model. A `sleap` run refuses one with no
  `centroid` model before it starts, so train a `centroid` model beside it and give the
  centroid run first.
- A pose head's unset `rotation` (180 degrees), `input_scale`, `filters`, `filters_rate`,
  `max_stride` and `output_stride` take the values of SLEAP's profile for the head, so
  state them only to change them. A fine-tune takes its unset `input_scale`, `filters`,
  `filters_rate`, `max_stride` and `output_stride` from its `base_model`'s training
  configuration, and `rotation` still fills from the profile. The run refuses an `output_stride` above
  `max_stride`, a `max_stride` below a stride the heads need, and an override of the
  backbone `output_stride` in `sleap_overrides`. A request that omits the fields and
  one that states the profile's values name one run.
- `train-pose` and `train-points` rotate by up to 180 degrees through their default
  `augmentation` of `standard`. `"augmentation": null` trains without rotation.
  `extract-frames` samples 20 frames by `kmeans` when it is given no `method` or
  `n_frames`.
- A `sleap` model list that ends in an embedding model (a `train-sleap` run with
  `head=embedding`) is an embedding run. It tracks by appearance and writes an appearance
  table, `tracks/<variant>/appearance/<entry>.parquet`, beside each tracks table. Set
  `features=embeddings`, `scoring_method=cosine_sim` and `candidates_method=local_queues`
  yourself, since the run refuses other values. It needs sleap-nn 0.3.5 or later.
  `prepare-embedding-data` cuts the training windows from an earlier `sleap` run, with
  `train_entries` and `val_entries` that share no recording. It writes `.slp` shards under
  `train/` and `val/` of a `labels` directory, which `train-sleap` trains on through the
  run id. A write needs temporary disk about the size of one entry's planned frames as
  PNG. `train-sleap` with `head=embedding` refuses scopes and labels it cannot train, and
  `global_id` needs the user's declaration that track names are global, which you do not
  set for them. Its typed fields `batch_size`, `backbone_size`, `pretrained_backbone`,
  `stem_stride`, `max_stride`, `optimizer`, `learning_rate`, `ensure_grayscale` and
  `cache_images` default to the settings that trained the four-mice embedding model
  (batch 64, stem stride 4, AdamW). Set them there rather than in `sleap_overrides`,
  and set `ensure_grayscale=true` for grayscale video. On an embedding head
  `batch_size` sets the validation batch; the training batch is the objective's
  `groups_per_batch` times `samples_per_group` crops.
- Lightning Pose cannot decode AV1. Give it a variant made with `"codec": "h264"`.
  `mosaic prerequisites --kind litpose` plans that variant and names it in `media`.
- Frame extraction is `mosaic run --kind extract-frames`, or the function
  `mosaic.tracking.extract_frames(ds, params)`, which is not a `Dataset` method and
  takes an `ExtractFramesParams` from `mosaic.tracking.frame_extraction`. Its
  `exclude` keeps already annotated frames out of a `uniform` or `kmeans` sample.
  Listed and excluded indices are checked against each camera's own length, and are
  refused for a camera with a clip whose frames were never counted until
  `mosaic reprobe-media --apply` has counted them.
- `select-frames` proposes frames from a tracks variant (jumps, low confidence,
  missing keypoints, duplicates, fewer animals than expected). It reads only a variant
  that a tracker or an infer op published from the full media, and refuses a converted,
  resampled or trimmed one. Extract its frames with method `list`, using the
  `extract-frames.params.json` it writes in its run directory.
- `predict-frames` runs trained models on the frames of an extraction run
  (`frames_run_id`). Name each model by its run id, and a SLEAP top-down pair as two
  ids, the centroid run and then the centered-instance run. `score-predictions`
  scores the prediction runs of one model against annotation sets. It leaves out the
  frames the model trained or validated on, and `keypoint_map` maps the model's
  keypoints onto the scored pose. Read the results with
  `mosaic.tracking.frame_predictions.read`.
- `prepare-training-data` takes `holdout`, annotation sets kept out of training for
  evaluation. With target `sleap`, a test share above 0 removes about that share of the
  frames from training, so use 0 when a hold-out serves evaluation. `train-sleap`'s
  `base_model` fine-tunes an earlier run.
- `prepare-training-data` splits by recording by default: every sequence of a divided
  recording falls in one split, and so does the hold-out's recording. Keep that default
  for a divided recording, because `"split_by": "sequence"` lets its hours straddle the
  split. A revision records each frame's divided recording when the set is saved, so
  declare the continuous group before that save. A set saved before the declaration
  splits by sequence until it is saved again.
- Annotation revisions (`labels_raw/keypoints/<set>/rev<N>/`) are immutable. A changed
  save becomes a new revision, and an edited revision is refused.
- A DeepLabCut or Lightning Pose label file (`CollectedData_<scorer>.csv` or `.h5`,
  Lightning Pose's `CollectedData.csv`) is read by `read_deeplabcut_labels` in
  `mosaic.core.annotations.readers`, then `widen` and `write_keypoint_set_revision` save
  it as a revision. A multi-animal file's unique bodyparts are refused unless
  `drop_unique_bodyparts=True`, and `image_root` says where the images are
  (https://ecodylicscience.github.io/mosaic/guides/tracking/train-a-pose-model/#save-annotations-as-revisions).
  Predictions are not labels: the `deeplabcut` track converter reads those.
- Refer to a model by its run id. To use a model trained in another dataset, link that
  dataset with `mosaic links add --provides models`. Do not pass a path into its
  `models/`. `mosaic models provenance <run_id>` shows what a model was trained on.
  A model that must live in another dataset, such as a library, is copied there with
  `copy_run_root`
  (https://ecodylicscience.github.io/mosaic/guides/tracking/train-a-pose-model/#use-the-model-from-any-dataset).
- A hand-corrected track set becomes source data through `promote_correction`, as
  https://ecodylicscience.github.io/mosaic/guides/tracking/import/ describes.
  Promote a corrected Tracktor table as `tracktor_corrected_tsv`: `promote_correction`
  refuses a raw `tracktor_raw_csv` table and names that format, because the raw table
  needs the corrected one beside it.

## Pipelines and inventory

- To consolidate a finished analysis into a dataset, or to pick up one that a dataset
  holds, follow the skill `consolidate-into-mosaic`, which `mosaic agent install` writes
  to `.claude/skills/consolidate-into-mosaic/SKILL.md`.
- A recipe is a JSON file of steps
  (https://ecodylicscience.github.io/mosaic/guides/pipelines/chain-steps/). Run
  `mosaic pipeline validate`, then `plan`, then `run`. From Python,
  `run_pipeline(ds, load_recipe("recipe.json"))`.
  `mosaic pipeline show --recipe @recipe.json` lists a recipe's steps and edges and opens
  no dataset. Add `--diagram recipe.png` to draw it as an indented tree of the steps,
  each named by its feature slug or op kind, for a person to read. An agent reads the
  graph from `--json`.
- To run a step over part of a recording, give the feature step a time window in
  seconds, `{"id": "nn", "type": "feature", "feature": "nearest-neighbor",
  "run": {"filter_start_time": 0, "filter_end_time": 300}}` for the first 300 s. The
  window keeps the rows whose `time` is in `[start, end)` and needs no frame rate, so
  it works on a table that dropped frames or on a dataset with no `fps_default`. The
  run id carries the bounds as seconds. `filter_start_frame` and `filter_end_frame`
  filter on `frame` instead, and one boundary takes one of the two.
- Exit code 65 is a refusal, with a named reason (`"reason"` under `--json`). Python
  raises `Refusal`, or `StepRefused` for a pipeline step. Fix the cause. Only
  `coverage_shortfall` is answered with `--allow-partial` (`allow_partial=True`), and
  only once the user accepts results over fewer entries. Details:
  https://ecodylicscience.github.io/mosaic/concepts/pipelines/.
- A failed external tool's message quotes the start and the end of each output stream
  and says how many characters it left out. When the cause is not in it, read the file
  that `tool_log` of `mosaic runs --json`, `error.tool_log` of `mosaic status --json`
  and `error.tool_log` of each entry in `mosaic runs errors --json` name. It sits
  beside the run-log and keeps both streams whole.
- Reason `run_root_held`: another execution is fitting or training the same run. Wait
  for the holder that `detail` names to end (`mosaic runs` lists it), then rerun, which
  reuses its result. Run `mosaic release` only for a holder that is dead, and never
  delete the claim marker by hand. A claim file that cannot be read reads as held by a
  live run; `mosaic release --force` removes it.
- Reason `execution_running`: another process is running the same `--execution-id`.
  The job waited the liveness window for it, wrote nothing to the run-log, and took no
  lock. Wait for that process to end (`mosaic status --execution-id ID`), then rerun the
  same command, which takes over a claim whose process is gone. Give a second job an
  id of its own. A process that was suspended past the window and resumed after
  another took its claim stops by itself and writes no further line, so the run-log
  after the taker's `started` is the taker's. When the process is gone and every
  rerun is still refused (a process killed while it took the claim over, or while it
  released its own, leaves the claim standing), run
  `mosaic release --execution-id ID` on the host that ran it:
  it frees the id's process claim, the export claims it holds under `media/claims`
  and its run roots, and refuses a claim of another host. It also refuses a claim of
  another container on this host and a claim of a process that still runs, and
  `--force` releases either once you know that process is gone. A restarted
  container has a new pid namespace, so `--force` is how its predecessor's claim is
  released.
- Reason `link_unreachable`: a training could not learn whether a linked dataset
  already holds its run, because a link that provides `models` is offline. No training
  output was written. Bring the linked dataset's disk or mount back, then rerun, which
  reuses a run that the link finished. `--allow-partial` does not answer it.
- Reason `subset_refused`: a step refused a probe or a named subset of its entries,
  with a `cause` of `scope_dependent`, `op_step`, `stand_in`, `unread`, `refit` or
  `outside_target`. Run the step whole instead.
- Reason `linked_fit_drifted`: a fit this step reads is stored in a linked dataset, and
  the inputs it read have changed here (`detail` gives `link_id`, `moved`, `dropped` and
  `refitted`). The run wrote to neither dataset. Ask the user whether to fit it again
  into this dataset with `--refit`, or in the linked dataset. A definition with neither
  `fits = True` nor `scope_dependent = True` is not fitted by `--refit`: ask the user
  whether to declare `fits = True`, which makes a new version.
- Reason `gpu_card_not_leased`: a GPU step of a local request is given one card, and its
  `device` names another (`1`, `cuda:1`) or several (`0,1`). Set `device` to `0` or
  `cuda`, or leave it unset. `0` names the card the step was given. `--allow-partial`
  does not answer it.
- A step given a fitted `model` (`arhmm`, `kpms`, `vame`, the identity models,
  `lightning-action`) applies it to each entry alone, so its scope is not in its run id
  and a wider request is the same run. The crop identity models only load it: their
  tables copy their input, and no step applies one or corrects tracks with one.
  `assign-identities` instead applies an appearance model to tracks. `evaluate-labels`
  takes several inputs over disjoint entries and scores them as one, and the plan
  refuses inputs asked for the same entry. `extract-templates`,
  `extract-labeled-templates`, `fit-label-map` and a `pair-posedistance-pca` without a
  `model` still hash the entries they cover, so scope them to the training groups once.
- A step that applies a model saves none, so never name it as another step's `model` or
  `init_from`: name the step or run that fitted. Validation and the plan report a
  problem at `params.model`, and a run is refused with `definition_model_refused`
  (`is_apply`), which every built-in shares with definitions. The message names the fit.
  For a `feral` run that applied `model_dir`, pass the same `model_dir`.
- Name the run of a `model` or `init_from`: `{"step": <id>}` where a recipe holds the
  fit step, else its `run_id`, or from Python the model artifact's
  `from_result(result)`. One that gives only the feature is refused with
  `definition_model_missing` (`unpinned`, fits in `detail.candidates`) when the storage
  holds more than one fit, or when its latest run is an apply. One fit is still taken.
  Calls that name only the feature therefore break at the second fit, and a warm start
  is a second fit. Cameras share one storage, so two fitted cameras are two fits, and
  `{"step": ...}` gives each camera its own. Do not pick a fit from the list for the
  user: show them the candidates. A notebook `Pipeline` with such a step raises from
  `status()`, `load()`, `clean()` and `run()`.
- `assign-identities` relabels a `sleap` embedding run's variant with named individuals,
  taken from reference tracks the user names (at least two identities). The new variant
  and its source both contain every entry. Every later step names the new variant
  with `tracks_run_id` (`--tracks-run-id`), or it stops. Name an individual across
  entries by the `identity` column. A negative `id` marks an unassigned tracklet.
  It is numbered within its entry and means nothing across entries.
- `mosaic pipeline verify --manifest <manifest> --recipe <recipe>` (with the
  `--step-scope` you ran, if any: a recipe `scope` applies without one, from today's
  roles and tags) fits each fitting step of a finished recipe again in a scratch
  directory and compares it with the stored run. It exits 1 on a difference and when it
  compared nothing, and it writes nothing to the dataset. Features that train a network
  match exactly on CPU at one thread count and otherwise within `--atol`. `--step <id>`
  (repeatable) verifies only the steps named, and `--n-threads` (1 by default) bounds the
  threads of every BLAS and OpenMP library while a step is fitted. Propose it to
  the user to check a result reproduces, and run it only when they ask.
- `mosaic inventory` reports what exists, with coverage and a status such as `partial`
  or `complete-but-drifted`. A fit whose inputs changed reads `complete-but-drifted`
  over every entry of its run, and `inventory show` prints a `Refit:` line with what
  changed. `mosaic pipeline run` recomputes a drifted feature step's moved entries and
  serves the rest, and fits a drifted fit again. A recipe step that finds no rows for an
  entry that already has a result keeps that result and fails with
  `coverage_shortfall` naming it. `--allow-partial` goes on with the earlier result, so
  ask the user before you pass it. `mosaic runs` and `mosaic status` report attempts.
  A feature run is measured over the entries it was asked for, and
  `complete` means it has all of them. A classifier applied through a step scope to the
  test groups is complete when it has the test groups. A run invoked without a scope was
  asked for every entry, and reads `partial` once the dataset gains a sequence.
- On a dataset with several cameras, the inventory also lists `untracked_cameras`, the
  cameras that no tracker or inference op has tracked, and `cameras_unknown`, the
  entries with such tracks that record no camera. One of these is `resolved` once every
  camera has tracks of the same op at the same or a later version with every setting
  that the old tracks record equal, `source_tracks_run_id` aside. A default
  `infer-points` 0.5 run does not resolve 0.4: add `"dor": 0.3`. `mosaic inventory
  --json` lists both whole. `get_inventory` gives their totals
  (`untracked_cameras_total`, `cameras_unknown_total`) and names 20 of each in a
  listing, none under `ref`. Narrow by `entries` to see the others.
- Conversion is a recipe step: `convert-tracks` and `convert-labels` with
  `source_format`. Scan the sources first. A feature reads the converted tracks through
  `"tracks": {"step": <id>}` and the converted labels through
  `"labels": {"step": <id>}`, which may add `"remap": {"2": 0}`, `"mask": [3]` and
  `"behavior": "sniff"`. After a conversion stopped part way (a killed run),
  `plan_recipe` shows the `convert-tracks` step short by the raw files left, and
  submitting again converts only those. A request whose driver died reads `orphaned` and
  does not block the new one.
- To import some entries of a source, run the op with a scope instead of converting
  every entry or making a second dataset: `mosaic run --kind convert-tracks --params
  '{"source_format": "..."}'` takes `--entries`, `--groups`, `--sequences` and
  `--scope`, read against the raw sources, so it works with no media and with media
  that covers only some entries. A scope that names no raw entry is refused. A recipe
  step narrows the same way through a step scope or the request's scope.
  `params_by_format` gives each format its own converter settings, including a format
  whose files do not merge; a format it does not name takes only the top-level
  settings, and a named format's entry overrides them.
- A train/test split is one request: step scopes narrow single steps. A recipe writes it
  on the steps, `"scope": {"roles": ["train"]}` or `"scope": {"sequence_tags":
  {"quality": ["good"]}}`. The roles are `train`, `test` and `sealed`, a `label` tag
  takes `[]`, and `roles` with `sequence_tags` combine with AND. `--step-scope
  'fit={"groups": ["train"]}'` writes it for one request, replacing the step's `scope`.
  The plan resolves the names, a submitted request keeps the resolved groups or entries,
  and mosaic 0.35.0 is the first version that reads `scope`. Scope the step that fits
  (`templates` for a classifier), not those above it. `STEP={}` covers the whole request
  scope, `<step>@<camera>` only narrows within a recipe scope, and a step bound or
  pinned to a run takes no scope. A step reading another through `inputs` or `tracks`
  must be narrowed to entries the other covers; a params reference such as `templates`,
  `label_map` or `model` need not be. The held-out guard knows roles and no tags: a test
  set that only a tag marks is unprotected, and a recipe that scopes the scoring by a
  tag and forgets the fit trains on it without a sign. Only `pipeline plan` and
  `plan_recipe` show the cautions on step scopes. Plan first. To project every group
  onto a `pair-posedistance-pca` basis fitted on the training groups, add a second step
  of that feature with `"model": {"step": "<fit step>", "pattern": "model.joblib"}` and
  the fit's other params.
- When the dataset gives groups roles (`splits`), the plan refuses a step that fits on
  the entries it covers, such as `extract-templates`, `extract-labeled-templates`,
  `fit-label-map`, `arhmm`, `kpms`, `vame` or the identity models (`fits` in
  `describe_step_types`), when they include a `test` or `sealed` group. Scope it to the
  `train` groups, and apply what it fitted to the others through the params reference
  as above. A scope-free fitter such as `xgboost` is held to the same rule by its
  templates step. A plan over the whole dataset names the groups it covers and their
  roles in its cautions: narrow it before you submit.
- A `sealed` group is scored once, by the user, and its labels stay outside the dataset.
  Data added after your fits is scored with `mosaic pipeline score --manifest <manifest>
  --recipe <recipe> --heldout <file> --answers <answers.json> --out <dir>`, which works
  on a copy of the dataset, lists the models it could not score under `unscored` in its
  `--json` report, and exits 1 with `RUN IDS CHANGED` when adding the data would
  fit a step of your recipe again. Propose it, and run it only when the user asks. Give
  `--step-scope` for each scope that the run replaced or narrowed (a recipe `scope`
  applies without one), the raw format's source options (`--src-format`,
  `--multi-sequences-per-file`, `--group-from`, `--patterns`, `--labels-path`) and the
  evaluation protocol (`--perspective`, `--average-over`); see `mosaic pipeline score
  --help`. To find out beforehand, call `plan_recipe` with
  `assume_added: [group]`: its cautions name the steps that would refit, the steps
  that would only re-score, and the recipe-scoped steps that the group would not join,
  for none of its recordings matches their roles and tags. A `test` group that is already
  in the dataset is scored with an `evaluate-labels` step narrowed to it, once. An
  `evaluate-labels` step that reads a sealed group asks the user to confirm
  (`score_sealed`).
- A recipe whose tracker or `infer-*` step leaves `camera` unset plans that step once
  per camera, `<step>@<camera>`, over the entries that list several cameras, and as
  `<step>` over the entries of one. The steps that read it are copied the same way, and
  so is a feature step without a `tracks` reference whose entries hold one variant per
  camera of one tracking recipe. The recipe file does not change. Set `camera` in a
  step to read one camera. `step_scopes` and `refit` take the step's id, for every
  copy, or `<step>@<camera>`; `bind` and `pins` take `<step>@<camera>` only. Step ids
  may not contain `@`.
  Details: https://ecodylicscience.github.io/mosaic/concepts/tracks/#cameras-in-a-recipe.
- A `views` param (`align-views`) takes `{"step": "<id>", "cameras": "all"}` or a list
  of cameras, and its step runs once. A plan cautions when the media index lists no
  such camera of an entry: the run fails that entry `view_missing`, and a step below
  that depends on its scope is then refused `coverage_shortfall`. Leave the entry out
  with a step scope, or pass `allow_partial`. A scoring takes no `allow_partial`, so
  leave it out with step scopes of the lined-up step and every step that reads it when
  the classifier is to be scored.
- A recipe with per-camera steps is scored once per name and camera, and no figure is
  averaged over cameras. Labels name no camera. Report only the camera the labels were
  made on, unless they hold for every camera. A camera whose evaluation does not finish,
  also when it lost one entry, gets no score: a warning names it, the others are scored,
  and the command exits 0. It fails when no evaluation finished, or when the request
  itself is refused. A fit that was not planned before, such as for a camera that only
  the held-out entries have, stops the scoring as a moved run id does.
- A scoring's `warnings` name the entries that a step lost. A lost entry with an earlier
  result is scored from that result, so report it with the score.

## Reading results with labels

- A frame or row that no annotation covers takes the background class of its label file
  where it has one, such as `none` (`0`) of a BORIS conversion, and is trained and
  scored as that class. In a file without one, in a `multi_label_v1` file and in a
  revision it is unlabeled, `-1`, and not class 0: scores and templates leave it out and
  count it. Labels attach to rows: a pair row takes the label of its own direction, so a
  CalMS21 label labels the resident-focal row only. A table without ids aligns by frame
  alone, and a label file that holds a pair in one direction with its first id the
  larger and no mirrored event is refused over it, naming the file and the events. A
  `labels` array of more than one dimension is refused too.
- `remap` (`{"2": 0}`, a class id of the label file to the id every step reads) and
  `mask` (`[3]`, class ids whose frames become unlabeled) go on `labels`, also in a
  `labels` step reference. They apply to every entry a step reads. Give them to each
  step that reads the labels, as a classifier's templates and `evaluate-labels` do. When
  they are set, `tune-threshold`, a fitted-weight `probability-ensemble` and
  `evaluate-labels` refuse a truth class their input has no `prob_<class>` column for
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-score-and-evaluate/).
- A `multi_label_v1` file (`sleap_slp_events` with `layout: "multi_label"` and
  `directed: "both"`) stores behaviors that overlap, each scored on the pairs its
  annotator chose. A step reads one behavior of it through `behavior` on `labels`, also
  in a `labels` step reference: `1` where the behavior happens, `0` where it was scored
  as absent, `-1` elsewhere. Without `behavior`, a reader of frames refuses the file
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-score-and-evaluate/#select-one-behavior-of-a-multi-label-file).
- A behavior scoring that the platform saved is read as revisions of the `behavior`
  label series, with no `convert-labels` step. The `labels` value is `{"kind":
  "behavior", "revisions": [{"key": "<scoring id>"}], "categories": [<ids>]}`
  (`GroundTruthLabelsSource` with `revisions`). A reference without `revision` reads the
  latest indexed one when the request is planned, and the submitted request keeps it
  (`Request.scoring_revisions`, `Plan.scorings_read`). A plan compares results with the
  revision it reads and the inventory with the latest, so a step can read complete in a
  plan and `complete-but-drifted` in the inventory. `categories` lists interval
  categories by the API's ids, and unset reads all of them. Twelve features read
  revisions: `calibrate-probabilities`, `evaluate-labels`, `event-response`,
  `extract-labeled-templates`, `fit-label-map`, `label-statistics`, `lightning-action`,
  `multi-head-classifier`, `overlay`, `probability-ensemble`, `sequence-classifier` and
  `tune-threshold`. `mosaic pipeline catalog --json` lists the fields that take the form
  as `revision_fields`, and `feral` and `label-predictions` refuse it. Per frame, a class
  id is a category id, `0` is a frame inside an individual's scored span that no event
  covers, and `-1` is unlabeled. `behavior` (an interval category's name) or
  `multi-head-classifier` reads bouts as `multi_label_v1` does. The links of one tracks
  variant place the events on tracked objects. Where only the step's `tracks` input
  holds more than one, name one with `tracks_run_id`. A step that joins runs or camera
  views of several variants is refused: read the scoring before the join, with one
  classifier per camera and `align-views` over the classifiers, with `ids="shared"`
  where an id names the same animal in every camera, or use converted labels. A scoring
  revision cannot label lined-up rows. In Python, `load_values(ds, [...,
  GroundTruthLabelsSource(revisions=(LabelRevisionRef(key="7"),))], tracks_run_id=...)`
  reads them too
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-scoring-revisions/).
- Draw ground truth under an `overlay` step with its `labels` param, a labels source of
  a converted kind (`{"kind": "behavior"}` is the default) or of scoring revisions;
  `labels: null` draws none. The overlay draws one class per frame, so the source's
  `behavior`, `remap` and `mask` are not set. `label_kind` is gone. An entry without
  labels is drawn without them and a warning
  (https://ecodylicscience.github.io/mosaic/guides/media/render-a-video/).
- Score a classifier or a clustering with an `evaluate-labels` step, narrowed to the
  held-out groups. Set `perspective` on pair output (`0`, `"pooled"` or
  `"mean_probabilities"`), and `average_over` to leave a catch-all class such as
  `other` out of the macro F1. It writes `metrics.json` in its run directory
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-score-and-evaluate/).
  It scores a labeled row that the classifier's output lacks as a miss
  (`n_unpredicted`), so a model gains nothing by dropping frames, and `unpredicted: "skip"`
  scores the predicted rows alone. `metrics: ["average_precision"]`
  adds each class's step-wise average precision and its mean over `average_over`
  (`mean_average_precision`) from the `prob_<class>` columns, with intervals under
  `bootstrap`. It is refused in `clusters` mode and over an input with no `prob_`
  columns. Narrow the step to the held-out groups, so that a
  labeled entry with no output counts in full. `tune-threshold` takes the same
  `unpredicted` setting.
- A SLEAP labels file's behavior bouts convert with `convert-labels`
  (`source_format: "sleap_slp_events"`, kind `behavior`,
  `pip install "mosaic-behavior[sleap-io]"`). `classes` names the behaviors (ids 1 to K,
  0 is `none`) or unions of them, and `directed` is `"pair"` or `"self"`, or `"both"`
  with `layout: "multi_label"`. A union that sets `"absent": "allow"` converts files
  that lack some of its members, which then have no bouts there, so one recipe covers
  recordings that each annotate a subset; a scored union of which the file holds no
  member is still refused. Where `scored_key` names the provenance key that lists the
  annotated `agent,target,action` triplets, a row is labeled only when every class is
  scored on it, and every other row is unlabeled (`-1`) and read by no fit or score.
  `events_key` reads the bouts from a provenance list of
  `[agent, target, action, start_frame, stop_frame]` rows (stop exclusive) in place of
  the file's events, and `missing_events: "events"` reads a file that lacks that key
  from its own events. A package (`.pkg.slp`) is read as the `.slp` it packages and
  `x.pkg.slp` is sequence `x`; a source holding `x.slp` beside it scans both and
  `convert-labels` refuses the shared entry unless `--exclude-patterns '*.pkg.slp'`
  keeps one, and a file of several videos is refused
  (https://ecodylicscience.github.io/mosaic/guides/analysis/import-labels/#sleap-labels-files).
- A CalMS21 file names its classes per sequence in `metadata.vocab`. `convert-labels`
  with `source_format: "calms21_npy"` (the `.npy` files) or `"calms21_json"` (the `.json`
  files) converts the Task 1 and Task 2 sequences into the `behavior` kind (`attack` 0,
  `investigation` 1, `mount` 2, `other_interaction` 3). A Task 3 sequence labels one
  behavior beside `other`, so convert it with the behavior as the kind (`approach`, for
  one) and give a feature's `labels` that kind. A kind that no sequence of the selected
  files belongs to is refused while it holds no labels
  (https://ecodylicscience.github.io/mosaic/guides/analysis/import-labels/).
- To score predictions made outside mosaic, or one annotator against another, convert a
  per-frame file with `convert-labels` (`source_format: "predictions_table"`, kind
  `predictions`) and read it onto rows with `label-predictions`, which `evaluate-labels`,
  `tune-threshold` and `probability-ensemble` take as input. A `fold` column marks
  out-of-fold rows, and `evaluate-labels` reports `kappa` and, with `bootstrap`, intervals
  over sequences
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-score-and-evaluate/#score-predictions-made-outside-mosaic).
- For a clustering, `fit-label-map` on the training groups fits the cluster to
  behavior map that `evaluate-labels` applies to the test groups through
  `label_map`. Without one, its accuracy is the purity of the scored rows, and the
  report's `label_map_source` reads `scored_rows`: report it as purity, not as a
  held-out score. `weighting: "class_balanced"` keeps a common behavior from taking
  every cluster, which leaves a rare one at F1 0.
- To compare classifier settings without spending the test groups, set `cv_folds` on
  `xgboost` and `test_fraction: 0` on the labeled templates, and scope both and
  `evaluate-labels` to the training groups: that score is the pooled out-of-fold one.
  For the final score widen the same `xgboost` step to the test groups, which is the
  same run, and keep the labeled templates on the training groups. Widening a
  `sequence-classifier`, `lightning-action` or fitted-weight `probability-ensemble` step
  is the same run too: their `templates` run (or the members' folds) names the training
  set, so the wider request fits nothing again and computes only the new entries. Ask
  the first request over a scope that contains the training entries. A fit is fitted
  again under its run id when a training entry is converted again from changed sources.
  It fits over the training entries, whatever the request's scope, and the steps that
  apply it recompute. Change a parameter to fit under a new run id. `fit_scope.json`
  lists the entries of the templates run and leaves out the request's. The score is not
  nested, and a fold is whole sequences unless `cv_unit` is `block`
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-cross-validation/).
- When several training sequences come from one animal, session or recording, set
  `cv_group_by` on `xgboost`, `sequence-classifier` or `lightning-action`: a mapping
  from an entry (`group:sequence`, or a bare sequence) to a tie key or a list of them.
  Training entries that share a key, directly or through a chain, fall into one fold, so
  `cv_folds` is at most the number of ties. Take the keys from the sequence tags in
  mosaic-api. It needs `cv_folds` and the sequence unit.
- The sequences of a declared continuous group are the divisions of one recording and
  always fall in one fold, so `cv_folds` is at most the number of recordings and
  undivided entries. The run sets `cv_continuous_groups` itself, and it is empty
  without a divided recording in the training set.
- With one training sequence there is nothing to hold out, and `cv_folds` refuses it. Set
  `cv_unit: "block"` on `xgboost`, `sequence-classifier` or `lightning-action`: each
  sequence is cut into `cv_blocks_per_sequence` blocks of frames, a fold holds blocks
  out, and `cv_folds.parquet` has a row per block with `start` and `stop`. Set
  `cv_gap_frames` to the longest window above the classifier. The plan refuses a gap
  shorter than the `temporal_reach` the steps above declare, and cautions on a step that
  declares none while the gap is 0 or short of what is known. `xgboost` needs templates
  from `extract-labeled-templates` 0.7, which moves the run id of every classifier built
  on them. Version 0.8 adds the `labeled_rows` column to the provenance, which
  `sequence-classifier` and `multi-head-classifier` check against the memory before they
  collect runs, and moves the run id of every templates run and of each classifier built
  on one again.
- Choose a decision threshold on the out-of-fold probabilities, never on the test groups:
  `tune-threshold` over a classifier fitted with `cv_folds`, then a one-member
  `probability-ensemble` over the same classifier with `decision_threshold: {"step":
  "<tune>"}`. The report `tune_report.json` gives `plain` (optimistic) and `nested` scores,
  and `warnings` when a cut is the lowest or highest `grid` value, which is the edge of what
  was tried and not a tuned value. The default class takes threshold 1.0, and a class left
  out of `classes` has 0
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-thresholds-and-blends/).
- `calibrate-probabilities` fits a Platt (`method` `platt`, the default) or isotonic map per
  class on the out-of-fold `prob_<class>` of a classifier or ensemble fitted with
  `cv_folds`, and writes calibrated probabilities. A row of fold `k` is calibrated by the
  maps fitted on the other folds. It copies the input's folds, so `tune-threshold`,
  `smooth-probabilities` and `probability-ensemble` take its output as they take a
  classifier's. `calibration_report.json` gives the Brier score before and after
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-thresholds-and-blends/).
- `smooth-probabilities` smooths a classifier's `prob_<class>` over consecutive frames
  (`method` `gaussian`, `median` or `none`) and merges bouts shorter than
  `min_bout_frames`. It keeps the input's folds and refuses a frame step other than 1.
  Tuned thresholds apply only with `method: "none"`, over the step they were tuned on:
  classifier, smoothing, `tune-threshold` over the smoothing step, then a `method:
  "none"` step over the smoothing step with `decision_threshold: {"step": "<tune>"}`
  (https://ecodylicscience.github.io/mosaic/guides/analysis/classifier-thresholds-and-blends/).
- Each output row of `evaluate-labels` carries `tp_<class>`, `fp_<class>` and
  `fn_<class>`. `mosaic.core.evaluation` pools them (`pool_entry_counts`), bootstraps
  over sequences from them (`bootstrap_sequences`, with a required `random_state`;
  `bootstrap_average_precision` does the same from rows, for average precision),
  and combines the reports of separate runs (`pool_reports`, `aggregate_reports`).
  In a recipe, give one `evaluate-labels` step several inputs over disjoint entries,
  such as a cross-validated run over the training groups and an applied one over the
  test groups, and it reports their union with the pooled counts of one run.
- In Python, `load_values(ds, [ResultColumn(...), GroundTruthLabelsSource()])` gives
  each row its label, and `labels_run_id=` picks a labels variant when the dataset
  holds two. In a recipe, a step that reads labels of a kind is refused with
  `variant_ambiguous` while an entry holds two labeled variants of it. Name one for
  the request with `labels_run_ids={"behavior": "<variant>"}` (`submit_request`,
  `run_pipeline`; `--labels-run-id behavior=<variant>` on `mosaic pipeline plan`,
  `submit` and `run`; `labels_run_ids` on `plan_recipe` and `submit_pipeline`), or
  point the step's `labels` at the `convert-labels` step that writes it.
- To fit or score on a run's columns in your own code, do not read the parquet files.
  `load_run_matrix(ds, result, columns="prob_*", perspective=0, scope=...)` returns
  `.index` (group, sequence, frame, `time` when the run writes it, and id or
  id1/id2/perspective), `.values` (float32, one row per row of the index) and
  `.columns`, in order of group and sequence. A text column is not a value, and a
  refusal names it. It refuses a run that is not finished, an entry of the scope the
  run lacks, and a read too large for the memory, and the message says how to narrow
  it. Pass `allow_partial=True` only once the user accepts results over fewer
  entries, and report `.entries` as what was read: `.finished` is then False for a run
  that lost entries, and `.missing` lists only the scope's entries that have no file.
  It carries no labels, so take those from `align_predictions_to_labels`.
- To compare groups, such as strains or sexes, reduce the run to one row per entry or
  individual with `sequence-aggregate` or `individual-aggregate`. Keep the labels with
  `keep_columns`, and list `"tracks"` after the feature's output among the inputs for a
  label of the tracks table (a pair-level feature cannot take it). A tag of the
  dataset's sequence tags reaches the rows through a `sequence-tag-columns` step whose
  `fields` name it, listed among the inputs. The step reads any input, a summary or a
  pair table as well as tracks, and copies the input's key columns (`frame`, `time`,
  `group`, `sequence`, `id`, `id1`, `id2`, `perspective`, `arena`, `bin_start`,
  `bin_end`) where it has them. A plan refuses a field named like a key column that its
  input always has, and cautions where a declared input may have one, and the run then
  fails each entry whose input has it. Rename it in `field_renames`. A tag edit
  recomputes the entries whose named tags changed and the steps that read them. A later
  step splits by the tag with `subgroup_col`, or keeps it with `keep_columns`
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#what-the-library-holds).
  Then call `summarize_run` in Python, `mosaic summarize --json`, or `preview_output`
  with `mode: "summary"`, with `by`, `where` and `tests`. It refuses a run of one row
  per frame. Individuals of one recording are not independent replicates of a
  recording-level key such as a strain, so read `n_entries` beside `n_rows`. A `where`
  string, on the command line or in the MCP call, also matches an integer, float or
  boolean key where its text reads as one (`"1"`, `"true"`, `"True"`). A JSON number
  matches an integer or float key, and a JSON boolean a boolean key. A design of
  hundreds of groups exceeds an MCP result, so read it through the CLI or Python. Mixed
  models and factorial designs are not in mosaic: do them in your own code over
  `load_run_matrix`
  (https://ecodylicscience.github.io/mosaic/guides/analysis/features/#summaries-across-entries).

## Mosaic's MCP tools

When your client offers mosaic's MCP tools (`mosaic agent serve`), use them for the work
they cover (https://ecodylicscience.github.io/mosaic/agents/). A user whose client lacks
them registers the server with `mosaic agent install --mcp` for Claude Code, in the
project directory, or `mosaic agent install --desktop` for Claude Desktop
(https://ecodylicscience.github.io/mosaic/try-with-claude/).

- Find step types with `describe_step_types`, which lists them by category with a
  summary each, or with a query. Search by the measure's common name first, since step
  types carry keywords. Then call it with `names=[...]` for the params of the ones you
  choose, and `detail: "summary"` for the columns they read and write. A param with
  `help_card` has a help card: read `mosaic://help/<help_card>` before you propose a
  value. `lane` shortens
  the listing to the step types of one queue, such as `feature-compute`. It is no test
  of what the host can run: the `transcode` lane (`preprocess`, `transcode`,
  `export-store`, `export-joined`) and `tracks` also run without a GPU, so search
  without `lane` before deciding that no step type fits. A query with several words
  lists the step types that have every word, or when none does, those that have some,
  with the most words first; the result's `unmatched_words` names the words no step type
  has. When no word of the query matches a step type (the result's `hint` says so),
  write a feature definition: `manage_dataset` with `define_feature` where the server
  allows it, otherwise propose `mosaic features define` to the user.
- A dataset that is not ready says so in `describe_dataset`'s `next_steps`. Where the
  server allows it, `manage_dataset` creates a dataset (`create`, a `path` inside the
  server's dataset roots), declares raw files (`add_source` with `kind`, `path` inside
  its source roots, and for tracks `patterns` and `src_format`), indexes them (`scan`),
  sets tags (`set_tags`) and imports or lists the sequence tags (`import_sequence_tags`,
  `list_sequence_tags`). Creating and changing sources, and an import with `replace`,
  ask the user. Then plan a recipe that begins with `convert-tracks` (and
  `convert-labels`). A refusal with `roots_not_configured` means the user runs
  `mosaic init`, `mosaic sources add` and `mosaic scan` instead. Never try to change
  `splits`.
- Where the operator started the server with `--allow-feature-definitions` (or
  `allow_feature_definitions` in its configuration), `manage_dataset` with
  `define_feature` (`dataset`, `name`, and `source`, the file's text) stores a feature
  definition without asking, and a recipe then names `def:<name>` (see Running
  features). A refused source returns `definition_invalid` with its findings in
  `detail`. Pass `dataset` to `validate_recipe` and `suggest_steps` for a recipe sent
  whole that names a `def:` step. Without the flag the action, and every call that names
  a `def:` step, is refused with `feature_definitions_not_allowed`. Do not look for
  another route to run Python as the server. Tell the user the operator can start the
  server with the flag, which gives you what a shell gives. A definition stored after a
  plan moves its bare `def:` steps to the new version. A reviewed fingerprint then
  returns `conflict`. Plan again and show the user the new plan.
- Validate a recipe with `validate_recipe`, then plan it with `plan_recipe`. Show the
  user the plan and its `cautions` (a plan over the whole dataset, a step asked for more
  than 100 entries) and wait for their approval (with no user present, see the
  operator's hook below), then you may pass its fingerprint to `submit_pipeline`. Once
  the user approved a series of runs of a recipe, such as a sweep of one param, submit
  each change without `plan_fingerprint`: `submit_pipeline` then plans it in the same
  call, and still refuses with `confirmation_required` when a condition applies. Another
  request that finishes a step this plan shares, such as another run of a sweep, leaves
  a reviewed fingerprint valid. One that computes only some of a step's entries, or that
  changes a step's run or entries, makes `submit_pipeline` return `conflict`, and so
  does a run the plan reused that is removed after the review, by a cleanup, a
  retirement or by hand: the fingerprint names the steps the plan reuses, and the
  submission refuses when one of them is no longer complete. Pass the fingerprint back
  exactly as `plan_recipe` returned it. Plan again and show the user the new plan, or
  submit without a fingerprint, which plans in the same call. A cleanup always needs the
  reviewed plan's fingerprint. `open_requests` in the plan lists the requests the
  submission would meet: the running ones, of any recipe, that compute a run of this
  plan (the ones `open_duplicate` names), and the orphaned ones of this recipe, which
  `mosaic pipeline run --request` resumes. Each item's `recipe_digest` tells them apart.
  A plan with nothing left to compute lists no running request. The
  result counts the steps by status and lists the first three to compute
  (`first_steps`); `get_request_status` with `brief: false` lists every step.
- Validation cautions that a column such as `poseX*` or `Z` "may be missing from its
  merged input" while it cannot tell which tracks a feature reads. A feature step that
  names the step writing its tracks (`tracks: {"step": ...}`) reads that step's
  guarantee instead: the `convert-tracks` step of a converter that always writes
  keypoints (SLEAP, DeepLabCut, CalMS21, NWB pose, sDANNCE, LMT, the zebrafish 3-D
  workflow) guarantees the `pose` families and the columns of its schema, such as `Z`,
  and so does a `resample-tracks`, `assign-arenas` or `assign-identities` step whose
  `source_tracks_run_id` names it. A feature with no `tracks` step reads whichever
  variant each entry holds, and keeps the caution.
- A plan cautions where a step's output will or may lack a column that follows from a
  column of its input, such as `angvel` from `ANGLE`. The step runs and writes the rest.
  Tell the user, and add the step that writes the input column, as the caution says, if
  they need the missing one. `conditional_provides` of `describe_step_types` lists such
  columns with their conditions, beside `provides`. `validate_recipe` does not report
  this caution.
- A plan of about 40 steps or more is over the read limit. Plan it with `limit` (about
  25) and then `cursor`, the previous page's `next_cursor`, until `next_cursor` is
  empty, and show the user every page. Every page carries the whole plan's fingerprint;
  `problems`, `cautions` and the other plan-level blocks are on the first page only.
  With `estimate: true`, page with `limit` about 20.
- Before a costly fit, plan with `estimate: true`. While a step above the fit has work
  to do, the rows, calculated memory and time for the entries of the fit are blank. To
  get them without running the fit, submit, once the user agrees, a recipe that holds
  only the steps above it, with the same `entries`, variants, `pins` and `bind`, and the
  `step_entries` of the steps it keeps. Wait, then plan the full recipe again. The
  finished steps are cache hits when both recipes cover the same entries. A tracker, an
  `infer-*` step or a conversion elsewhere in the full recipe can add some, so name
  `entries` then. Check that the steps above the fit read `complete` before you submit.
- A step that reads as complete gets no estimate and no caution, even below a step that
  will change its input, although the run may then fit it again.
- A memory caution of an estimate means that the run would probably be refused for lack
  of memory on this machine. Act on it before you submit. Its advice changes what the
  step computes. Propose it to the user and plan again with what they accept, or tell
  the user to free memory or use a machine with more. The caution does not refuse the
  plan. A step without a caution can still be too large. Only a `calculated` figure
  warns. A `calculated` figure with `at_least` is a lower bound.
- `fit_seconds` is the time of the last fit. It is not scaled, and other settings can
  change it much. Say so when you report it, with `last_run.same_params`.
- `entries` takes `[group, sequence]` pairs, `{"entries": [...]}`, `{"groups": [...],
  "sequences": [...]}` or `{"selection": "<name>"}` (a saved selection, alone in its
  object), and `step_entries` narrows single steps by step id in the same forms. An item
  replaces the recipe `scope` of its step, and `<step>@<camera>` narrows within it.
  `null` under a step's own id removes the recipe scope and records nothing for a step
  without one. `null` under `<step>@<camera>` is an empty scope for that camera: the
  recipe scope still applies to it, with a caution where that takes entries out. An
  unknown step or camera is refused. `get_inventory` takes the same `entries`, and
  `preview_output` in `summary` mode takes `selection` in place of `groups`. Save a
  selection with `manage_dataset` `save_selection` before a dataset grows, and name it
  in every later plan, submission and read. The tool never deletes one. A step scope is
  intersected with `entries`. Leave `entries` unset when steps are scoped to different
  groups. Pass the same ones to `plan_recipe` and `submit_pipeline`, or the
  fingerprint will not match.
- Write a step repeated over seeds, behaviors or folds once with `repeat`:
  `{"id": "xgb_s{seed}", "repeat": {"seed": [1, 2, 3]}, ..., "params": {"random_state":
  "{seed}"}}` is three steps, and `{"step": "xgb_s{seed}", "repeat": {"seed": [1, 2, 3]}}`
  in `inputs` is three inputs. Names that move together, such as a behavior and its
  threshold, go in `zip` (equal-length lists, taken in lockstep) instead of `repeat`,
  which expands to every combination. Save a long recipe with `patch_recipe` (no
  `ops`), then pass `{"digest": "<digest>"}` as `recipe` to `validate_recipe` (with
  `dataset`), `plan_recipe` and `submit_pipeline`, and change it with `patch_recipe` ops
  (`add_step`, `remove_step`, `set_param`, `replace_step`), each returning a new digest.
  Planning saves nothing: a plan's `recipe_digest` names the recipe only once the dataset
  has saved it, as an inline `submit_pipeline` or a `patch_recipe` call with no `ops` does.
  A `patch_recipe` result omits the cautions the base recipe already held and counts them
  (`cautions_unchanged`); `validate_recipe` gives the full list.
  When the server has recipe roots, keep the recipe in a JSON file inside one instead,
  edit the file, and pass `{"path": "<file>"}` as `recipe`: one `submit_pipeline` call
  then runs an edited experiment. A refusal with `roots_not_configured` means the
  server has none, so use the digest form.
- To reclaim the runs of an earlier recipe that wrote to storages this one no longer
  names, call `plan_recipe` with `cleanup: "superseded"` and read `retirable`: name,
  digest, request ids and run count; `retirable` lists the eight newest, and
  `list_activity` shows the `recipe_digest` of any other request. Plan again with
  `retire: [digest]`, show the user `cleanup.retired_runs` and every entry of a step's
  `superseded` whose `retired` is set, and pass the same `retire` and the new
  fingerprint to `submit_pipeline`. A retirement lasts for that call, so repeat it each
  time. Retiring a recipe does not reclaim every run it wrote. The cleanup policy is the
  operator's and applies to a retired run as to any other: by default it keeps the
  newest superseded run of each storage, any run under 24 hours old, and every run of a
  feature that costs much to fit again. A run that stays has `removable` false and a
  `reason` in the plan. Report those runs and their reasons to the user, and do not
  remove them by other means.

### Results and confirmations

- A run's report, such as `evaluate-labels`' scores or the explained variance of a
  `pair-posedistance-pca` fit, is the resource
  `mosaic://dataset/{id}/artifacts/feature/{name}/{run_id}/report`. `preview_output` in
  entry mode shows one entry's rows and never the pooled metrics, so a client that does
  not read resources must get them from that report. A table the run declares, such as
  `confusion.parquet`, previews at `.../{run_id}/tables/{table}` (`?limit` sets the
  rows) and with `mosaic preview feature/{name}/{run_id} --table confusion.parquet`.
- A read returns at most 40,000 characters. A `result_too_large` error names the
  arguments that narrow the call. Narrow an entry preview with `columns` patterns
  (`W_*_f0`) and `max_columns`, and a summary with `where`, `columns` and `by`.
  `preview_output` also previews a labels variant (`labels-variant/<kind>/<run_id>`)
  with its events per class. An entry preview's `storage` is `source` for a tracks row
  that is converted each time it is read, and its `path` is then the raw file.
- This guide is also an MCP resource. `mosaic://guide` lists its parts. Read the list,
  then the one part you need, `mosaic://guide/{section}`.
- Set `confirm` only after the user agrees in the conversation to the conditions
  that the refusal lists.
- After `confirmation_unanswered`, `confirmation_declined` or
  `confirmation_unavailable` (a server over HTTP that does not take `confirm` from you),
  the call did not run.
  Stop and report the plan and the conditions. Do not call it again, or run the same
  work through the `mosaic` CLI, unless the user asks.
- Cancelling your own request asks nothing, unless a running step would lose its work: a
  training op, or a feature that runs in a runner process (`kpms`, `vame`). When that
  confirmation is declined or unanswered, stop and report; do not cancel another way.
- An operator who runs you unattended may approve conditions in advance with a hook
  (`mosaic agent confirm-hook`). With no user present, the hook is the approval. A
  condition it does not approve comes back declined or unanswered, and is the stop above.
- When the only condition is `open_duplicate`, the refusal names the open requests in
  its message and in `detail.duplicates`. Wait for them with
  `get_request_status(wait_seconds=45)` until each ends, then submit again. A request
  still open refuses the submission again. A refusal that lists another condition too
  is the stop above.

### Waiting, workers and memory

- Wait with `get_request_status(wait_seconds=45)`, which returns when a step or the
  request ends. It lists only the steps still running, not finished cleanly or waiting
  for a GPU card, and `brief: false` lists every step. A request reads `failed` as soon
  as a step failed and every step left to start depends on a failed one. Do not watch
  `driver_pid` (`kill -0`) or `tail` the driver log for progress: the log holds output
  for explaining a failure. When no step has started after a few waits, read
  `driver_log` once, because a driver that failed to start leaves the request
  `running`. For a request that reads `orphaned`, propose
  `mosaic pipeline run --manifest <manifest> --request <id>`, which resumes it.
- For a wait of minutes or hours, when you can run a background shell job, run
  `mosaic wait <request id> --manifest <manifest> --timeout 3600 --json` in the
  background, one job per request, instead of polling. Set `--timeout` a little past
  the time the work should take. Each job exits once, when its request ends, and
  wakes you with its verdict: exit 0 for `finished`, 1 for any other verdict, 124
  when the timeout runs out. A request whose driver failed to start stays `running`,
  so on 124 read `get_request_status`, and when no step has started, read
  `driver_log` once, then wait again or report. `--until any` with several ids ends
  at the first. Then read `list_activity` with `since` set to the `as_of` of your
  last read, which lists only the requests and attempts that changed after it.
- A long CLI command you run in the background, such as `mosaic scan` or a conversion,
  sends its progress and errors to stderr. Redirect both streams,
  `mosaic scan -m dataset.yaml > scan.log 2>&1`, and `tail` the log.
- A failed step ends only the branch below it. The steps below it are recorded
  failed with error type `ParentFailed`, whose `parent` names the failed step. The
  other steps still run. Answer the failed step. An ended request is not run again.
  Submit the recipe again once the failed step is answered. Its finished steps are
  cache hits.
- A step whose `liveness` reads `unknown` runs on another machine that cannot be
  checked. Ask the user whether its process still runs. Once they confirm it has
  exited, propose `mosaic cancel --manifest <manifest> --request <id>
  --assume-exited`, then submit the recipe again.
- Parallel workers: a `parallelizable` step can compute several entries at once. The
  conversion steps `convert-tracks` and `resample-tracks` are, and no other op is.
  `plan_recipe` reports the operator's limits, the host's processors, the memory limit
  that applies, and each step's `workers`. `submit_pipeline` takes `workers` and
  `parallel_mode`, never above those limits, and a request over one is refused with
  `parallel_limit`. A submission that names neither gets `workers` from the plan's
  parallel block, one per physical core the process may use (a container's CPU quota
  counts) unless the operator set another, in `thread` mode. Threads share one copy of the feature and speed up numpy and pandas work. Name
  `parallel_mode: process` for a step whose per-entry work is a Python loop, which holds
  the interpreter lock in threads, when the plan's parallel block has
  `allow_process_mode` true. Each process worker holds about one entry's tables of its
  own, so check that the memory available under the limit holds that per worker, and
  lower `workers` before a step runs out of memory.
- `workers` limits how many entries `xgboost` applies at once and not the threads of its
  fit. Its `n_jobs` defaults to every core and does not read the operator's
  `max_workers`. On a shared host set `n_jobs` in each `xgboost` step so that `n_jobs`
  times `workers` stays within the operator's `max_workers`. Setting it keeps the step's
  run id, since `n_jobs` is not hashed.
- An `xgboost` fit that the memory check refuses can bound its rows instead of redrawing
  the templates: `max_rows_per_class` keeps at most that many train rows of each class,
  drawn with `random_state`, and a class with fewer rows stays whole. The check, the
  `cv_folds` folds and every fit read the kept rows, so the cross-validation scores cover
  only them. `reports.json` gives each class's `available` and `kept` rows under
  `train_rows`. Unset, the run keeps its run id.
- Watch memory while a step runs: `get_request_status` reports each step's
  `peak_rss_bytes` and `min_available_bytes`. `peak_rss_bytes` is resident memory, which
  counts a page several workers map once for each. When a step ends with
  `WorkerProcessDied` or a memory-floor failure, or its peak nears the memory limit,
  halve `workers` or use `thread`, then submit the recipe again. Written entries are
  kept, because the worker count is not part of a run's identity. Do not retry at the
  same setting.
- Watch a long fit: `get_request_status` reports each step's `epoch_metrics`, the metrics
  of the latest epoch it reported. An `arhmm` fit names its `restart`, `iteration`,
  `n_iter` and `log_likelihood` there, so a log likelihood that stops moving shows a
  fit that has converged.
- `EntryOverMemoryLimit` depends on the entry and the memory limit, not on the worker
  count, so fewer workers fail the same way. Run the step again with a larger memory
  limit, or in thread mode when it ran in process mode, and tell the user which.
- Memory means the limit that applies: inside a container or a SLURM job, its cgroup's
  limit, otherwise the host's. The floor and `plan_recipe`'s memory figures follow it.
  For a run that must not be killed, the user can start it with `--admission-margin`
  (from 1 to 4, say 1.5) on the CLI, which alone runs one worker per physical core
  unless `--workers` names a count: an entry then starts beside others only when its
  predicted memory times the margin fits under the limit, and one predicted over the
  limit even alone ends the step with `EntryOverMemoryLimit`. The prediction counts the
  memory the kernel cannot reclaim, which is what the limit enforces, and not the page
  cache; where `/proc` is missing, as on macOS, it counts resident memory. It applies to
  feature steps only, not to `convert-tracks` or `resample-tracks`. It is off by default
  and is not a `submit_pipeline` argument. `mosaic run --probe` and `--step-entries`,
  and `read_run_cost`, are mosaic-queue's tools for sizing a job. Do not use them to
  tune a run.
- GPU cards: on a host with several cards, one user's requests that run at the same time
  take separate cards, one to each step on a GPU lane, the steps that raise the
  `gpu_lane` confirmation, unless its run and the runs of all its upstream steps were
  complete at submit. `xgboost` and `global-kmeans` join them with `device: cuda`.
  Requests of different users can take the same card. A request whose cards are all
  taken waits for a free one: `get_request_status` reports `waiting_for_gpu` on that
  step while its `status` stays empty, so do not cancel it for that. A step's `gpu_card`
  names the card it was given, and `device` `cuda` or `0` names it (see
  `gpu_card_not_leased` above). `mosaic pipeline run --recipe`, `verify` and `score`
  take no card: on a busy host, run the work as a request rather than beside GPU
  requests. A host that runs mosaic-queue GPU workers should not also run local GPU
  requests, because the two do not share cards. The operator may limit the cards with
  `gpu_cards`, which you cannot change.
- The tools delete nothing except superseded feature runs, and with `retire` the
  runs of recipes retired in that call, through `cleanup` on `submit_pipeline`, which
  the operator must allow and the user confirms. They do not
  overwrite, sweep, prune, reindex or change the manifest. Propose the `mosaic`
  command and let the user run it.

## Pitfalls

- **`IndexLockUnsupported`**: the filesystem refuses file locks, or a lock keeps failing
  with an unexpected errno such as `EIO`, or a write that takes an index lock (an index,
  the manifest, a selection and the like) is on a CIFS mount whose client caches. Keep
  the dataset on a disk that locks and declare the share as a source, or remount the
  CIFS share with `actimeo=0,closetimeo=0` on every machine that writes it. Where one
  machine alone writes the dataset and the mount cannot change,
  `MOSAIC_ALLOW_CACHING_MOUNT=1` in that machine's environment lets the write go ahead
  with a `CachingMountWarning`. Never set it for jobs on several machines. A job in
  attempt mode and a commit run on such a mount, except a job that updates the manifest
  (`convert-labels`, a write that divides a recording or the first conversion that
  leaves a tracks table unstored), which refuses before it does any work.
- **Several machines on one dataset**: a lock excludes other machines only when
  the filesystem enforces it across them, as GPFS does. A synced folder or an
  NFS volume mounted with `nolock` does not. On NFS with locking a machine can
  still read an older index than another machine wrote and drop that machine's
  rows without an error. Write such a dataset from one machine at a time, or
  run an array or any set of jobs on several machines in attempt mode: give
  every job of the set one `MOSAIC_ROWS_BATCH` name
  (`mosaic run --rows-batch NAME`, or a name of your own for an array), write
  the entries the set owes with `mosaic runs expect` (`--batch NAME`, and
  `--entries FILE` with one `[TASK<TAB>]GROUP:SEQUENCE` per line) before the
  first job, then run
  `mosaic runs commit -m dataset.yaml --batch NAME --expect-tasks N` after the
  last task of an array, or `--attempt EXECUTION_ID` once for each job of a set
  that is not an array, giving each job `--execution-id`. A commit of several
  jobs without that record refuses `expected_entries_missing`, and
  `mosaic runs expect` refuses `expected_entries_differ` for a batch that holds
  other entries. End an `sbatch` script with `exec mosaic run ...` and stop a
  run with `scancel --signal=TERM --batch JOBID`, so mosaic sees the signal and
  the run-log ends `cancelled`. Give a job that reads their results
  `--after-batch NAME`. The rows wait in `.mosaic/rows/` until the commit, so
  an index appears with its first committed rows. Read the commit's refusals
  (`expected_entries_missing`, `tasks_missing`, `rows_not_visible`), the
  following job's `parent_uncommitted`, and the commit's dropped entries before
  the next step. The commit lists each expected entry that has no row, no
  recorded failure and no `no_row`, with a reason (`not_reached`,
  `interrupted`, `held`, `row_lost`, `ended_without_row`, `collision`,
  `output_replaced`), and reads `partial`. A plain `mosaic run` after
  `--after-batch` prints those in its scope on standard error, lists them as
  `parents_dropped`, reads `partial`, and goes on
  (https://ecodylicscience.github.io/mosaic/dataset/#writers-on-several-machines).
  Attempt mode is experimental. A job whose execution id is the name of a batch
  of several jobs commits the batch alone, so give such a batch a name that is
  none of their execution ids. A late rename of an output is caught only for
  the entries a commit or a following job fences and checks by `output_digest`.
  A rerun of the batch waits for an entry that a job of the batch held and
  takes it over: at once when the holder's process is gone from the same host
  and boot or its run-log is closed, else after the holder's liveness window.
  It skips the entry as `held_by` only past that window plus the visibility
  limit, and skips at once an entry that a job of another batch holds.
- **A file that stays not visible**: on some network storage, such as an NFS
  mount that two servers serve, a new file stays hidden until its folder
  changes, and a longer visibility limit does not help. A job or a commit
  repairs this while it waits. A read-only verb or a dry run cannot. Propose
  creating and removing any file in that file's folder, which the user runs,
  then run the verb again.
- **A file that holds an older generation**: a job that plans waits for the
  newer version, up to the visibility limit, then refuses `parent_uncommitted`
  with the state `regressed` (a sizing verb, `index_unverified`), or raises
  `IndexGenerationStale`. Propose
  `mosaic runs commit -m dataset.yaml --repair INDEX`, which the user runs, and
  `--accept-current INDEX` for a file that a writer outside the scheme
  replaced. The verbs that only show the dataset read the file at once. A
  network mount tracks the first shared-mode write of an index, so every writer
  of one such dataset must run the same mosaic release, and an older release's
  write stops the others until `--accept-current`.
- **Mosaic is 0.x.** Interfaces, feature names and on-disk layouts may change. Record
  the `mosaic-behavior` version with every result, read the changelog
  (https://github.com/EcodylicScience/mosaic/blob/main/CHANGELOG.md) after an update,
  and run `mosaic reconcile` if it says an identifier moved. It removes no run directory
  and has no `--force`: a run it reports and leaves stays on disk, and every later pass
  reports it again until you remove it or recompute it. On a dataset with several
  cameras, run it after the upgrade that adds the `camera` setting, before any feature
  or recipe.
- **Two ffmpeg builds** in one environment crash a process at a different point each
  run (`Trace/BPT trap: 5`). On macOS every import also warns that `AVFFrameReceiver`
  is implemented twice, with or without a crash. Either symptom means the environment
  needs rebuilding as the installation page says. The exception is the Ultralytics and
  POLO environments: each holds two builds on purpose, so their warning on a Mac is
  expected.
- **`scan_media` failures** usually mean `ffprobe` is not on `PATH`.
- **Ultralytics and POLO** need two separate environments, and the point ops refuse an
  upstream Ultralytics build.
- **A point model's `X`/`Y` is the point it was trained on**, which is the body center
  only when the annotated point was. `convert-points` records the CVAT `label` of each
  class's points and refuses an export in which one class holds points of more than one
  label, so give each label its own class.

## Examples

The repository's `notebooks/` on GitHub are end-to-end examples that download their
data (https://ecodylicscience.github.io/mosaic/examples/). A pip install does not carry
them, so download one from the repository and run the copy in the user's project.

For a user who asks for sample data, `mosaic examples list` shows the example datasets
and `mosaic examples fetch NAME` downloads one into `~/mosaic-examples/NAME/` and prints
its manifest path. CalMS21's raw files load only with `MOSAIC_TRUST_PICKLED_FILES=1`,
which only the user sets (https://ecodylicscience.github.io/mosaic/try-with-claude/).
