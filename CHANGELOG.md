# Changelog

One entry per milestone of the hashing and data-consistency program, plus any
release that moves an identifier or a name on disk, saying what moved on the
surface another repository can observe. A paragraph to read instead of a diff to
interpret.

M0 and M1 predate this file; both carried their entry in the final commit
message of their branch, and for both the answer was **nothing**.

## 0.36.0: a whole dataset in one file, lined-up views of several cameras, and memory and time estimates in a plan

### A whole dataset in one file, with `mosaic export` and `mosaic import`

No run id, version or existing file changes. An export does not change the dataset. One
digest differs in the project file alone. It is the `output_digest` of a frames row,
when the export makes the absolute paths of its `run_info.json` relative.

Added:

- `mosaic export -m dataset.yaml --out ../NAME.mosaic` writes a dataset with all its
  files to one uncompressed archive, the raw files outside it included, below
  `imported/`. `--out` lies outside the dataset folder. `--dry-run` reports the contents
  of the file and every reason to refuse.
- `mosaic import ../NAME.mosaic --out FOLDER` checks the file and makes a dataset of it.
  The copy keeps the dataset's `uuid` and loses `managed_by`.
- `plan_export`, `export_dataset` and `import_dataset` in `mosaic.core.project_file`.
  Another program can add its own members with `records=` and unpack them with
  `records_to=`.
- A dataset that links another is not exported in this version.
- An export leaves out mosaic's own empty lock files, and exports every other file that
  ends in `.lock`. One lock file is left out although it is not empty:
  `.mosaic-example.lock`.
- An export refuses, as `unreadable`, a file or folder of the dataset that it cannot
  read. An import refuses, as `root_outside`, a manifest with a root outside the new
  dataset folder, and refuses, as `newer`, a file that a later mosaic wrote in a newer
  version, with the advice to update mosaic.
- `mosaic cancel --request <id> --record-only`, and `record_only` of `cancel_request`,
  record the unended steps of a request `cancelled` without signaling or looking up a
  process, for a request of a copy of a dataset. They refuse while the request's records
  are recent. `mosaic import` prints the command for each request that reads as running.

The [guide](https://ecodylicscience.github.io/mosaic/guides/pipelines/move-a-dataset/)
says what an export refuses.

Changed:

- `imported/` and `linked/` are folders that an export adds, marked with
  `.mosaic-project-file`. A source declared above a marked folder neither scans nor
  removes anything in it, and a source inside one overlaps no directory source above it.
  A folder of either name without the marker is scanned as before, and an export refuses
  it.
- A tracks or labels scan takes no file named `.mosaic-project-file` or
  `.mosaic-empty-folder`.
- A media scan no longer stops with `PermissionError` on a folder whose `metadata.yaml`
  it may not check. Such a folder is not read as an imgstore.
- `mosaic examples fetch` checks archive members with the same function as an import,
  and also refuses a member that reaches outside its folder through a link.

### Lined-up views of several cameras

No run id, feature version, op version or golden line of an existing feature moves. The
golden file gains the line of `align-views`.

New:

- The feature `align-views` (version 0.1) lines up the tables of several cameras of an
  entry on the frames of a reference camera by the camera clocks
  ([Line up several cameras](docs/guides/analysis/features.md#line-up-several-cameras)).
- `CameraViews`, `select_view_rows`, the `apply_views` hook and `Provides.view_columns`,
  for a feature that reads one table per camera. A recipe names the cameras with
  `{"step": ..., "cameras": ...}`. A client that reads `reference_fields` of the step
  catalog meets the new kind `views`.
- The reason `view_missing`, for an entry without the table of a camera, and the run-log
  event `views_unpaired`, which `align-views` writes.
- A `{"step": ...}` of a definition may name a step that reads camera views and no inputs.
- A run over views records each camera's run as `views[<camera>]` in `_resolved`, or
  each camera's tracks variant beside the other tracks edges, and compares the cells of
  each camera. A run of `align-views` writes `_output_frame_camera` to its
  `params.json`.
- Status reads report `entries_views_unpaired`, `views_unpaired` and
  `views_unpaired_has_more`, and `mosaic.runlog` exports `read_views_unpaired`.
- A run of `align-views` of a linked dataset serves as an input where the media of the
  cameras are not there.
- A plan states a caution at `params.<field>` where the run that a definition's step
  names holds a table on another camera's frames than the step's inputs.
- `mosaic pipeline score` warns of held-out entries that a step over views leaves out or
  that lack a camera, and of other entries without a camera that keep a score from
  being written, says when the scoring then ends without a score, and names the camera
  on whose frames the labels are read.
- A plan refuses, at `params.views`, a mapping that gives a camera the run or variant of
  another one, before any step runs. The run refused it only after the steps above were
  computed.
- A plan refuses `align-views` with `ids="per_view"` over views that certainly hold rows
  of individuals, at `params.ids`, before any step runs.
- Reading labels over rows outside the frames of the tracks that they were placed on
  issues one `UncoveredRowsWarning` (`mosaic.core.pipeline`), from `load_values` and
  from a feature run. Such rows read as the file's background class, as before.

Refused over views: a table of another camera than the one that names it, a view over a
run without a run id, other `inputs`, a `tracks` reference, `pair_filter`, a scoring
revision, a fit, `overlap_frames`, frame and time filters, and tables of two schema
families.

Changed:

- A plan refuses, at `params.<field>`, a step that reads a scoring revision over rows of
  two tracks variants, before any run. A run that joins such rows is told to read the
  scoring before the join or to use converted labels, and no longer only to name
  `tracks_run_id`.

### Memory and time estimates in a plan

No digest, run id, feature version, op version, plan fingerprint or file format moves. A
plan that is not asked for estimates has the same JSON as before and opens the same
files.

- New: `mosaic pipeline plan --estimate` adds the columns `memory` and `time`, and a
  note per step that says why a figure is missing.
- New: the argument `estimate` of the MCP tool `plan_recipe`.
- New: `mosaic.core.pipeline.graph.plan_estimates(ds, plan, steps=None)`, and the
  argument `estimates` of `plan_wire`.
- New: the key `estimate` of a step in a plan, left out when not asked and for a step
  that computes nothing.
- New: a caution at a step whose calculated memory figure is above 80% of the free
  memory of the machine that plans. It refuses nothing.

Changed:

- The schemas of `plan_recipe` contain the argument and the key, and `MAX_SCHEMA_BYTES`
  of `mosaic.agent.mcp.spec` rises from 9469 to 10040. The schema of `PlanWire` gains the
  optional key. The description of the tool and the plan prompt of the server mention
  estimates.

After the upgrade:

- A toolkit older than this one refuses a plan with the key `estimate` when it parses
  it. Ask for estimates only where every reader of the plan has this release.

## 0.35.1: an Ultralytics run fails on a video that it cannot read to its end

No run id, version or file format changes.

Fixed:

- Tracking with `ultralytics`, `infer-pose` and `infer-points` lost an error from reading
  a video. A missing or damaged video then gave a short or empty tracks table, and the
  run finished. The run now stops with an error at that video, as it does with `prefetch`
  off. No table is published for the entry, and the entries after it are not computed.
  Repair the video, or leave the entry out of the scope, and run again.
- The error was lost when frames were prefetched and `batch_size` was above 1. Both are
  the defaults, and `infer-pose` and `infer-points` always prefetch.
- Tracking with `ultralytics` had this since v0.17.0, the first release with it.
  `infer-pose` and `infer-points` had it in v0.11.0 too.

After the upgrade, find the short tables:

- `mosaic measure-tracks --manifest dataset.yaml` lists each table whose run read fewer
  frames than its media holds. Look for run ids that start with `ultralytics.`,
  `infer-pose.` or `infer-points.`. The line gives both counts. Add `--apply` to record
  the counts first for tables that have none. The number of frames read can be recorded
  only while the run directory of the table under `_tracking/` exists.
- `mosaic describe --raw` lists the same tables, and `mosaic inventory` notes them. Their
  status stays `complete`.
- Under `start_frame`, `end_frame`, `frame_step` or `max_frames`, or on a media variant
  that trims or drops frames, `media_frames` is blank and these commands list nothing.
  The `frames_read` column of `tracks/index.csv` still holds the number of frames read.
  Compare it with the frames that you asked for, or compute the entry again.
- Tables with run ids `infer-pose.0.1-` and `infer-points.0.1-` (v0.11.0) have no count
  of frames read, and these commands do not list them. Compute those entries again.

Then repair the video, and compute the entries again:

- Tracking: a plain run keeps the short table, and so does `--republish`. Run
  `mosaic track ultralytics` with `--overwrite`, the `--set` values of the first run and
  `--entries group:sequence`.
- `infer-pose` and `infer-points`: a plain `mosaic run --kind` with the same `--params`
  predicts again and replaces the table.
- Check that the run id printed is the one of the short table. For a run made before
  0.31.0 that left `imgsz` out, give `imgsz` 640. An `infer-pose` or `infer-points` table
  of version 0.4 or older cannot be replaced: the new table gets a new run id, so point
  the steps that read the old one to it.
- A feature computed from a short table is computed again on its next run. Until then
  `mosaic inventory` shows it as `complete-but-drifted`. Also run again anything else
  that you made from such a table.

## 0.35.0: recipe steps with their own scope, feature definitions with helper files that read another run's table, camera clocks and stored calibrations, ethogram files, a history of renamed ids, scorings compared by the revision a step reads, and pair and group measures that no longer join different animals or absent frames

### A step's results are compared with the scoring revision it reads

No run id, feature version, op version or file format changes. A step that reads a
revision of a behavior scoring is compared with the revision or payload it reads. It was
compared with the latest revision.

Fixed:

- A recipe step that reads an older revision of a scoring was answered with the results
  of a newer one. It now computes the entries whose events differ.
- A run that named an older revision applied a fit made from a newer one. It now fits
  again, or is refused with `LinkedFitDrifted` when a linked dataset holds the fit.
- A fit over an older revision was fitted again at each run while a newer one existed,
  or refused with `LinkedFitDrifted` when a linked dataset holds it. It is now served.
- A plan over `series_payloads` did not show the drift that the write of the payload
  causes, so its fingerprint did not match the plan after the write.
- The notebook `Pipeline` compared a step whose reference names an older revision with
  the latest one, and served it the results of the latest.

Changed:

- `Pipeline.status`, `load`, `run` and `clean` raise a `TypeError` for a step whose run
  arguments hold `scoring_revisions`. A cached step ignored the argument, and one that
  computed raised a `TypeError`. Name the revision in the labels reference instead.

After the upgrade:

- Results of a request that named an older revision may be those of a newer one. Submit
  it again to compute them.
- A plan over a payload or an older revision can have a new fingerprint and must then be
  reviewed again. So must a retirement whose keepers record an older revision.

### Ethogram file

Nothing on disk moves, and no command writes the file.

- New: `mosaic.core.annotations.ethogram_file` reads and writes a whole ethogram as one
  JSON file, format `mosaic-ethogram` version 1: its behaviors with their colors, shortcut
  keys and sets, its modifiers and timeline events, and its exclusivity rules. References
  are by name, so the file means the same in every database. `EthogramDefinition` refuses
  an ethogram that contradicts itself, on reading and on writing.

### A feature definition may read another run's table

No run id, feature version, recorded digest or golden line moves. Built-in features
compute the same outputs. Sidecar format version 6 is new, and a feature index gains the
column `consumed_param_runs`.

- New: a definition may declare params fields typed `Result | None` = `None`, each naming
  a feature run whose output table it reads. A recipe names a step
  (`{"step": "<id>"}`), and elsewhere the field is `{"feature": "<storage>", "run_id":
  "<run id>"}`. `load_state` receives a map from each entry to its table in that run.
  A step without inputs may not name a run: give the step an input, or leave the field
  unset. A class with `_require = "empty"` and such a field is refused where it is
  defined. A recipe refuses a `{"step": ...}` that names a step without inputs.
- New: the refusal `definition_reference_missing` (reasons `unpinned`, `missing`,
  `no_output`). A run over no inputs holds no entry's table and counts as `no_output`.
  Mosaic does not fill in a reference with the newest run. An entry
  without a row while a link that provides features is offline is refused with
  `link_unreachable`.
- Stored: the column `consumed_param_runs`, filled for definitions that name a run and
  blank in every other row, built-ins included. Each row records the digest of its
  entry's referred row, and a referred table computed again with other content
  recomputes the entry, the runs below it and a fit that read it. A built-in's reference
  is not checked this way.
- Stored: `params.json` of such a run records `_run_references`, and `fit_scope.json` of
  its fit records `reference_inputs`.
- Stored: the sidecar of a definition with a reference has format version 6, which an
  older toolkit refuses.

An older toolkit on the same dataset has three effects:

- It drops the column when it rewrites the index of such a definition. Its rows are then
  computed again once. A run below that is compared before they are is computed or fitted
  again, and once more when the cells return.
- A feature it runs below the definition records its inputs without the referred tables.
  This toolkit computes those entries again, and the older one does the same with what
  this one records.
- Its `reconcile` can rename a referred run without rewriting the reference in the
  definition's run. The old run id that this run names is refused as `missing`. Name the
  new run id, or run `mosaic reconcile` with this toolkit, which finds it when the older
  one recorded the rename.

### `reconcile` follows a run that applies a definition's fit

No run id, feature version or golden line moves. The change reaches a run of a feature
definition that applies a fit given as its `model`.

- Fixed: `mosaic reconcile` computed an id for such a run that covered its entries,
  which no run does. A dry run reported a healthy run as `unresolvable_pre_provenance`.
  After the fit that it names got a new id, `mosaic reconcile --apply` moved the run to
  an id that no run gives, so the run was computed again.

A run that an earlier `mosaic reconcile --apply` already moved to such an id is not
repaired.

### Recipe step scopes, and none for a pinned step

No recipe digest, run id, feature version, op version or file format of an existing recipe
changes. One plan changes its fingerprint: a plan with a step scope on a pinned step.

- Breaking: a step scope given for a pinned step no longer narrows it. The plan says
  so in a caution. A plan with such a scope has a new fingerprint and must be reviewed
  again before it is submitted. The steps that an apply pins, those it locks that fit
  over their scope, count as pinned.
- A submission leaves a step scope out of the request when every step that its key
  names is bound or pinned, at least one of them pinned.
- A bound or pinned step is no longer refused for reading a step that a scope narrows
  to fewer entries.
- A step that only bound steps read is no longer refused for a scope that selects none
  of its entries or for the entries of its inputs. It has no run id when its identity
  covers its entries and its scope selects none of them.

New:

- A recipe step may hold `scope`, naming split roles (`train`, `test`, `sealed`),
  sequence tags (`[]` for a `label` tag) or both, which combine with AND:
  `{"roles": ["train"], "sequence_tags": {"quality": ["good"]}}`. A plan resolves the
  names on its dataset, a submitted request keeps the resolved groups or entries, and
  `pipeline plan` and `plan_recipe` show the cautions. `pipeline submit`, `run`, `score`
  and `verify` print none.
- A caller's step scope replaces the recipe's, with a caution. `STEP={}` removes it,
  and `<step>@<camera>` narrows within it.
- A step that reads several cameras, and each camera's step that it reads, take a recipe
  scope by the rules of a step scope. A refusal or a caution that such a scope causes
  says what to change in the recipe.
- Open requests are compared by the resolved scopes. Two requests over disjoint recipe
  scopes are not duplicates.
- mosaic 0.35.0 is the first version that reads `scope`. An older one refuses such a
  recipe with `Extra inputs are not permitted`.
- A recipe that moves its split from `--step-scope` flags into `scope` gets a new digest
  and keeps its run ids.

Changed:

- Before a conversion, a fit whose step scope names no held-out group is no longer
  refused because the request's scope also names a held-out group.
- `step_entries` of `plan_recipe` and `submit_pipeline` takes `null`. Under a step's own
  id it removes the recipe scope, and records nothing for a step without one. Under
  `<step>@<camera>` it is an empty scope for that camera. The recipe scope still applies
  to it. An unknown step or camera is refused.
- The refusal of an unknown recipe key adds that a newer mosaic may have written the
  recipe.
- `assume_added` no longer names a step that is bound or pinned to a run as one that
  would fit again or re-score.
- `--step-scope STEP=@name` with no such file names the form of a saved selection,
  `STEP={"selection":"name"}`.
- A selection by sequence tag that reaches entries no index holds no longer says that
  they are gone while a scanned file of several sequences waits for its conversion. The
  refusal names the file and says to run `mosaic convert-tracks` before importing the tags
  again.

### Camera clocks

No run id, recipe hash, op version, feature version, entry name or golden line moves.
A dataset is saved at manifest version 11 once a media source declares a `clock`, and an
older mosaic refuses to open that version. Other datasets keep their version. The new root
`clocks` contains `clocks/index.csv` and a parquet payload per camera, except for
`rate_offset`.

- New: a media source declares how its cameras' frames are timed, as `clock`
  (`mosaic sources add --clock FILE`): `frame_number`, `frame_number_offset`,
  `timestamps` or `rate_offset`. An imgstore is timed without a declaration.
- New: `mosaic clocks build` and `mosaic clocks report`. A media scan builds the clocks
  of the entries of several cameras that it indexed or changed.
  It refuses a `clock_id` that holds a camera of a counter kind beside one of
  `timestamps` unless each of its cameras has an `offset_s`, a `frametimes.npy` video
  beside a store there without one, unless every time there is an epoch time, and
  counter cameras whose counts last differently long. A build notes two stores with
  epoch times that recorded the same counts more than 0.75 of a period apart, also in one
  stretch of the recording, and two other stores whose counts move apart by more than
  that.
- A `clocks` root that another root's directory is, is neither read nor built. A build
  deletes or replaces no parquet file that mosaic did not write. A dataset whose manifest
  predates the root takes `clocks/` in its folder, so a `clocks/` folder of your own
  there is used and its other files are kept.
- A clocks index that cannot be read is one `clock_failed` finding of a media scan, which
  builds no clock and scans on. The MCP's `manage_dataset` `scan` lists the unused clock
  declarations, the clock notes and the undeclared cameras under `next_steps`.
- New: the scan finding `clock_failed`, the refusal reason `clock_missing` and the
  run-log event `views_unpaired`, which no op or feature writes yet.
- New: `mosaic scan --json` has a `clocks` key, with what a media scan built.
- Fixed: a scan of a source whose folder is empty or cannot be listed dropped the
  source's rows. It keeps them, as for a missing path, asks every source again before it
  writes, and with `--prune-unsourced` refuses when a source goes away during the scan.
  The same applies to an absent source nested in the folder of another source.
- Changed: rows also stay when the last file of a source folder is deleted, because the
  folder is then empty. `mosaic scan --kind <kind> --prune-unsourced` drops them, and
  every other unclaimed row of that kind. An absent source claims nothing. No scan
  prunes a label series.
- Changed: a media file that moved, within a source or to another one, keeps its
  `cm_per_pixel`, its assigned identity and its place in the order of the clips. The
  scan knows it by its entry, camera and content. A media scan also drops the row of an
  absent source, or of one that `--only` leaves out, for such a file, so it is listed
  once. A new row without a scale, such
  as that of a copy, takes the scale of the indexed rows of its entry, camera and content
  when they agree. A file that was assigned to an entry other than the one the scan
  derives is indexed under the derived name: assign it again. The cases in which a move
  keeps less than that are listed in
  [Add sources and scan](docs/dataset.md#add-sources-and-scan). A labels scan drops nothing
  and reports the entry that has a file of each. New: the scan findings `file_moved` and
  `entry_also_kept`.
- A tracks scan refuses such a move for a format that keeps one file per sequence. For a
  format that merges several files (`trex_npz`) both rows stay, the scan reports
  `entry_also_kept`, and the conversion of the entry fails on the missing file.
  `mosaic scan --kind tracks --prune-unsourced` drops the old rows.

### A pair filter covers every overlap neighbor a run reads

`temporal-stack` moves from version 0.8 to 0.9. All of its run ids move, among them the
golden lines `temporal-stack/*`, and its stored runs are stale. Values change only in
runs with `pair_filter` and `overlap_frames` that read a neighbor which is not one of
the run's own entries: the scope leaves it out, or one of several inputs has no table
for it. Any other feature that takes both options, such as one of a plugin, changes in
the same runs under its old run id: run it again with `overwrite`.

- Fixed: such a run read the frames of that neighbor with every pair instead of the
  nearest-neighbor pairs, so one run id stood for two results. The neighbor's rows are
  now filtered by its own nearest-neighbor table, as in a run that has it as an entry.
  `mosaic pipeline verify` read the neighbor the same way and is fixed too.

### The tracklets answer is that of the tracks row a run reads

No run id, feature version or golden line moves. `collective-motion-metrics`,
`local-order-metrics` and `roi-occupancy` ask whether the ids of an entry follow animals
(`carries_tracklets` of the tracks index). Their values change for an entry that is read
from a tracks row without a variant id, in two cases:

- Fixed: the answer of such a row was not read. Where it says false, ids were matched
  across frames although they restart. No converter or tracker of mosaic writes such a
  row with that answer. A direct call of `write_tracks_row` or an edit of the index does.
- Fixed: on an entry with several cameras, a tracker or inference row that names no
  camera is passed over for the row without a variant id. The answer was still that of
  the row passed over. After an `infer-*` run without a camera beside an older
  conversion, for example, measures that follow ids were missing.

A stored run over such an entry keeps its id and its old values: run it again with
`overwrite`.

- Changed: `tracks_index.tracklets_by_entry` takes the `tracks_run_id` of the run in
  place of its variants, and optionally the variants that the run resolved. It refuses
  an entry with two variants as the run does.

### No id is matched from an overlap neighbor without tracklets

`collective-motion-metrics` moves from version 0.3 to 0.4 and `local-order-metrics` from
0.2 to 0.3. All of their run ids move, among them the golden lines
`collective-motion-metrics/*` and `local-order-metrics/*`, and their stored runs are
stale. Values change only under `overlap_frames`, in a continuous group where an entry
whose tracks index row records `carries_tracklets` false comes before one whose ids
follow animals or whose answer is unknown.

- Fixed: in the first frame of the later entry, `collective-motion-metrics` differenced
  the positions of two different animals. No id is matched there now:
  `n_centroid_common` is 0, and `centroid_speed`, `centroid_heading` and `group_angvel`
  are NaN. Under velocity headings the order parameters are NaN too, `n_ids_heading` is
  0 and `state` is `Undefined`. An id absent from that frame is treated the same way in
  the frame where it returns.
- Fixed: an entry without tracklets was not recognized when the run read it only as a
  neighbor outside its scope. `run_feature` now hands `set_tracklets` the answers of the
  neighbors that an overlapped run reads, beside those of its own entries. This affects
  both features.

### `resample-tracks` and `assign-arenas` require their source tracks

No run id or tracks variant of a run that names its source moves, and no op version,
feature version, recipe hash, entry name or file format changes. The golden lines of
runs without a source are replaced by lines of named sources.

- Breaking: `resample-tracks` and `assign-arenas` require `source_tracks_run_id`, in a
  run and in a recipe. An omitted or null value is refused. `mosaic inventory -m
  dataset.yaml --kind tracks-variant` lists the variants, a recipe can name the step
  that writes one with `{"step": "<id>"}`, and `""` names the tables without a variant
  id.
- A pipeline request submitted before this change whose recipe names no source fails at
  the steps that have not run. Submit it again with the source named.
- Results made without a source stay on disk and readable. A run that names the source
  computes a new result beside them. After such a run, a read of that entry that names
  no variant is refused, because the entry holds the old variant beside the new one:
  name the new one with `tracks_run_id`.
- A named source with no table in scope is refused before any table is written. When
  some entries of the run have no table of the source, it writes none for them. A run
  with a scope (entries, groups, sequences, a sequence tag or a saved selection) and
  every recipe step report them in the run log (`entries_unmatched`). A direct run
  without a scope does not.
- Fixed: an op step whose tracks field (`source_tracks_run_id`, or `tracks_run_id` of
  `convert-labels`) named an `assign-arenas` step looked for that step's run id and
  found no tables. Feature steps that named one with `tracks` were not affected.
- Fixed: a plan did not see the camera of a table that an `assign-arenas` step had
  written once the source table of that entry was gone. A join with tracks of another
  camera could then pass.
- Changed: a recipe that names a step without tracks in an op's tracks field is refused
  by validation.
- Changed: the catalog reports `resample-tracks` as `scope_dependent: false`, and a job
  queue may split it. A plan names it before its source exists once the step that writes
  the source has an id. Below an `assign-arenas` step that has no id yet, it has none.
- Changed: a finished `resample-tracks` step stays complete in a plan after its source
  tables are gone.
- New: `Op.tracks_reference` names the params field that holds the tracks variant an op
  reads. An op of a plugin with a `source_tracks_run_id` field must declare it. Without
  the declaration a recipe's step reference in the field gives the run id of the step,
  validation does not check that the step writes tracks, and a plan does not check the
  op's source tables or their camera. `graph.resolve.tracks_reference_field` replaces
  `graph.model.tracks_variant_field`.

### `reconcile` keeps a history of renamed ids

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves. A dataset gains a file, `.mosaic/reconcile/renames.json`, at its first rename,
and reconcile adds lines to run logs.

- New: `mosaic reconcile --apply` adds each rename of a feature run, a tracks variant or
  a labels variant to the file once its folder and index rows have moved, with the time
  and the mosaic version.
  `mosaic.core.pipeline.rename_history` reads it, and `RenameHistory.current` gives the
  present id of a stored one. Each dataset records its own renames. An apply refuses
  before its first change when the file cannot be read.
- Changed: each ended run log that names a renamed run takes a `run_id` line with the new
  id, and a feature log whose tracks moved with it a `tracks_variant` line too. The lines
  carry no `t` and do not count as activity. Older releases read the new id from
  them. Counts and removal events keep the old id.
- Fixed: the failure records of a renamed feature run move to the new id. The counts
  started again at zero, and a quarantined entry was tried three more times.
- Fixed: a job that follows a batch compared the ids of the parent's commit with the ids
  of the present indexes. After a rename, a parent that lost nothing read as having lost
  every entry, a lost entry went unnoticed, and a replaced output was not checked. The
  job now resolves the ids through the history.
- New: such a job is refused with `parent_uncommitted` and the `state`
  `rename_history_unreadable` when it needs the history and cannot read it.
- Changed: a rename counts as done once the run's folder and index rows have moved. A
  history, failure record or run log that cannot be written is listed in `errors`, the
  run reads as relocated, and the runs that read it follow in the same pass. The record
  under `.mosaic/reconcile/moves/` stays, and a later apply repeats what is left. A move
  from or to the ids that the record holds is refused until then.
- Changed: a feature run whose feature or labels input moved in an earlier pass follows
  it through the history. A history that stops reading during an apply is listed in
  `errors`, and nothing is looked up in that pass. With `--stop-on-error` an apply stops
  at what was not looked up after the other runs have followed. Nothing of a kind is
  looked up while a linked dataset that provides it does not open.
- Changed: `mosaic reconcile` prints what is left of a rename whose record stays, and
  what an apply did about it, where it printed that there was nothing to do. `--json` is
  unchanged.
- Fixed: a linked dataset whose `dataset.yaml` is empty, does not parse, does not
  validate or has a newer manifest version, or whose link names another dataset, could
  end `mosaic reconcile` with an error and no report, partway through an apply.
  Reconcile now counts such a link as offline, whichever kinds it provides, and lists it
  in `errors`. With `--stop-on-error` an apply stops there.
- Fixed: a link that provides tracks to a dataset without a `tracks` root ended `mosaic
  reconcile` the same way. The features pass now skips it when it looks up which
  tracks a run read. Known limit: it still ends the pass at a run over tracks and other
  inputs that was made before summary keys were recorded.
- Fixed: a feature run whose own move was left unfinished did not hold the record of the
  tracks move to a camera that it had still to follow. It was then left naming a variant
  that is gone, and read `ok`.
- Fixed: a record of a move that reconcile is done with, or that was never made, and
  that cannot be deleted, ended the apply with an error. It is now listed in `errors`,
  and the pass goes on.
- Fixed: an `arhmm` run that read a missing value as 0 was moved, when an input of it
  moved, to the id of a run that reads the column mean. It now reads
  `identity_shift_recompute` and stays.
- Renames made before this change, or by an older release, are not in the history.

### `local-order-metrics` takes no velocity heading without tracklets

`local-order-metrics` moves from version 0.1 to 0.2. All of its run ids move, among
them the golden lines `local-order-metrics/*`. Values change only for velocity headings
on tracks whose index rows record `carries_tracklets` false and, under
`overlap_frames`, on the first rows of the entry after such an entry.

- Fixed: on such tracks, whose ids restart each frame, `run_feature` differenced the
  positions of two different animals. The rows of those entries now have no heading
  under velocity headings, as in `collective-motion-metrics`. Orientation headings,
  distances, neighbor counts and shells are unchanged.

### `pair-interaction-filter` writes each frame of a pair once

`pair-interaction-filter` moves from `0.3` to `0.4`. Its run ids move, and so do those
of everything computed from its runs. Two golden lines move, both
`pair-interaction-filter/*`. No other feature version, recipe hash, op version, entry
name or file format moves.

- Fixed: two segments of one pair that lie fewer than `2 * frame_padding` frames apart
  overlapped, and each frame in the overlap was written once for each of them. They now
  split the frames between them, the earlier one taking the odd frame, and
  `(frame, id1, id2)` is unique. The segments and their `interaction_id` stay.
- The rows differ only where padded segments overlapped. The default settings write the
  same rows as before.

### `arhmm` reads a missing value as the column mean

`arhmm` with `standardize: false` and `series: "entry"` read a missing value as 0 in the
column's unit. It reads the mean of the column's finite values, as it does with
`standardize: true`.

- Moved: the run id of an `arhmm` fit with `standardize: false` and `series: "entry"`,
  through a `missing_fill` term. The version stays 0.5. Existing golden lines stay.
  The model bundle of such a fit has a new `fill_means` key.
- Recompute: those fits whose input has missing values, and everything computed from
  them. The first speed of every track of `speed-angvel` is one. `mosaic reconcile`
  reports such a run as `identity_shift_recompute` and does not move it.
- A stored model without `fill_means` still loads. It reads a missing value as 0 and
  warns, and the run that applies it keeps its id.

### Replaced videos are noticed by `extract-frames` and by a tracker's rerun

No run id, recipe hash, op version, feature version, entry name or golden line moves,
and no file changes its format.

- Fixed: `extract-frames` skipped a camera whose frames were extracted before its video
  was replaced, and the run ended `finished`. The entry now fails, its frames stay as
  they are, and the error names a new `revision` as the way to extract the current
  video. When every other entry is already extracted, the run ends `failed`.
- `mosaic inventory` reports such a frames run as `complete-but-drifted` and names its
  entries. Frames rows without recorded video uuids are not compared.
- Fixed: after a replaced video was tracked by a run whose bridge failed, or by one with
  `convert_to_tracks` off, every later run kept the tracks table of the old video and
  ended `finished`. The next run now publishes the table from the kept tracker output,
  without tracking again. This holds for TRex, SLEAP, Lightning Pose and Ultralytics.
- The media that a tracks row records is that of every camera of the entry. After a
  camera is added or replaced, the next run therefore also publishes the tables of the
  other cameras again, from their unchanged output, and they stop reading as drifted.
  Where the videos lie under `media_raw`, features made from those tables then read
  `complete-but-drifted` and are computed again once, although the tables hold the same
  values.
- A changed video alone does not publish a table from kept output that may be of the old
  video: output that records no video uuid, output read through a transcode of the old
  video, or output read from a media variant that was made from a transcode. The table
  then stays, the inventory goes on reporting the drift, and the run prints what to do.
- Known limit: a TRex run that detects no individual in the new video publishes no
  table, so the table of the old video stays and the inventory reports the drift.

### `reconcile` reads a resampled, arena or identity variant as current

No run id, recipe hash, op version, feature version, entry name or golden line moves,
and no file changes its format.

- Fixed: `mosaic reconcile` reported every tracks variant of `resample-tracks`,
  `assign-arenas` and `assign-identities` as `unresolvable_pre_provenance`, also one
  made a moment earlier, and every feature run that read one as
  `identity_shift_recompute`. It recomputes the id from the recorded params and the
  source variant.
- A record that names no source, as that of a run with `source_tracks_run_id` unset,
  is recomputed with the variant that the source path of every index row names. Where
  the rows name none, disagree or do not reproduce the id, the variant is reported as
  `unresolvable_pre_provenance` and is not moved.
- A variant whose source variant moves does not take a new id for that. Its reason
  names the move, and a new run from the moved source makes a new variant.

### `load_values` keeps unmatched rows and adds tags

No run id, recipe hash, op version, feature version, entry name or golden line moves,
and no row that `load_values` returned before changes.

- New: `load_values(..., keep="first")` keeps every row of the first tracks or result
  source, with null where another source has no match. The default, `"matching"`, is the
  join as before.
- New: `load_values(..., tags=[...])` adds sequence tags as columns, typed as
  `sequence-tag-columns` writes them. `tag_revision=` and `tag_table=` choose the table.
- New: `load_values` issues one `RowsUnmatchedWarning` per call when a join leaves rows
  out, with the source, the rows and the entries. It left them out without a word before.

### Helper files of a feature definition

No identifier, index column or name on disk of an existing definition moves: no digest,
run id, sidecar or golden line. A version stored with helper files adds a folder
`<date>_<digest>/` beside its files, is named by a digest over all of them and has a
sidecar of format version 5. A toolkit before this release refuses such a version.

- New: a feature definition may be stored with helper files that its source imports by a
  relative import, so several definitions can be built on one file. Each version keeps a
  copy of them.
- New: `mosaic features define` takes `--helper`, repeated for each file, and
  `define_feature` takes `helpers`, a map from module name to text or bytes.
- New: `mosaic features helpers` and `definition_helpers(ds)` list which stored versions
  use which helper file.
- New: `mosaic features list --manifest` has a `helpers` column when a listed definition
  has any, `mosaic features describe def:<name>` prints them, and under `--json` the
  `definition` object of both has `helpers`, a map from name to SHA-256.
- Fixed: a feature definition refused for changing a registry was accepted when the same
  process loaded it again.
- Fixed: a feature definition that put its own object in place of a registered one, such
  as a class registered under the kind of a built-in op, was accepted. The process then
  ran the definition's class as that op. It is now refused, and the built-in stays in
  place, also after a definition that removed one.
- Fixed: a damaged `current` file of one feature definition made `mosaic features list`
  and `describe` fail for the whole dataset, and the definition could not be defined
  again. The other features are now listed, defining it again repairs the file, and
  `mosaic features describe` prints a message instead of a traceback for a definition
  it cannot read or a digest that matches two versions.

### A job that ends no longer deletes the claim of the next job of its id

No identifier, index column or name on disk moves.

- Fixed: when a second process of one execution id waited for the first to end, the
  first could delete the process claim that the second had just taken. The second then
  ran without its claim until its next refresh, and a third process of the id could have
  started beside it. A release now excludes a takeover, also on a network mount.
- Changed: each tracked job leaves a small file, `<id>.process.taken-<process>`, in
  `.mosaic/runs/` when it ends. Only a takeover left one before.
- A process killed in the instant of releasing its claim leaves the claim in place, and
  later jobs of the id refuse with `execution_running`. `mosaic release --execution-id
  ID` on that host frees it.

### Claims that a holder releases while another run takes them

No identifier, index column or name on disk moves.

- Fixed: when several runs waited for one entry, clip set or store, a run could remove
  the claim that another waiting run had just taken. Both then worked on the same output
  until the other run next checked its claim, and that run published nothing. This could
  happen when the previous holder released its claim and ended at the moment a waiting
  run looked at it. The time in which it can happen is now much shorter. It remains
  possible for a holder whose claim expired, or one on another host that is judged dead
  by its silence, if that holder releases its claim while another run takes it over.
- Fixed: `export-store` and `export-joined` could leave a directory with a
  `.mosaic-inflight.taken-*` file under `media/claims` after a run that waited for
  another. A directory left by an earlier version does no harm and can be deleted when
  no export runs.
- Fixed: a run could fail with `FileExistsError` or `FileNotFoundError` on a claim
  directory that the previous holder removed at the same moment.

### `pair-wavelet` no longer joins across absent frames

`pair-wavelet` moves from `0.4` to `0.5`. Its run ids move, and so do those of
everything computed from its runs. Four golden lines move, all `pair-wavelet/*`. No
other feature version, recipe hash, op version, entry name or file format moves, and
`individual-wavelet` writes what it wrote.

- Fixed: where a table lacked frames of a pair, `pair-wavelet` read the rows on both
  sides as consecutive samples and wrote values computed from that jump. With a `frame`
  column it now treats an absent frame as `individual-wavelet` does: each coefficient
  whose wavelet support covers one is NaN. No row is added. With only a `time` column,
  consecutive rows are still consecutive samples.
- Rows near absent frames are now blank. With the default wavelet, the default band and
  30 frames per second, that is about 40 s on each side at 0.2 Hz and 1.6 s at 5 Hz.
  Under `motionmapper` with `omega0` 5 it is about 32 s and 1.3 s.
- A table that holds only every n-th frame, as a tracker's `frame_step` or a decimated
  media variant leaves it, now gives only blanks, because the frames between are absent.
  Under `0.4` its values were at frequencies off by a factor of n: the frame rate is
  measured per source frame, while the rows were read as consecutive. Run
  `resample-tracks` on the tracks first, and compute the inputs of `pair-wavelet` from
  that variant.
- Added: `pair-wavelet` and `individual-wavelet` log one warning for such a table, naming
  the step and the remedy. `individual-wavelet` gave only blanks for it already, without
  a message; its values do not change.
- Changed: a table with two rows of one pair and perspective at one frame, such as one
  row per camera, is refused, and so is a `frame` that is not a whole number. Both ran
  before. `pair-interaction-filter` before `0.4` writes such rows where two padded
  segments of a pair overlap. Compute that step again.
- Recompute every `pair-wavelet` run, and everything fitted on or computed from one.
  This holds for tables without absent frames too, because the version moves. Values
  differ only where frames are absent, which on a table of every n-th frame is every row.

### `heading_source: auto` warns about rows without an ANGLE

No run id, recipe hash, op version, feature version, entry name or golden line moves,
no file changes its format, and no value changes.

- `collective-motion-metrics` and `local-order-metrics` choose the ANGLE column under
  `heading_source: auto` when it holds any finite value, and a row without one has no
  heading. They log a warning when such rows are more than 5% of the rows with a
  known position. It gives their count and share. `heading_source: velocity` takes
  headings from the direction of travel instead, which needs ids that follow one
  individual over time.

### A scoring no longer counts unconverted training files as held out

No run id, recipe hash, op version, feature version, entry name, schema or golden line
moves. Where a group of the held-out entries holds other entries too, the evaluations are
now scoped by entry, so the plan fingerprint of such a scoring differs.

- Fixed: `mosaic pipeline score` with held-out files took every entry that its conversion
  in the copy added as held out. That conversion also converts the study's own raw files
  that had no table, so a study whose `convert-tracks` had not run, or had run in part,
  was scored on training entries too. The held-out entries are now those made from files
  of the held-out source. Make a score again if it was made from such a study.
- Fixed: the evaluations took every entry of a held-out entry's group, such as a training
  entry that has a tracker's tracks. A group is now named only when all its entries, of
  any tracks variant and of the media, are held out.
- `--reuse` works out the held-out entries again from the copy, so a copy that recorded
  training entries is scored on the held-out ones alone. It converts nothing again.

A scoring with held-out files is now refused in these cases:

- An entry that the study had already converted has a file in the held-out source: the
  held-out folder adds a file to a training sequence, or holds a file that the study
  converted before. Before, the file was merged into the training sequence or left
  unscored.
- One new sequence is merged from held-out files and other files.
- A held-out file is one that the study's raw tracks index names. This includes a row
  left over from a source that the study no longer declares, which was scored before. The
  refusal says how to drop such a row, by declaring a source over the held-out folder and
  removing it with `mosaic sources remove --drop-rows`.
- The labels of a held-out entry are from a file that the held-out labels source does not
  hold, such as the study's labels of a training sequence whose name a held-out tracks
  file repeats. Before, the entry was scored against those labels.
- The raw files of a new entry are neither in the held-out source nor all the study's, or
  the entry records none, such as a held-out link whose target is gone at `--reuse`.

A label conversion that fails, such as two files that hold one group and sequence, is now
a scoring refusal. A warning names the held-out entries that have no label, which no
evaluation counts, and another the held-out labels of an entry that is not held out,
because the held-out tracks lack it or a study file took its name.

### An index that could not be opened is not taken for an empty one

No run id, recipe hash, op version, feature version, entry name or golden line moves,
and no file changes its format.

- Fixed: on a CIFS mount that caches, the open of an index that another host has just
  replaced can fail with `EINVAL` for about a second. `mosaic runs commit
  --accept-current`, and the first commit to an index with no generation record, could
  then take the index for an empty one and publish over its rows. Both now wait until
  the index opens, and refuse at the visibility limit.
- Fixed: a read of an index that was first tracked while absent or empty could take a
  refused open for an index without rows. It now waits, or returns the rows this
  process verified before. A command that only shows a dataset still does not wait.
- The refusal after an index stayed unopenable no longer proposes `--accept-current`.
- Fixed: a run's `params.json` whose open is refused in this way was read as a file that
  is gone. A long-lived process could then refuse a second such open at once, and the
  refusal proposed `--accept-current` for a file that was never read. Each refused open
  now gets its own wait, and the refusal names no command.
- Fixed: a process such as the MCP server could keep an arena layout lookup, a tag table
  or a behavior revision that it read while an index could not be opened, until the
  index changed again. It now reads the index again at the next call.
- Fixed: the same held for the inventory of the MCP server, which could lack tracks or
  feature runs until an index changed, for the media rows and the measured frame rate
  that an open dataset keeps, and for the entries with several cameras. A conversion
  could therefore time its tables by a frame rate that the media index no longer held.
- Fixed: a commit beside a `params.json` whose open stayed refused proposed
  `--accept-current`, or failed with `Invalid argument`. It now waits, and its refusal
  names the file and no command.
- Fixed: `mosaic runs commit --accept-current` and `--repair` failed with
  `Invalid argument` when the open of a `params.json` was refused as they read it. They
  now wait in the same way, and refuse with the name of the file.
- Fixed: when the open of an arena layout, a calibration file, or an arenas or cameras
  index without a generation record was refused in this way, the error advised to set
  the file again, or to remove the index first. It now says that the content is not
  known and to run the command again. Every other read error keeps its advice.

### `label-statistics` reads pairs and finds its states

No existing run id, recipe hash, op version, feature version, entry name or golden line
moves, and no existing output changes, except the run id of one kind of feature
definition (below).

- New: `label-statistics` reads a table of pair rows and writes one row per `id1`, `id2`
  and `perspective`.
- New: a `labels` column without `states`, refused before, collects the states from every
  entry in scope that its input has and saves them as `states.json` in the run root. Such
  a run depends on its scope: an added sequence computes every entry again, one unreadable
  entry fails the run, and two runs can differ in columns. When a run named in `labels` is
  computed again under its run id, the states stay; `refit` collects them again,
  `overwrite` does not.
- New: `transitions: false` leaves out the `p__<a>__<b>` columns.
- Fixed: an `evaluate-labels` step that failed because no entry in scope had rows read
  `complete` on the next run. It now fails again, as a step that fits does, and so does
  a `label-statistics` step that collects its states.
- Changed: the step catalog reports `label-statistics` as `scope_dependent`; a plan reads
  from the step's params whether it is. A mosaic-queue newer than 0.8.0 reads the params
  too: it splits a `label-statistics` job (`--chunk-size`, or more than one worker) that
  names `states` or reads ground truth, and refuses one that collects its states.
  mosaic-queue 0.8.0 and older read the class alone and refuse every such job.
- Changed: a feature definition that subclasses `label-statistics` with its own `Params`
  is refused if it keeps or calls the inherited `__init__`. With its own `__init__` that
  does not call it, and no `scope_dependent` of its own, it is accepted, inherits
  `scope_dependent = True` and so gets a new run id. A stored definition of either kind
  no longer loads, and defining it again takes a changed source.
- Changed: `subgroup_col` refuses `id1`, `id2` and `perspective`.
- Changed: the caution for a step that takes its level from a first input without an
  identity says "may name nobody" where that input may have an identity column.
- Changed: below `label-statistics` without `subgroup_col`, group-level statistics
  included, a step that reads `id1`, `id2` or `perspective` gets a caution that the
  column may be missing, where it was a problem. The run still refuses it.
- Changed: validation accepts a recipe that merges statistics without `subgroup_col` with
  a summary by bin or arena and reads them beside a table of individuals. The run refuses
  it as before.

### Stored camera calibrations

No run id, recipe hash, op version, feature version, entry name or golden line moves.

- Added: a `cameras` dataset root, with one JSON file per recording and camera and
  `cameras/index.csv`, whose columns are `abs_path`, `group`, `sequence`, `camera`,
  `kind`, `digest`, `width`, `height`, `provenance`, `n_points`, `residual_cm`,
  `cm_per_pixel`, `rig`, `error_px` and `file_digest`. A manifest without the root reads
  as having it.
- A dataset with another root in the directory `cameras/`, such as `media_raw: cameras`,
  has no usable `cameras` root: calibrations are refused until
  `Dataset.set_root("cameras", ...)` and `Dataset.save()` give it another directory. The
  index in `cameras/` stays that of the other root, and nothing else changes for it.
- Added: `Dataset.set_calibration`, `Dataset.calibration` and `Dataset.calibrations` for
  the intrinsics and poses of a camera rig, `rename_cameras` in `mosaic.core.cameras`,
  and the commands `mosaic calibration set` and `mosaic calibration show`. No step reads
  a stored calibration yet.
- Added: the import formats `anipose` and `esk`, and the types `CalibrationReport`,
  `StoredCalibration`, `CalibrationMismatch` and `CameraIndexError`.
- Added: the refusal reason `calibration_mismatch`, for a calibration with another image
  size than the videos, and for cameras of one entry from several calibrations.
- Added: the scan finding `calibration_unmatched`, for a camera of a stored calibration
  that has left its recording.

## 0.34.0: camera sets in one sequence, features from installed packages, t-SNE maps that do not depend on the order of the entries, source tracks read without a stored copy, entries without rows that no longer block a recipe, index writes that survive a refused rename, and DeepLabCut files from PyTables 3.12

### An entry whose inputs hold no rows

No recipe hash, op version, feature version, entry name, index column or golden line
moves. Some run ids move:

- Changed: a step whose identity covers its entries (a global fit, a summary) now keeps
  in its scope an entry that no input holds a row of, as the plan already did. A run of
  such a step that `run_feature` minted, directly or through a recipe with
  `allow_partial`, over an upstream that wrote nothing for an empty entry, was named over
  one entry fewer. It gets a new run id and is fitted again once. The old run stays on
  disk, and a step that pins its id keeps serving it. A recipe without `allow_partial`
  was refused before it could make such a run. A run with no such entry keeps its id.
- Fixed: a step that stacks its inputs, such as `evaluate-labels`, was never cached when
  one input held no rows for an entry. It was named over one entry fewer than planned.
  It now keeps the entry, so it moves as above.
- Fixed: a second run of an unchanged recipe was refused with `coverage_shortfall` when
  an input held no rows for an entry, and a global step below such a step was refused on
  the first run. A step whose only missing entries have no rows in any input now reads
  `complete`, is served from the cache, and is computed once the input gains rows. No
  row or file is written for such an entry, and coverage counts it as held. A step that
  fits is held to more: its run holds such an entry only once it records a finished fit
  (`fit_scope.json`), so a fit that fails or is stopped over those entries fails again
  on the next run and never reads `complete`.
- Fixed: a step is no longer refused when a frame window or a pair filter removes every
  row of each entry it could not compute. It stays `partial` and tries those entries
  again each time. A step below it that computes each entry from itself alone goes on
  too, and stays `partial`, when every input it lacks the entry in reported it as having
  no rows in the same run. A step below it whose identity covers its entries is refused.
  A queued run, whose steps run in separate processes, refuses both as before.
- Changed: when a filter leaves a run without any entry, a step below it no longer ends
  in `FileNotFoundError: No entries for run_id`. In the same run, a step that computes
  each entry from itself alone goes on and holds no entry, and a step whose identity
  covers its entries is refused with `coverage_shortfall`. A queued step that reads the
  rows of such a run, as an input or a pair filter, is refused with `upstream_empty`, or
  with `coverage_shortfall` when its identity covers its entries and the request does not
  allow partial coverage. A step that pair-filters by such a run is refused with
  `upstream_empty` in the same run too. A step that takes only its fitted model or an
  artifact runs. `run_feature` over such a run still raises a
  `FileNotFoundError`, which now says that the run holds no row and names its entries. A
  run that was deleted or lost its index raises as before.
- A queued or batch run no longer lists such an entry in `entries_dropped`, and writes no
  `EntryDropped` error for it. The entry ends with `no_row` `no_input`.

### DeepLabCut `.h5` files written with PyTables 3.12

No run id, recipe hash, op version, feature version, entry name or golden line moves.

- Fixed: a DeepLabCut `.h5` file that pandas wrote in its `fixed` format, the default of
  `to_hdf`, with PyTables 3.12 could not be read, as tracks or as labels. The read
  stopped with `OSError: Can't synchronously read data`, whichever PyTables version was
  installed beside mosaic. Such a file now gives the same table as one written with an
  earlier version.
- Changed: a file in the `table` format with a column of booleans from PyTables 3.12 is
  refused with a message that names the columns. Before, it stopped with the same
  `OSError`. It loads with `MOSAIC_TRUST_PICKLED_FILES=1`, as one from an earlier
  version does.

### `global-tsne` maps rows into one frame

`global-tsne` moves to 0.7. Its run ids, and those of the steps that read it, move.
No op version, entry name or other golden line moves.

- Fixed: the coordinates of a row depended on what the process had mapped before it.
  openTSNE centers the fitted embedding when it first prepares its interpolation grid,
  after the first chunk that a process maps is already placed. That chunk therefore
  differed from the same rows mapped later, by up to 7 units on maps 50 to 90 units
  wide, and a run over some sequences that was extended to the rest differed from a run
  over all of them. The saved `global_tsne_templates.npz` was off the mapping frame by
  1 to 4 units.
- Changed: every chunk is mapped into the centered frame, and the saved template
  coordinates are in it. Rows are given the coordinates that 0.6 gave to every chunk
  after the first. An existing map is fitted again when its recipe runs. Older runs stay
  readable and their files are not rewritten, so the templates of a 0.6 fit that a
  `model` names stay off the frame its rows are mapped into. Refit before drawing the
  two together.
- Changed: `mapping.chunk_size` is no longer part of the run id. It sets memory use.
  With `knn_method` `faiss` or `faiss-gpu`, a different chunk size can change
  coordinates slightly, because faiss picks its search by the number of rows.
  `mosaic reconcile` reports a run of 0.6 as one whose recorded recipe does not
  reproduce its id, and the runs that read it as needing a recompute. It moves and
  deletes nothing.
- Added: `global-tsne` takes `map_rows`, true by default. False fits and saves the
  embedding and the template coordinates and writes an empty table for each entry. A
  later step maps the rows by naming that run as `model`, with its own `perplexity` and
  `mapping`. `map_rows` enters the run id only when false, and `mapping` then leaves it,
  because such a run reads no mapping setting.
- Fixed: a run that omits `fit` and a run that writes out its defaults now share a run id.
- Changed: a recipe or a `run_feature` call that reads the rows of an unmapped run, or
  that gives `map_rows` false with a `model`, is refused. A params field that reads the
  table of each entry, such as `pair_filter` or a column named as `labels`, is now also
  refused when it names a template step (`extract-templates`,
  `extract-labeled-templates`). A stored recipe whose `pair_filter` names a template
  step is refused now. Before, the filter was silently ignored and every row was kept.

### A refused rename on a network mount no longer deletes a file

No run id, recipe hash, op version, feature version, entry name or golden line moves,
and no file changes its format.

- Fixed: a Linux CIFS mount whose server refused to rename over a file could leave that
  file gone, and mosaic then removed the temporary file that held its new content. Every
  atomic write and every index write now retries a refused rename for up to 30 seconds.
  When it gives up on a file that is gone or empty, it keeps the temporary file and the
  error names it.
- A writer that finds a tracked index absent or empty beside a kept temporary file
  holding the latest generation publishes that file, so no
  `mosaic runs commit --accept-current` is needed.
- A read of a tracked index that is absent and whose latest generation has rows waits
  up to 30 seconds for it, once for each process, before taking it for absent. Verbs
  that only show a dataset do not wait. `input-size` and `settle` report
  `not_yet_verified` (exit 75) when their deadline comes first.

### A `k` above the template rows is refused

No run id, recipe hash, op version, feature version, entry name or golden line moves.

- Changed: recipe validation, and so plan and submit, refuses a `global-kmeans` step
  whose `k`, 100 by default, is above the most rows that the `extract-templates` step
  it reads through `templates` can write. A step that applies a `model`, templates of
  a named run and templates with no known limit, such as those of `global-scaler`, are
  not checked. The recipe is judged as written, and a request's `bind` is not read. A
  recipe that worked only because a request bound its template step to a larger run is
  now refused. Change that step's params to match the run.

### Camera sets, an entry pattern and the lone-store rule

No run id, recipe hash, op version, feature version, index column or golden line moves.

- Changed: a store without a sync uuid, of no camera set, has camera `""` when it is
  newly indexed as the only camera of its entry, with its serial in `camera_serial`
  only. Its flat frame and media paths therefore have no camera folder. An indexed row
  keeps its camera until other media joins its entry. `mosaic scan --reassign` derives
  the camera again unless outputs name the camera.
- Changed: `MediaIndexScope.camera` is `None` by default, and `""` now means no camera.
  An explicit camera now applies to a store with a serial, which kept that serial
  whatever the scope said. A store without one took it before too.
- Changed: a store without a serial, written again by a scope with `camera=None`, keeps
  its indexed camera, which was cleared before.
- Changed: an ordinary scan keeps, and reports, the entry of a store that
  `match_mode: prefix` named from tracks that are gone, where it renamed the store
  before.
- Changed: a scan now leaves out a plain video, or a store without a serial, that would
  join a store which outputs keep at camera `""`, and reports `file_left_out`. It was
  indexed before.
- A source that divides refuses a scan that finds a store of a declared camera set.
- Three writes that were accepted are refused: a file without a camera that would join a
  store that outputs keep at `""`, an explicit camera over a store that outputs keep,
  and a camera that holds `/`, `\` or NUL.
- New: a media source takes `entry_pattern` (`mosaic sources add --entry-pattern`), a
  regex on a video's path below the source whose groups `sequence`, `group` and `camera`
  name its entry, and `camera_sets` (`--camera-set`), the serials of cameras that record
  together. The MCP's `manage_dataset` takes both. Rows that a pattern names have the
  `assignment_source` `scan-pattern`.
- New scan findings: `entry_pattern_missed`, `entry_pattern_unmatched`,
  `identity_kept`, `kept_with_outputs`, `file_left_out`, `camera_named` and
  `camera_unnamed`.
- When a second camera joins a lone store that was tracked, run `mosaic reconcile` and
  then `--apply` ([Several cameras](docs/dataset.md#several-cameras)). A tracks table
  that is not stored is read again only after `mosaic convert-tracks`.
- A dataset with a media source that declares `entry_pattern` or `camera_sets` is saved
  at manifest version 10, which an older mosaic refuses to open. No other dataset needs
  it.

### Features from installed packages

No run id, recipe hash, op version, feature version, entry name or golden line moves.

- New: an installed package declares a feature in the entry point group
  `mosaic.features`, under the feature's `name`, and its object is the feature class. The
  name is `<namespace>__<name>`, each part lowercase letters and digits in words joined
  by single hyphens, and neither part `from`. A converter's `src_format` takes
  underscores and no hyphens, so a one-word namespace serves both. The command line,
  recipes, plans, definitions and the MCP server take such a feature as they take a
  built-in. It loads after the built-ins, once per process. An entry point that cannot
  be registered is refused and recorded, and the other features keep working. A process
  without the package refuses its name and names the group.
- A feature that is decorated in a converter's, a track schema's or a sequence head's
  module is now refused unless an entry point of `mosaic.features` names it, when mosaic
  imports the module. Such a feature was registered once the module loaded, so a package
  that relied on this declares it in `mosaic.features`.
- `register_feature` now refuses a class that would take the registry key or the `name`
  of a class of another module or qualified name, and so refuses a notebook class that
  is named like a built-in's class or slug. Such a class replaced the built-in before.
  A notebook cell run again still replaces its own class. A class whose `name` holds
  `__` is registered under its `name` in `FEATURES`, not under its class name.
- The refusal of an unknown feature, in a command, a recipe, a plan and a reconcile,
  names the group `mosaic.features`, and why the entry point of that name was refused.
- The step catalogs list a feature that is registered after they were first built.
- New column on every feature index, `feature_distribution`: the installed package that
  supplied the feature that computed the entry, as `<distribution> <version>`, blank for
  a built-in, a definition and a class registered in Python. It is recorded and not
  hashed. An index without the column reads it blank, and a served entry keeps the cell
  its row records.

### A model without a run id is refused when there are several fits

No run id, recipe hash, op version, feature version, entry name, index column, table or
golden line moves. No error code, CLI flag or public name is new.

- **Breaking:** a built-in's `model`, or the `init_from` of `sequence-classifier`, that
  names only the feature is refused when the feature's storage holds more than one fit.
  It took the latest fit, which with several cameras could be another camera's. It is
  refused with `definition_model_missing` (reason `unpinned`, every fit in
  `detail.candidates`), by a run before anything is written and by a plan as a problem
  at `params.model` or `params.init_from`. One fit is still taken. Fits of any params,
  scope or version count, linked datasets' fits included.
- To pin: where a recipe holds the fit step, name it as `{"step": <id>}`. Otherwise
  give `{"feature": <storage>, "run_id": <run id>}`, or from Python
  `from_result(result)`.
- This changes what the section below says of an unpinned `model`: which run is pinned
  now does change. The reference is refused where it was pinned to the latest of several
  fits, and no longer raises `AmbiguousTrackLeaf` over two warm-started chains.
- A warm start is a fit. An `init_from` that names only the feature works once, and the
  same call is then refused.
- The cameras of a dataset share one storage, so a feature fitted for two cameras holds
  two fits.
- A plan counts the fits that exist when it is made. A recipe whose own steps write the
  second fit, and whose apply names only the feature, is refused at the apply step.
- `Pipeline.status()`, `load()`, `clean()` and `run()` of a notebook pipeline with such a
  reference raise `DefinitionModelMissing` from the first call where two fits exist.

### Conversions can leave the tracks table unstored

No run id, recipe hash, op version, feature version, entry name or golden line moves.

- New: `convert-tracks` takes `store`, as a param of a recipe step and of `mosaic run`,
  as `mosaic convert-tracks --store table|source` and as
  `Dataset.convert_all_tracks(store=...)`. `table` writes the tracks tables. `source`
  writes none: each table is converted again from its raw files at each read, so they
  must stay reachable. `resample-tracks`, `assign-arenas`, `assign-identities` and label
  conversions that place events by time need a stored table. Unset keeps what each entry
  has and stores a new one. `store` names no variant, and a recipe that does not write
  it keeps its hash and its plan fingerprint. A plan counts a conversion as done by the
  storage asked: with `store: "table"` an entry without a stored table is converted
  again. `mosaic pipeline score` converts the held-out data with the recipe's `store`.
- A conversion with `store: "source"` keeps a table that is stored and current, unless
  it overwrites. It is refused whole, before an entry is converted, where it merges the
  files of a sequence or reads a raw file that holds several sequences.
- Manifest version 9 is for a dataset where a conversion leaves a tracks table
  unstored, so that an older mosaic, which would drop the new index columns, refuses
  to open it. Every mosaic that reads at most manifest version 8, up to and including
  0.33.0, cannot open such a dataset. `Dataset.declare_source_tracks` raises it, and no
  other dataset changes. Once raised, `Dataset.save` keeps it, also from an object
  opened before, and refuses with `ManifestVersionError` to write over a manifest newer
  than this mosaic.
- A conversion that keeps no table converts the raw file, measures the result in a
  scratch file and writes the row. It fails an entry whose raw file is not what the raw
  index records. With `store` unset, a run that would convert again an entry whose row
  keeps no table, from a merge of files or from a raw file of several sequences, is
  refused before it converts anything. `Dataset.convert_one_track` over such an entry
  writes the table. A row without a stored table is made again when the raw index
  records another digest for its file, and then so is a stored table of the same
  variant and file that was converted from another digest.
- A row without a stored table is read only while the raw files, the media and the
  converter version are those it was measured with. A converter upgrade asks for a new
  measurement. A conversion with another converter version or other params writes
  another variant, and stores its tables unless it is asked for `source` again.
- Software that opens a tracks table by its path finds no file for such an entry.
  mosaic-api and its web app report the table as missing.
- A conversion that keeps no table over an entry with a stored table removes that file
  at the end of the run, and in a batch of one attempt after its commit. It keeps a file
  that lies elsewhere than where the conversion would write, a file whose bytes are not
  those the old row records, a file that another row names, a file it cannot examine,
  and every file while the dataset has uncommitted rows. An attempt that is one of
  several in a batch keeps the file. `Dataset.convert_all_tracks` takes `after_commit`
  for the step that removes it in attempt mode.
- `plan_pipeline` reports the two refusals of a conversion that keeps no table as a
  problem of the conversion step, and reports a step that would open the stored table of
  an entry that keeps none, or read a linked row that keeps none. A step starting
  refuses the same way.
- A plan shows what reading tracks that are not stored costs. A planned step has
  `unreachable`, the entries whose raw file cannot be reached, `tracks_reads`, the
  conversions that one entry costs in the step at least, and `converted_bytes`, about
  what the largest measured table takes in memory. All are 0 for a step that reads
  stored tables, one that is complete, and every step that is not a feature step. They
  are new fields of the plan JSON, which an older mosaic refuses to parse, and stay
  out of the plan fingerprint. `plan.cautions`, which the MCP tool `plan_recipe`
  returns, states them and what to do, and `mosaic pipeline plan` adds the conversions
  of one entry over the whole recipe. A feature that reads a recording series declares
  `series_walk`. `plan.cautions` also names, with the command to run, a converter that
  is installed in another version than a variant records, and the entries of a step
  whose raw files or media changed since they were converted.
- Fixed: planning a `convert-labels` step whose `tracks_run_id` references a step raised a
  pydantic `ValidationError` instead of returning the plan.
- Fixed: `Dataset.drop_entries(delete_files=True)` and `Dataset.drop_raw_tracks` keep a
  table, or an appearance table, that a remaining row of the tracks index names, such as
  one that two spellings of an entry share where the file system ignores letter case. A
  remaining row whose file cannot be examined keeps the files that it may name, those of
  its file name and those with a hard link, and a line on standard error names each.
- Fixed: the same two calls delete a table or an appearance table only where it resolves
  to a place inside the dataset's own tracks root. A copy of a dataset whose rows hold
  absolute paths no longer deletes the original's files, and a line on standard error
  says how many files stay.
- Fixed: after they removed the rows, the same two calls raised for a dropped row whose
  file could not be examined. That file now stays, and a line on standard error names
  it. `drop_raw_tracks` also writes `tracks_raw/sequences.csv` before it deletes a
  table, so a deletion that fails no longer leaves that file stale.
- Changed: `select-frames` refuses a tracks row that records no frame axis, as a converted
  row does, from the row, and no longer converts a row of storage `source` first.

### A run that applied a model is refused as a model

No run id, recipe hash, op version, feature version, entry name, index column, table or
golden line moves. No error code, CLI flag or public name is new.

- Changed: a built-in's `model`, or the `init_from` of `sequence-classifier`, that names
  a run which applied a model is refused when the run starts, before anything is written,
  with `definition_model_refused` (reason `is_apply`). The message names the run that
  fitted where the applying run recorded one that can be read and holds a model.
  Otherwise it asks for a run that fitted, and for a `feral` run that applied a
  `model_dir` it asks for the same `model_dir`. It was a `FileNotFoundError` or
  `RuntimeError` without a code, raised after the run root existed. `detail.name` is the
  built-in's name.
- Changed: a plan reports the same text as a problem at `params.model` or
  `params.init_from`. Recipe validation reports a step named as `model` or `init_from`
  that applies a model itself, and names the step that fits where the recipe has one.
- Changed: a `model` without a run id is refused with `definition_model_missing` (reason
  `unpinned`, the fits in `detail.candidates`) when the run it would be pinned to applied
  a model. Two applies no longer raise `AmbiguousTrackLeaf`, from a run or from a plan.
  Which run is pinned does not change.
- Changed: a named run that holds no model and whose `params.json` is missing or
  unreadable is refused with `definition_model_missing` (reason `unfitted`).
- Changed: `Pipeline.status()` and `Pipeline.load()` of a notebook pipeline whose model
  names only the feature raise `DefinitionModelMissing` once the pipeline has done its own
  apply run, which is then the latest run. `status()` returned a table and `load()`
  reported the step as not cached. A second `run()` of that pipeline already failed.
- Changed: `run_pipeline` returns what it did even when the plan it makes after its steps
  have run has a problem, such as a `model` without a run id whose latest run is the
  apply just written. `PipelineRun` does not carry that problem: plan the recipe again to
  see it.
- A run that holds a model file is not refused.

## 0.33.0: one tracks variant for each camera, recipes that track new videos, labels and corrected descriptions for every parameter, track schemas and label converters from installed packages, calibrated cameras and triangulation, and smoothing and stacking that keep gaps and individuals apart

### An exact template pool with no more rows than there are entries

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves. Only runs that failed before give a result now.

- Fixed: `extract-templates` with `pool.allocation="exact"` raised "need at least one
  array to concatenate" when each entry's share of the pool rounded down to 0. That
  happens when the pool has fewer rows than there are entries of similar length, and
  for some counts when it has as many. The entries with the most rows now give one row
  each until the pool is full, the earlier entry first on a tie.

### An empty `.mat` file is refused by name

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Fixed: the error for a `.mat` tracks file that is empty, cut inside its header or
  filled with zeros did not name the file. It now names the file and says that it is
  not a MATLAB v5/v7 MAT-file.
- Fixed: measuring the frames read of converted idTracker tracks stopped at such a source
  file. It now reports the count as not established.

### Calibrated cameras and triangulation

No run id, recipe hash, op version, feature version, entry name, index column, schema or
golden line moves. No op or command reads a camera system, and a dataset does not store
one.

- Added: `mosaic.core.cameras` with `Camera`, `CameraSystem`, `CalibrationRecord`,
  `WorldTransform`, `project`, `undistort`, `read_calibration`, `to_world` and
  `check_calibration`.
- Added: `mosaic.core.triangulation` with `triangulate_points` and `TriangulatedPoints`.
  It solves each point from the cameras that agree on it, and gives a point without
  enough of them a cause.
- `read_calibration` takes the formats `anipose` and `esk`. An `esk` camera without
  one pose (no `word2cam`, null, empty or a list of poses) is skipped and recorded.
- `to_world` requires `meters_per_unit` from the transform or the system, and does not
  assume a default.
- `check_calibration` refuses a system in which a camera's median error is above 5 px.
  It leaves a camera with fewer than four points unchecked.
- Limit: two cameras that face each other fix a point near the line between them
  poorly, and the pixel error does not show it.

### An offline share no longer stops a labels plan or the raw report

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Fixed: when a share refused the examination of a path (`PermissionError`, "Host is
  down"), a plan with a `convert-labels` step on a dataset with a path map raised. The
  plan now reads as it did before the refusal. A conversion that must read a refused
  file still raises.
- Fixed: `mosaic describe --raw` raised over such a share, with or without a path map.
  It now lists a source in `missing_sources`, with none of its pattern misses, when the
  source's path, its folder or one of its listed files is refused. A source with a
  pattern is also listed when it holds a link into an offline share.
- The refused files stay in the report's duplicates and unhashed files. A duplicate does
  not name a source that declares a folder for a file it cannot examine, and never names
  a source that holds a link into an offline share.
- A refused folder below a source's own folder is passed over, as before, and the report
  does not name it.

### A changed entry that a step cannot compute stops the step

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Fixed: when the inputs of an entry changed so that a recipe step found no rows for it,
  the step wrote nothing, its earlier result stayed indexed, and the recipe went on and
  could be scored with it. The step now fails as `coverage_shortfall`, naming the
  entries, whether `run_pipeline`, `run_request` or `mosaic run --graph-request` runs
  it. The earlier result is not removed. With `allow_partial` the step reads `stalled`,
  the steps below read the earlier result, and the step reads `complete-but-drifted`.
  `StepOutcome.stale_entries` names those entries, and a warning does. Backoff and
  quarantine do not count them, so an entry is computed as soon as its rows are back.
  `run_feature` outside a recipe is unchanged.
- The same holds for an entry that fails because one of several inputs holds no rows
  for it, which also stays in `failed_entries`. An earlier result of no rows does not
  stop the step.
- Fixed: `pipeline score` did not say which entries a step lost, so an entry with an
  earlier result was scored from it without a word. The result's `warnings` now name
  the entries of each such step.

### A recipe that tracks covers the videos without tracks

No recipe hash, op version, feature version, entry name, index column or golden line
moves. Some run ids move, as named below.

- Changed: a recipe with a step that turns videos into tracks (a tracker or an
  `infer-*` step) covers the entries that have tracks and the videos that have none,
  with no scope and under a group or sequence selector. Before, once one entry had
  tracks, it passed over every other video and reported success. A recipe submitted
  again after a partly finished per-camera run now covers every entry.
- Moves: in such a recipe, over a dataset with untracked videos beside tracked ones, the
  run id of a step whose identity covers its entries, such as a global fit, and of the
  steps below it, moves. This applies with no scope and under a group or sequence
  selector. A dataset whose every video has tracks, and a recipe without such a step,
  keep their plans and run ids.
- Changed: such a recipe over imported tracks also tracks the videos that have none. One
  that also converts raw files tracks the videos of the entries still to be converted,
  where it used to leave them to the conversion or refuse the submission.
- Changed: a recipe that converts raw files and tracks videos gives an entry of both two
  tracks variants. A feature step that reads the tracks with no `tracks` reference is now
  refused when the recipe is planned, wherever it stands among the two steps and whatever
  its step scope. Such a recipe was mostly refused after the tracker had run. Some
  one-camera recipes finished, because the tracker passed over the converted entry. The
  refusal names the entries and the remedy: give the step a `tracks` reference, or leave
  the entries out of the conversion with a step scope. A raw file that fails to convert
  counts too, because a plan cannot know that it will.
- Changed: a recipe whose scope names some cameras of a recording without a group and
  sequence name, but not all, is refused by a tracker or `infer-*` step, which reads them
  together. Before, the step failed with a coverage shortfall.
- Changed: a submitted request of such a recipe keeps to the entries that it was
  submitted with: those that its plan covered and those that its conversion steps had
  yet to convert. A video or a raw file added while it runs waits for the next
  submission, also when another run tracks or converts it, and an entry whose video or
  tracks are removed stays in the request. One with no video whose converted table is
  removed is left out until the conversion step converts it again. Raw files that name
  no sequence are the exception: their entries are known only once converted, so those
  that the recipe's conversions give are covered whenever the file was added. A video
  that arrives for an entry submitted with tracks or a raw file to convert is still
  tracked. Adding a camera to a recording without a group and sequence name refuses a
  request that has yet to track it. The request file records the entries under
  `submitted_entries`, so an older mosaic cannot read the request file of such a recipe.
  A request file written before reads as before.
- Changed: such a recipe without a `convert-tracks` step is refused at submission when it
  covers no entry, as when the dataset has no indexed media. `mosaic pipeline submit`
  exits 1 with the refusal, and `mosaic pipeline run` exits 65.
- Changed: a feature step that reads the tracks with no `tracks` reference is refused at
  submission when a tracker of the recipe will track an entry that an earlier request
  converted. It used to be refused after the tracker had run. With `allow_partial`, a
  recipe whose tracker gave the converted entry no table could finish before.
- Added: the report of `mosaic pipeline score` lists under `unscored` each model name and
  camera that got no score, with the reason. The list is empty when all were scored.
- Changed: `mosaic pipeline score` covers the entries that have tracks and the held-out
  ones, and tracks no other video of the study.
- Fixed: a tracker or `infer-*` step of a recipe passed over a video that the media index
  holds with no group and no sequence, and failed with a coverage shortfall. The `asked`
  list of such a step in a plan names it with a blank group and sequence. Its tracks keep
  the name of its file's stem.
- If you do not want those videos tracked, scope the request: name the entries
  (`--entry`, `--tag`, a saved selection) or groups that hold no such video. A step scope
  that leaves them out of the tracking step alone refuses the steps that read it.
- A tracking step with `convert_to_tracks` off, or one that a bind leaves unread, adds
  no video.

### Every reader understands a tracks row of storage `source`

No run id, recipe hash, op version, feature version, entry name or golden line moves.

- New: `tracks/index.csv` ends with the columns `storage`, `table_columns`,
  `source_companions` and `converter_params`. They are blank on a row whose table is a
  file, and an index without them reads as blank. A row of storage `source` records a
  conversion whose table is not stored: `mosaic reindex` and `mosaic reconcile` keep it,
  and `mosaic measure-tracks` leaves its cells. No command writes such a row yet.
- New: a row of storage `source` counts as a table that exists, whether or not its raw
  file is reachable, so the entries of a dataset, its coverage and summary, a manifest,
  the run ids of features and the remainder of a conversion answer as for a stored
  table.
- New: every read of the rows of a `source` row converts its raw file into a scratch
  file outside the dataset and removes it again: a feature run, `load_tracks`,
  `yield_sequences`, a read of values, `select-frames` and `mosaic preview`. A
  conversion that is refused or fails raises `SourceReadFailed`, which names the entry,
  the cause and a remedy. In a feature run it fails the entry, and the entry whose
  overlap neighbor it is, and the others are computed. A fit that needs the entry fails
  the run. A `source` row of a linked dataset is not converted. Its read fails, and the
  message gives the command that stores the table.
- New: `mosaic preview` and the MCP's `preview_output` report `storage`, `table` or
  `source`, and `path` names the raw file of a `source` row. Such a preview that
  cannot convert is a `conflict`. What a converter prints goes to standard error.
- New: the operations that need the stored file refuse a `source` row before they write:
  `resample-tracks`, `assign-arenas`, `assign-identities`, `upgrade-tracks`,
  `tracks_to_yolo_pose`, a label conversion that places labels on tracks, and a
  conversion of a window of another dataset's tracks. The message gives the command that
  stores the entry's table, with `--store table`. That option arrives together with the
  first command that writes such a row.
- New: `mosaic reconcile` moves a variant of `source` rows with its rows and
  `params.json`. It refuses a move to an id that has `source` rows, and after an
  interrupted move it keeps the `source` rows that a conversion has since written under
  the new id. A variant that has `source` rows under its old id, with its directory there
  again, is reported as left in both places.
- New: dropping a `source` row (`Dataset.drop_entries` with `delete_files`,
  `Dataset.drop_raw_tracks`, `delete_set`) removes no file.
- Added: `ConvertedOnRead`, `TableReference` and `SourceReadFailed` in
  `mosaic.core.pipeline`.
- Fixed: what a library prints during a call of `mosaic agent serve` could reach
  standard output when the server ended. It goes to standard error.
- Fixed: what a process worker prints no longer reaches standard output, so
  `--parallel-mode process` with `--json` prints one JSON value. The standard output of
  every process worker is its standard error, so a script that collects the prints of a
  run in process mode reads them there.
- Fixed: a raw tracks file that cannot be examined, on a share that is offline, no
  longer fails the remainder of a `convert-tracks` step, nor a plan or a preview that
  holds one.
- Fixed: `Dataset.convert_one_track` leaves `source_md5` blank in `tracks/index.csv` for
  a raw row whose `md5` cell is NaN. It recorded `nan`.
- Changed: the message of `mosaic reconcile --stop-on-error` lists what was applied
  first and ends with the error.

#### Breaking changes to the Python API

Each of these now takes or gives a `TableReference` of
`mosaic.core.pipeline.table_reference`: a `StoredTable`, or a `ConvertedOnRead` for a row
of storage `source`. `table.path` gives the path, which names no file for the second.

- Changed: the pairs of `mosaic.core.pipeline.FileSpecs`, and with them of
  `ManifestEntry.file_specs`, `prev_file_specs` and `next_file_specs`.
- Changed: `ValuesEntry.paths` in `mosaic.core.pipeline.values`.
- Changed: in `mosaic.core.pipeline.loading`, `load_entry_data` with its `read_frame`,
  `load_neighbor`, `load_parquet_dataframe`, whose first parameter is now `table`, and
  `entry_summary_join`.
- Changed: `ValueSelection.read_entry` with its `read_frame` in
  `mosaic.core.pipeline.run`.
- Changed: `ResolvedInput.path_map` and `path_map_all` in
  `mosaic.core.pipeline.manifest`.
- Changed: `SeriesMemberFiles.file_specs` in `mosaic.core.pipeline.series_layout`.
- Changed: `NeighborLoad.file_specs` and `EntryLoad.file_specs` in
  `mosaic.core.pipeline.entry_task`.
- Changed: `ConversionFacts.tables` and `ConversionFacts.located_table` in
  `mosaic.core.dataset`, which `Dataset.conversion_facts` returns.

One function is gone:

- Removed: `discard_empty_labels_variant` in `mosaic.core.pipeline.labels_identity`. A
  label conversion that is refused records no variant, so it has none to remove.

### A step with every entry left out computes nothing

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Fixed: a recipe step whose entries are all left out, as under `--allow-partial` when
  each entry of the request's scope is quarantined, computed every entry of the dataset.
  An op such as `resample-tracks` then wrote a tracks variant that made later reads
  ambiguous. Such a step now computes nothing, reads `cached` over no entry and records
  no run id. If a request ran into this, look for runs and tracks variants that cover
  more entries than its scope. With entries left out after repeated failures, the
  attempt and its request read `partial`.
- Fixed: a scope that holds an empty list, such as `run_pipeline(scope=Scope(entries=[]))`
  or `"entries": []` given to the MCP `plan_recipe` and `submit_pipeline`, ran or planned
  every entry. It is now refused before anything is recorded, as `run_feature` refuses it.
- Fixed: a Python scope of `groups` or `sequences` that the dataset does not hold ran a
  recipe's steps over every entry. `submit_request` and `run_pipeline` now refuse it
  with `UnknownScopeNames` before anything is recorded. A recipe with a conversion step
  is not refused this way, since its raw files can add entries.
- Changed: a step that reads a step with every entry left out, through `inputs`, `tracks`
  or a reference in `params`, is refused `upstream_empty`. A step that is only ordered
  `after` it runs.
- Changed: a step is refused `parent_unrecorded` while a step that it reads has no run,
  in place of reading the latest run of that step's storage.

### The Fourier form of the motionmapper wavelet

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves. The run-id goldens gain one line for the Fourier form of each feature.

- Added: `individual-wavelet` and `pair-wavelet` take `kernel: sampled | fourier` under
  `method: motionmapper`. `sampled` is the default and the transform since 0.29.0.
  `fourier` gives the values of the transform before 0.29.0, and is meant for matching
  results that were made with it. Near half the frame rate its values depend on the whole
  series and on its length. It is refused under `method: pywt`, and under
  `series: recording`, which reads only a bounded window beside each entry.
- A `fourier` run gets a new run id. A stored run from before 0.29.0 is not reused, since
  the feature versions have risen since then.
- Changed: `mosaic reconcile` reports a `motionmapper` run without a `kernel` term, one
  from before 0.29.0, as `identity_shift_recompute` and does not move it. Before, it could
  move such a run to the run id of the sampled kernel, with its old values.

### Track schemas from installed packages

No run id, recipe hash, op version, feature version, entry name or golden line moves. The
tracks index gains two columns, `std_format_base` and `std_format_space`.

- Added: an installed package can declare a track schema in the entry point group
  `mosaic.track_schemas`, under a `<namespace>__<name>` name. An entry point is refused,
  with its reason, when its name breaks the rule, is declared twice or differs from the
  schema's name, when it fails to load, or when its schema has no space, declared or
  inherited. A refused entry point does not affect the built-ins.
- Added: `tracks/index.csv` has two columns after `std_format`. `std_format_base` is the
  nearest built-in schema that the table's schema builds on, and `std_format_space` is its
  coordinate space. They are part of no identifier. Older rows are blank, and an index
  without the columns still reads. An older mosaic that writes the index drops both.
  Converting an entry again with `--overwrite` fills them.
- Changed: a table whose schema is not installed is read by that record. It runs beside
  tables of its built-in schema's family, a feature refuses it by its recorded space, and
  `resample-tracks`, `assign-arenas` and `assign-identities` accept it when it records a
  built-in base.
- Changed: a feature that does not accept every space warns when it reads tracks of an
  unregistered schema with no recorded space. Messages about an unknown schema name the
  schema and the entry point group.
- Changed: a table whose recorded base or space differs from the installed schema's is
  refused, and the message gives both.
- Changed: a plan reports a step whose bound stored run reads tracks tables of mixed
  schema families as a problem at `inputs`, and a submit refuses it with
  `schema_family_mismatch`. Before, a bare error left the plan.
- Changed: `register_track_schema` raises `ValueError` for a different definition under a
  name that another module registered. Before, the later definition replaced the earlier
  one. A module can still replace its own schema.

### Smoothing no longer counts a missing value as 0

The run ids of `speed-angvel` with `smooth_window` set move, and so do those of
`trajectory-smooth` with `savgol_window` set, unless it sets both `interpolate_centroid`
and `interpolate_pose`. In the run-id goldens only the two `speed-angvel` lines with
`smooth_window` move. No feature version, other run id of the two features, entry name
or index column moves.

- Fixed: `speed-angvel` and `trajectory-smooth` filled a missing speed or position with 0
  before the Savitzky-Golay filter, which gave wrong values in the rows beside it,
  without a warning. Each run of consecutive rows that have a value is now filtered
  alone, and a missing row stays missing. In `trajectory-smooth` a run of fewer rows than
  `savgol_window` is left unsmoothed. In `speed-angvel` it takes the largest odd window
  that fits, and a run of fewer than 3 rows keeps its unsmoothed speed.
- Wrong values, `speed-angvel` with `smooth_window`: `speed_smooth` beside every missing
  speed, and at the start of every track, whose first row has no speed. Its other columns
  are right.
- Wrong values, `trajectory-smooth` with `savgol_window`: beside a gap, the centroid with
  `interpolate_centroid` off and the body points with `interpolate_pose` off were wrong,
  usually pulled toward (0, 0). A column of `angle_columns` with `interpolate_pose` off
  was biased, mostly where the angle turns.
- Right values: a `trajectory-smooth` run with both interpolations, which keeps its run
  id, and one over tables without a gap, which gets a new run id and the same values.
- One-time recompute: run the steps with a moved run id again, and everything computed
  from them, fitted models included. The old runs stay on disk under their run ids. A
  step that names an old run by its run id keeps reading it. Point such a step at the
  new run. `mosaic reconcile` reports an old run as `identity_shift_recompute` and does
  not move it.
- Changed: the declared temporal reach counts the window that is fitted beside a gap or
  a track end. It is at least `smooth_window` rows for `speed-angvel`. For
  `trajectory-smooth` without interpolation it is at least `savgol_window - 1` rows plus
  half of `median_window`. A plan can now refuse a `cv_gap_frames` that it accepted.
- Added: `Params.value_terms` names the identity keys that mark a change of the computed
  values, which `mosaic reconcile` reads to recognize a run from before the change.

### Label converters from installed packages

No run id, recipe hash, op version, feature version, entry name or golden line moves. The
labels index gains one column, `converter_distribution`.

- Added: an installed package can declare label converters in the entry point group
  `mosaic.label_converters`, under the name `"<src_format>.<label_kind>"`, such as
  `"acme__ethovision_csv.behavior"`, which `pyproject.toml` takes in quotes. The format
  part is a namespace and a name joined by `__`, as for a track converter.
  `mosaic scan --kind labels`, `mosaic convert-labels` and a queue's workers find the
  converter wherever the package is installed. An entry point is refused when its name
  breaks the rule or differs from the class, when it collides with a built-in or another
  entry point, when its class or `version` is not usable, when it fails to load, or when
  its class names sequences by another rule than its format's other converters or is the
  second to answer undeclared kinds. A refused entry point does not affect the built-ins,
  and naming its format raises the reason with the entry point and its package.
- Added: the labels index records the package and version that supplied an installed
  converter in the column `converter_distribution`. It is blank for built-in converters
  and older rows, and is part of no identifier. An index without the column still reads.
- Changed: `ensure_label_converters_registered` registers the built-in label converters
  on every call, also when a caller registered a converter first. Before, such a caller
  kept only its own converter. It now has the built-ins beside it, and pays the import
  of `mosaic.behavior`.
- Changed: `register_label_converter` refuses a `(src_format, label_kind)` pair that a
  class of another module or qualified name holds, naming both, where it overwrote the
  registered class. Running a notebook cell again still replaces its own class.
- Changed: a built-in label converter that answers undeclared kinds of its format answers
  them before any other converter of that format, whatever the order of registration.
- Changed: messages about label converters write a pair as `<src_format>.<label_kind>`,
  as the entry point does, instead of `<src_format>/<label_kind>`, and name the entry
  point group.
- Removed: `mosaic.core.track_converter.InstalledConverterState`.
  `mosaic.entry_points.InstalledState` replaces it for every entry point group.

### `load_tracks` refuses a variant that the entry lacks

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Fixed: `Dataset.load_tracks(run_id=...)` raises `FileNotFoundError` when the entry has
  no tracks in the named variant, and lists the variants it has. It also raises when
  the index holds several rows of the entry in that variant. Before, both converted
  the raw file with the converter's default params, or with `convert_params`, and
  returned that table without a message. A call without `run_id` still converts an
  entry that has no tracks.

### `mosaic convert-tracks` refuses a name that the dataset lacks

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Changed: `mosaic convert-tracks` refuses an entry, group or sequence that the dataset
  does not hold, given by `--entries`, `--groups`, `--sequences` or a saved selection. It
  exits 1 before anything is converted or recorded, names up to five, and reports the kind
  `not_found` under `--json`, as `mosaic run --kind convert-tracks` does. Before, it
  converted the other entries and exited 0, so a command that passed with a misspelled or
  departed entry now fails. Entries that the raw index lists are held, those that only a
  promoted correction names included. A scope whose names all exist and select no raw row
  is refused as before. `mosaic run --kind convert-tracks` now accepts an entry that only
  a promoted correction names, which it refused.
- Changed: a name that a file holding several sequences may hold is accepted until the
  file is read. When the file turns out not to hold it, `mosaic convert-tracks` and
  `mosaic run --kind convert-tracks` convert the other entries, keep them, and exit 1.
  `mosaic convert-tracks` prints its report as usual and names up to five of the missing
  names on standard error. Its `--json` report gains the key `not_found`, with the names
  under `entries`, `groups` and `sequences`, each empty when all were found, and its
  `status` is `partial`, or `failed` when nothing converted. `mosaic run` reports the kind
  `not_found` under `--json` and records the attempt as failed. A name that a file which
  could not be read may hold is not reported. When the command converts one format and
  scanned files of another format name no sequence, those files are not read, and the
  message says that the names were not found by the conversion of that format.
- An unscoped command, a `convert-tracks` step of a recipe and `Dataset.convert_all_tracks`
  do not change.

### A tracks table is read through a reference to it

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Added: `mosaic.core.pipeline.StoredTable`, a reference to a parquet table, with
  `exists`, `is_file`, `footer`, `column_names` and `opened`. Its `path` is the file.
- Added: `row_tables`, `row_table` and `located_row_table` in
  `mosaic.core.pipeline.tracks_index`, which give the reference of a tracks row, and
  `ROW_TABLE_COLUMNS`, the columns that a row needs for it, with `rows_with_tables`,
  which narrows a frame and keeps them. `tracks_row_table` does not change, and
  `located_tracks_table` gives `None` for a row of storage `source`, which has no file.
- Added: `conversion_is_done` and `storage_to_write` beside them.

#### Breaking changes to the Python API

Each type that had the `Path` of a tracks table now has a reference to it. They are
listed under the same heading of the section on rows of storage `source`, above.

### `mosaic agent install` writes a skill for consolidating an analysis

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Added: `mosaic agent install` writes the skill
  `.claude/skills/consolidate-into-mosaic/SKILL.md`, which turns a finished analysis into
  feature definitions, a saved recipe and notes in a dataset, and picks one up again. The
  block in `CLAUDE.md` and `AGENTS.md` names it. Run the command again in a project to
  get it.
- Changed: the stub skill and the block tell an agent to list the sections of the guide
  and read it in parts, because a tool cuts the whole guide.

### A scope that names what the dataset lacks is refused

No run id, recipe hash, entry name, index column or golden line moves.

- Changed: `mosaic run` with `--feature` or `--kind`, `mosaic pipeline plan`, `submit`
  and `run`, and the MCP `plan_recipe` and `submit_pipeline` refuse an entry, group or
  sequence, in a scope or a step scope, that the dataset does not hold, and groups and
  sequences that no entry is in together. They exit 1 before anything runs or is
  recorded, name up to five, and report the kind `not_found` under `--json`. Before,
  the run computed the other entries and reported `finished`, so a command that passed
  with a misspelled or departed entry, a saved selection's among them, now fails. Entries
  that a scan lists before conversion are held, and a name that a file not yet converted
  may hold is accepted by the conversion and by a recipe that converts it. A plan accepts
  a group that `--assume-added` names. Python calls are not checked.

### Examples in `Declared`, and a plan that names the columns a step will lack

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Added: `Declared(..., examples=[...])` suggests values for a parameter, and the built-in
  steps state their examples there. The published schemas keep the same `examples`.
- Fixed: a feature definition can subclass a built-in feature whose params have examples,
  such as `EgocentricCrop` or `PairFacing`, without declaring the parent's fields again.
  The guide on writing a feature lists the built-ins that can be extended. The others stay
  refused for other reasons, such as validators or references to runs.
- Changed: the sidecar of a definition records the examples of its parameters, written or
  inherited, at format version 4, which an older mosaic refuses. A sidecar without
  examples or labels keeps its bytes and its earlier version. A stored definition still
  loads when mosaic adds or changes an inherited example.
- Changed: the refusal of `Field(examples=...)` in a feature definition now says to use
  `Declared(..., examples=[...])`.
- Added: a plan cautions at a step whose output will or may lack a column that follows
  from a column of its input, such as `angvel` and `angvel_step` of `speed-angvel` or
  `nn_delta_angle` of `nearest-neighbor` over tracks without `ANGLE`. The caution names
  the missing columns and, where a `derive-columns` step can write the input column, says
  so. It never refuses the plan, and `validate_recipe` does not report it.
- Added: the detail of a step type (MCP `describe_step_types` with names, and the CLI's
  step type detail) lists in `conditional_provides` the output columns that depend on a
  param or on an input column, each with its condition. `provides` keeps its meaning, and
  a step type without such columns omits the field.

### A wait finds files that network storage keeps hidden

No run id, recipe hash, entry name, index column, record format or golden line moves.
The visibility limit, the refusals and their codes are unchanged.

- Fixed: on an NFS mount that two servers serve, a new file can stay hidden from another
  machine until its folder changes. A commit could then refuse with `rows_not_visible`,
  or a following job with `parent_uncommitted`, although the file was there. A command
  that writes a dataset now creates and removes a temporary file in the folders it waits
  on, first after 120 seconds, or half the visibility limit when that is sooner.
- Fixed: a commit placed long after its jobs ended does this once at its start. It no
  longer reads a hidden rows file as missing, which raised `RowsFileCorrupt` or finished
  without the rows of a killed job. A commit of one job that was killed now also lists
  the entries it did not reach when the record of its expected entries was hidden.
- Changed: a `mosaic runs commit --expect-tasks` that has rows to commit takes at least
  15 seconds at the default limit. A `mosaic runs commit` of one job that has no record of
  expected entries also waits up to 15 seconds before it goes on. A late commit can wait
  up to 15 seconds longer before it gives up on the missing rows file of a job that has
  ended. A job that commits its own rows as it ends does not wait.
- Unchanged: read-only commands, dry runs and `mosaic pipeline input-size` do not write.
  Folders outside the dataset's directory are left alone.

### An edge fill limit of 0 fills nothing

No run id, recipe hash, entry name, index column or golden line moves.

- Fixed: `edge_fill_limit=0` in a feature's `interpolation` was accepted and then
  failed every entry with `Limit must be greater than 0`. It now skips the fill that
  follows interpolation.

### The agent guide in parts over MCP, and the old import routes of `mosaic.behavior` removed

No run id, recipe hash, op version, feature version, entry name, index column or golden
line moves.

- Removed: the deprecated `mosaic.behavior.tracking` and `mosaic.behavior.media`. Use
  `from mosaic import tracking` and `from mosaic.core import media`. An old import, such
  as `from mosaic.behavior import tracking`, now fails with `ImportError`, and attribute
  access, such as `mosaic.behavior.tracking`, with `AttributeError`.
- Changed: the MCP resource `mosaic://guide` is a contents list of the agent guide and no
  longer its whole text, because a client may cut a large resource down to a short
  preview. `mosaic agent guide` and the installed `SKILL.md` still give the whole guide.
- Added: the MCP resource `mosaic://guide/{section}`, one part of the guide, such as
  `mosaic://guide/running-features`. An unknown part is a not-found error that lists the
  parts.
- Changed: the guide has subheadings in "Track tables", "Running features" and "Mosaic's
  MCP tools".

### A media write that assigns a sequence keeps each file's scale

No run id, recipe hash, op version, entry name, index column or golden line moves.

- Fixed: `write_media_index` and `rearrange_media` keep the `cm_per_pixel` of each file
  whose media row they write again, as a scan does. Reordering a calibrated sequence, or
  appending a clip to its folder, cleared its scale, and `scale-to-cm` and `hidra` then
  refused the sequence. A sequence that already lost its scale needs
  `set_media_calibration` once more.
- Changed: a file also keeps its scale in another sequence and with new content.
  Calibrate again after you replace a video with one of another scale.

### `temporal-stack` stacks each individual of an entry alone

`temporal-stack` changes version, which moves its run ids. In the run-id goldens only its
two lines move, by their version segment. No other feature's version, recipe hash, entry
name, index column or golden line moves.

- Fixed: `temporal-stack` stacked an entry of several individuals as one block. The
  offsets, the `sigma_stack` smoothing and the pooled statistics of a row read rows of
  other individuals, without a warning. Each individual of a table with `id` is now
  stacked alone, in frame order, and the rows keep the order of the input.
- Wrong values: every stored run of `temporal-stack` 0.7 or older over entries with two
  or more individuals and no `id1` and `id2`, unless it set neither an offset, nor
  smoothing, nor a pooled statistic (the defaults set all three). In a table sorted by
  individual, the rows near the ends of an individual's track are wrong. In a table
  sorted by frame, as `nearest-neighbor`, `body-length` and `ffgroups` write it, nearly
  every row is. After `speed-angvel`, whose first row per individual is empty, some of
  those values are missing instead of mixed. The templates, scalers, clusters and
  classifiers fitted on such a run are affected too.
- Right values: a run over pair tables, over entries of one individual in frame order, or
  over a table without `id`. The new version gives the same values.
- Changed: a row with a missing `id` stays in the output, and each of its stacked and
  pooled columns is missing. It was stacked with the rows beside it.
- Refused: a table with `id` and neither a `frame` nor a `time` column. The step needs one
  of them to order an individual's rows.
- Version bump: `temporal-stack` 0.8.
- One-time recompute: every `temporal-stack` run moves to a new run id and recomputes
  once, runs with right values included, and so do the features downstream of it. The
  old runs stay on disk under their run ids. A step that names an old run by its run id
  keeps reading it. Point such a step at the new run.
- Fixed: `feature_template__per_sequence.py` computed a table of several individuals as
  one block. It now splits its input with `iter_series`. A feature or a `def:` definition
  copied from it can have the fault: check that its `apply` splits the rows by `id`, and
  bump its `version` with the correction.
- Added: a conformance test compares each individual's rows with the rows that a feature
  gives it alone, for the features that treat each individual on its own.

### The keypoint-MoSeq environment installs on a Mac

No run id, recipe hash, op version, entry name, index column or golden line moves.

- Fixed: the keypoint-MoSeq environment installs on a Mac with Apple silicon and
  macOS 13 or later. Build it there with `uv sync --python 3.12`. JAX's CUDA plugin is
  limited to Linux, where the environment still includes it. A fit on Linux uses an
  NVIDIA GPU only if CUDA 12 and cuDNN are installed on the machine, as before. A long
  fit on the CPU takes days.
- Fixed: on a Mac, a `kpms` fit no longer opens plot windows and waits until they are
  closed.
- Changed: the environment pins `keypoint-moseq` 0.6.8, the version it already locked,
  and its lock includes the `pydantic` that the runner needs. An environment that is
  already built keeps working if it has `pydantic` 2.5 or later.

### Help cards on choosing a parameter's value

No run id of a built-in step, recipe hash, entry name, index column or golden line
moves.

- Added: help cards for some parameters, one YAML file each in
  `mosaic/core/help_cards/`. A card says how to choose the value, what to start from
  and on what basis, and how to check the choice.
- Added: `mosaic features help [NAME]` prints the cards of a card name, a parameter
  or a step type, and lists all cards without a name. `--json` prints them as
  `{"cards": [...]}`.
- Added: the MCP resource `mosaic://help/{name}`, the same document.
- Added: the reference page "Help cards".
- Added: a param row of `describe_step_types` and of
  `mosaic features describe --json` names its card in `help_card`. A row without a
  card has no such key. The parameter table of `mosaic features describe` and
  `mosaic pipeline catalog <name>` has a `help_card` column when a param has a card.
- Fixed: `ffgroups.distance_cutoff` no longer declares the unit `px`, and its
  description says that it is in position units. The feature uses the unit of the
  tracks.

### A playback file for an image store

No run id, recipe hash, op version, entry name, index column or golden line moves.
`mosaic-media>=0.3.9` is required.

- Added: `transcode` with target `playback` accepts an image store or a division of one.
  It writes one mp4 for each media index row,
  `<video_uuid>.<recipe_hash>.playback.mp4`, with the store's frames at the store's frame
  rate and the playback keyframe interval, and links it in `playback_derivative_path`. A
  store always encodes on the CPU.
- Refused: the `analysis` target still refuses a store, and its message now names
  `export-store`.
- Fixed: a playback transcode whose scope holds an image store no longer refuses the
  whole run.
- Changed: `transcode_required(row, "playback")` answers True for every image store row.
  `mosaic inventory` counts a store or division without a playback file under
  `needs_transcode` and `needs_transcode:image_store` of `transcode:playback`, so a
  dataset with stores can now read as incomplete there. The stored verdict cells do not
  change, and a store is still read directly for analysis.
- Unchanged: `prune-media` keeps a store's current playback file and deletes a superseded
  one. `prune-exports` leaves playback files alone and does not list them.

### A map of where neighbors sit

No run id, recipe hash, entry name, index column or existing golden line moves.

- Added: `neighbor-map` (version 0.1), a feature that counts the neighbor offsets of
  `neighbor-delta-response` or `pair-position` on a square grid around the focal
  individual. It writes one row per bin: `group`, `sequence`, `bin_x`, `bin_y`,
  `x_center`, `y_center`, `count`, `observations` and `density`, the neighbors per focal
  observation and per squared unit of the offsets. `half_width` is required and is in
  the unit of the offsets.
- Unchanged: the `occupancy` metric of `nn-delta-bins`.

### Labels for every parameter, and corrected parameter descriptions

No run id, recipe hash, entry name, index column or golden line moves. No default or
unit changes, and no built-in step behaves differently. Every parameter of the built-in
steps and converters has a label, except the fields inside the plan that
`retire-recipes` takes in `retirement`, which nobody fills in by hand. See "descriptive
names and focus lists for parameters" below.

- Changed: the params of a feature definition may hold `HidraHead`, which was refused
  before. An older toolkit refuses to load such a definition.
- Fixed: the description of `match_thresh` of every Ultralytics tracker said that it is
  a similarity that must be reached. It is the highest cost of an association, 1 minus
  the overlap, so raising it accepts weaker matches. Check a value that was tuned by
  the old text, which pointed the other way.
- Fixed: `reid_weight` and `iou_weight` of `tracktrack` say that they are not applied
  without re-identification or an appearance embedding.
- Fixed: `track_high_thresh` and `track_low_thresh` of `tracktrack` had the texts of
  the other trackers. It matches detections between the two in the same pass as the
  confident ones, with `penalty_p` added to their cost, and discards those at or below
  the low one. `track_high_thresh` is labeled "Minimum confidence without penalty".
- Fixed: `require_facing` and `max_inv_orientation_diff_deg` of
  `pair-interaction-filter` say that only the two headings are compared, so the heading
  test also accepts a back-to-back pair. `shift_dist` makes the distance check stricter
  for such a pair.
- Fixed: `linear_interp_limit` and `edge_fill_limit` of the pair features'
  `interpolation` say that a long gap is partly filled from both sides, and that a
  value still missing in a kept row takes the column's median.
- Fixed: `arhmm` `series` says that a missing value reads as 0, which is the column mean
  only with `standardize`.
- Fixed: `downscale` of `overlay` says that it multiplies the frame's width
  and height, so 0.5 halves them and 2 doubles them.
- Fixed: `margin_factor` of `egocentric-crop` and
  `interaction-crop-pipeline` is the side of the region read before rotation, as a
  multiple of the larger side of the crop, and is read only with `rotate_to_heading`. It
  was described as an extra margin.
- Fixed: `freeze_encoder` of `train-localizer` says that it trains only the weights of
  the two 1x1 convolutions of the output head, and that the batch-normalization
  statistics of the other layers still update.
- Fixed: `prefilter` of `resample-tracks` is a speed, not a displacement.
- Changed: `conf_threshold` and `batch_size` of `infer-localizer`, which it does not
  read, are marked `x-mosaic-unwired`. `describe_step_types` leaves them out of the
  param rows, and they are still accepted.

### One tracks variant for each camera, and media variants that hold every camera

No recipe hash, entry name or golden line moves. A tracker or `infer-*` run that names a
camera has a run id of its own.

**On a dataset with several cameras, run `mosaic reconcile --apply` after upgrading,
before any feature or recipe.** Until then a feature that names no tracks variant finds
no tracks on the entries of several cameras, and a recipe with a tracking step tracks
those entries again, once per camera.

#### Upgrade steps for a dataset with several cameras

The
[guide](docs/guides/pipelines/keep-organized.md#tracks-of-several-cameras-that-name-none)
gives the detail of steps 1 to 3 and 6 to 9. Reconcile names the scorings of the dataset
it runs on and of those it links. In a dataset that links this one, save the new scoring
revisions, update the ids and compute the feature runs again yourself. The `--json`
report of reconcile lists each old and new id.

1. Do not run `mosaic reindex` or `mosaic sweep-tracking` before step 3. They can remove
   the records that tell which camera a variant read, and now warn when they do. Without
   the records a variant can move to the id of the wrong camera, or has to be tracked
   again.
2. Run `mosaic reconcile`, the dry run. When standard error names a scoring whose
   revisions link a variant that moves, save a new revision of it that links the new id
   beside the old one, in the app that wrote it or with `write_scoring_revision`. A
   revision that links only the old id labels no tracks after the move.
3. Run `mosaic reconcile --apply`, and read `errors` in its `--json` report. Running it
   again finishes an interrupted or partly failed pass. A server that manages the
   dataset can refuse its maintenance while reconcile reports such tracks, and its
   records of runs keep the old ids.
4. A recipe needs no `camera`: a plan copies a tracker or `infer-*` step without one
   for each camera. Where a `bind` or `pins` names such a step, name
   `<step>@<camera>`.
5. Run again each `preprocess` recipe whose variant reads `partial`, which adds the
   missing cameras. Tracking a camera that the media variant lacks fails.
6. Track again each variant that is reported as `identity_shift_recompute`, once for
   each camera, with `--entries` naming its entries of several cameras. Tracks of
   `infer-pose` and `infer-points` 0.1 and 0.2 and of `infer-localizer` 0.1 are always
   among them. Name the variant that a feature reads with `--tracks-run-id`.
7. Update the references that keep an old id, which is unknown after a move:
   `tracks_run_id`, `bind` and `pins` of a request, `source_tracks_run_id` of
   `assign-arenas`, `assign-identities`, `resample-tracks` and `select-frames`,
   `tracks_run_id` of `convert-labels`, and the frame selections that `select-frames`
   recorded. Labels placed on a moved variant keep their id and stay readable.
   Converting them again over the new id makes a second labels variant. Name one with
   `labels_run_id`, or remove the old one.
8. Compute again what does not follow a move: the tracks that `resample-tracks`,
   `assign-arenas` or `assign-identities` made from a moved or tracked-again variant,
   each feature run that reconcile reports, and the feature runs over a moved variant in
   a dataset that links this one. After a move, a read that names no variant refuses an
   entry of several cameras that has such tracks beside the moved variant. Name the
   variant to read.
9. Render again, with `overwrite`, each overlay made with an explicit `camera=` over
   tracks that record no camera. It keeps its run id and is served from cache, and it
   may show one camera's coordinates on another's video.
10. Convert again the output of `tracks_to_yolo_pose` that [Pose datasets from
    tracks](#pose-datasets-from-tracks) names. Some datasets of single cameras need this
    too.

#### The camera that a tracker or an inference op reads

- Added: the `camera` param of every tracker and `infer-*` op, the media index's
  `camera` cell of the camera to read (`--set camera=NAME`). It is part of the run id
  only when set, so two cameras give two runs and two tracks variants, each on the
  frame axis of its camera. Its label is "Camera name".
- Changed: with `camera` unset, an entry of several cameras fails alone with
  `camera_required`. The run reads `partial`, or fails when it loses every entry.
  Before, the run read its first camera alone. The tables that an earlier run wrote for
  these entries stay.
- A run whose scope names an entry without the named camera fails that entry with
  `camera_absent`. An unscoped run leaves such entries out, and says so when no entry
  holds the camera.
- Changed: a tracker, an `infer-*` op, `mosaic prerequisites` and a pipeline plan route
  only the camera that they read of each entry. Another camera of the entry, such as one
  that awaits an analysis transcode, no longer blocks or fails it, and an unscoped run
  leaves out an entry that lacks the camera whatever the state of its other cameras. A
  routing error of an entry of several cameras names the camera. `preprocess` and
  `extract-frames` read every camera, as before.
- Fixed: `mosaic track --set key=value` keeps the text typed for a parameter that takes
  a string and no number, so `--set camera=23739656` names the camera. Before, a number
  or `true` was read as one and refused. In `--params` JSON, quote such a value.
- Added: `camera_required`, `camera_absent` and `camera_unknown` are refusal reasons
  (`RefusalReason`), with the details `group`, `sequence`, `cameras` and `camera`.
  `camera_unknown` refuses a step that places coordinates on video when no single camera
  is known for them on an entry of several. `camera_absent` also refuses such a step
  when the media index no longer lists the camera of its coordinates.
- Added: `mosaic prerequisites` and `plan_prerequisites` read `camera`, and refuse with
  the new `RefusalCause` members `camera_required` and `camera_absent`. An unscoped plan
  leaves out the entries without the named camera.
- Added: a `camera` column in the tracks index and in every tracker run index, blank
  when the run named none and for a converted table. An op that derives a variant writes
  its source's camera. An older index is read with the column blank.
- Changed: a tracks row on an entry of several cameras has an unknown camera when
  neither its cell nor its variant's record names one, nor, for a table made from
  another, the table it was made from. `mosaic measure-tracks` does not establish its
  `media_frames`.
- A release of mosaic without the `camera` column drops the cells of that column when
  it writes the tracks index. The camera of such a row is then read from its variant's
  `params.json`, and for a table made from another from the table it was made from, so
  no run needs to be repeated.

#### Recipes over several cameras

- Added: a tracker or `infer-*` step with `camera` unset is planned once per camera,
  `<step>@<camera>`, over the entries of several cameras, and as `<step>` over the
  entries of one. The steps that read it are copied the same way, as is a feature step
  without a `tracks` reference whose entries hold one variant per camera of one
  tracking recipe. A dataset with no entry of several cameras plans as before, and the
  recipe file does not change. A step with `camera` set reads that camera only, and the
  `camera_required` message names `<step>@<camera>`. See
  [cameras in a recipe](docs/concepts/tracks.md#cameras-in-a-recipe).
- Added: `step_scopes` and `refit` take a step's id, for every copy, or
  `<step>@<camera>`. `bind` and `pins` take `<step>@<camera>`, and the bare id is
  refused. `locked_steps` lists planned ids, and a request records the entries of each
  in `Request.camera_targets`.
- On a dataset that mixes entries of one camera and of several, the plain `<step>`
  keeps the former, and no key names it alone. Applying an earlier request
  (`applies_request_id`) reuses all its fits, the plain step's included, and refuses by
  name a camera that was never fitted.
- Refused: a plan in which a step would join rows of two cameras of one entry, or one
  of two parents lacks a camera that the other has.
- Refused: a plan with per-camera steps when a raw track file that the recipe would
  convert belongs to an entry that no planned step covers. Convert it in a request of
  its own first, or give the step and its readers a step scope that leaves the entry
  out. A converted table names no camera. Where a feature step names no `tracks`
  reference, leave an entry of several cameras out of the conversion, or drop the
  conversion step. A raw file that names no sequence can hold such an entry: give the
  request a scope over the other entries, with a recipe without the conversion step.
- On a dataset that mixes entries of one camera and of several, a copy of
  `prepare-embedding-data` fails on a `train_entries` or `val_entries` entry that its
  `sleap` run lacks. Give the request a scope over entries that all have the same cameras,
  which keeps every camera (`prepare@a`, `prepare@b`). To read one camera, set `camera` in the
  `sleap` step and give the request a scope over the entries that have it.
- A cleanup and `mosaic pipeline retire` compare the runs of an entry of several cameras
  by camera. A run stays, as `wider_coverage` or `other_fit_scope`, where its
  replacement does not cover its camera, or where its camera is unknown.
- Refused: a `bind` of `<step>@<camera>` to a run whose tracks are of another camera.
- Added: a caution of a plan over the whole dataset that counts the entries with a camera
  that has no tracks and that the plan does not track.
- An earlier mosaic does not read a request file that records per-camera steps. On a
  dataset that holds one, its `mosaic pipeline status` and `mosaic pipeline list` exit 1.

#### Scopes that name a camera

- Changed: `plan_pipeline`, `submit_request` and `run_pipeline` take a
  `(group, sequence, camera)` scope from Python, and it narrows the per-camera steps to
  the named cameras. `export-store` steps receive the cameras. A camera that an entry
  does not list is a problem of the plan. Before, the scope was reduced to its entry
  and every step covered every camera. A step scope still may not name a camera. The
  command line and the MCP tools cannot name a camera in a recipe's scope, and saved
  selections name `(group, sequence)` pairs only.
- Changed: `mosaic run --kind export-store` takes a `--scope` whose entry names one or
  several of its cameras.
- Refused: a camera-addressed scope in `run_feature`, in `run_op` for every op but
  `export-store`, `extract-frames` included, and in `Dataset.convert_all_tracks`.
  Before, `run_feature` and `run_op` reduced it to its entries. The command line
  refused such a scope before, and still does, except for `export-store`.
- Changed: a refused `export-store` prints a message, and under `--json` an envelope,
  and its run-log `error_type` is `ExportRefused` or `CameraNotRecorded` where it was
  `TranscodeError`.
- Added: every op declares `scope_camera`, `"narrows"` or `"refuses"`, listed by
  `list_ops`, `describe_op` and the step catalog.

#### Entries that a request left out

- Changed: a request with `allow_partial` that left out an entry after repeated
  failures reads `partial` where it read `finished`, and `mosaic wait` then exits 1.
- Added: `entries_excluded`, `excluded_entries` and `excluded_entries_has_more` in the
  status of a step and of a run, `entries_excluded` and `excluded_entries` in the
  payload of `mosaic run --graph-request --step`, which lists them all, and in MCP
  `RunSummary.entries_excluded` and `AttemptDiagnosis.excluded_entries`. One entry is
  listed at every step computed without it: count distinct `key`s. An exclusion
  names no camera. `speed@b` can list an entry that `speed@a` left out. A cleanup
  keeps the earlier runs of a storage whose new run left an entry out.

#### Scoring a recipe over several cameras

- Added: `mosaic pipeline score` scores each camera of a recipe with per-camera steps.
  The report's `models` has one item for each name and camera, with the key `camera`,
  and no figure over cameras. Held-out entries of one camera, of a step that is planned
  per camera, get an item with `"camera": ""`. Each camera is scored against its entry's
  labels. Read the camera that the labels were made on. The report of a recipe without
  per-camera steps does not change.
- A fit that was not planned before the held-out data joined now stops a scoring, and is
  listed in `moved` with `before: null`. A camera whose evaluation does not finish, also
  when it lost one entry, gets no score. A warning names it, the others are scored, and
  the command exits 0. It fails when no evaluation finished, or when the request itself
  is refused.

#### Tracks made before a run named its camera

- Changed: `mosaic reconcile` moves a tracker or `infer-*` variant that names no camera
  to the id of a run that names the camera it read. It moves only when every entry of
  the variant has several cameras and recorded evidence confirms that all were read from
  the same one. The working root under `_tracking/`, the run rows and the feature runs
  over the variant follow. The `--json` report lists each old and new id.
- Any other such variant is reported as `identity_shift_recompute` with the reason, and
  keeps its id. The feature runs over it stay current: with this verdict, such a variant
  does not mark them for recompute. It reads `ok` once its entries of several cameras
  are tracked again. A full apply keeps the records of the camera for the variants that
  it does not move.
- Changed: a read that names no tracks variant leaves out tracks of unknown camera on an
  entry of several cameras. A read that names the variant gets them. Tracks read through
  a link are not left out. A feature that names none and loses a variant this way gets a
  new run id.
- Changed: tracks that `resample-tracks`, `assign-arenas` or `assign-identities` made
  from tracks of unknown camera have an unknown camera too, as have those whose source
  is no longer indexed and does not lead back to a conversion. A read that names no
  variant leaves them out only when the entry has no other tracks with a variant id that
  it reads. Otherwise it refuses, as with any two variants. Run the op again over tracks
  of a known camera.
- Added: `mosaic reconcile` names on standard error the tracks made from a variant that
  moves.
- Each such read says which entries it leaves out:
  - A feature run, `resample-tracks` and `assign-arenas` in a warning and their log.
    `entries_unmatched` counts these entries too, also in a run without a scope.
  - A plan in a caution, and MCP `list_sequences` in the new `tracks_note`.
  - `mosaic pipeline run`, `submit`, `score`, `verify`, `input-size` and `settle` on
    standard error.
  - `mosaic pipeline run`, `submit` and `score` with `--json`, and MCP
    `submit_pipeline`, in the new `unknown_camera`: a list of `group`, `sequence` and
    `tracks_variants` that is empty when none is left out.
  - A step that `mosaic pipeline verify` compared in its reason, which names the entries
    that it did not compare.
- `mosaic pipeline status` does not show the entries left out afterwards.
- Changed: a label conversion that places events on tracks by their times fails an entry
  whose tracks are all of unknown camera, with the reason. It does not place the labels
  at the converter's own frame rate. The other entries convert, and the run reads
  `partial`. A conversion that names the variant with `tracks_run_id` reads it.
- Added: the payload of every `mosaic run --kind` has `entries_unmatched` and
  `entries_rows_unmatched`.
- Changed: the refusal of a source whose events are all unlinked says when a linked
  variant has no tracks any more.
- Reconcile reports a feature run on every pass, until you remove it, when the run
  cannot follow a move: it read both tracks of the dataset and linked ones, it names
  another camera, none of its tracks has a row any more, or other tracks have the old id
  now and nothing tells which it read. In the last case, deleting the move record that
  the report names also ends it, and gives up relocating the other runs that wait for
  that move.
- While a linked dataset cannot be read, the runs that may have read it wait, and
  standard error names them.
- Changed: a feature run that `mosaic reconcile --apply` cannot write is listed as an
  error, and the pass goes on and exits 0, as for a tracks variant. Before, the command
  failed with exit code 1 and no report.
- Fixed: `mosaic reconcile --apply` leaves one index row per entry when a variant or run
  moves to the id of a run whose folder was deleted by hand. The rows of the deleted run
  stayed beside the moved ones.
- Changed: a tracks or label variant does not move to an id whose index rows name files
  that exist. It is listed as an error that names one of the files.
- Fixed: `mosaic reconcile` reports a run of several inputs from before summary keys
  were joined for a recompute while the inputs of one of its entries cannot be read.
  Before, it marked the run as current with that entry unchecked. It checks the entries
  of such a run over two or more tracks variants in the variants that the run records.
  Before, it blocked the run when any entry of the dataset had tracks of two variants.
- Added: the artifact kind `tracking` of `mosaic reconcile`, the working roots of
  tracking runs. `--only tracks` brings it.
- Changed: `mosaic reindex` leaves an index alone while a reconcile move over it is
  unfinished, and says so on standard error.

#### `preprocess` writes every camera

- Changed: a `preprocess` run writes a file for each camera of each entry, where it
  wrote the first camera's. Its counts are of cameras, kept files included, and a failed
  camera is named `<entry key>/<camera>`. A recipe is refused for the whole run when it
  fits no camera of an entry, and a camera that it does not fit beside one that it fits
  fails alone.
- Existing variants keep their ids. One that lacks a camera of an entry it covers reads
  `partial` until its recipe runs again, directly or in a pipeline. A camera that the
  recipe can never fit keeps the step `partial`, and `--allow-partial` lets the steps
  after it run on what was written.
- Fixed: the commit of a batched run that writes a row per camera (`predict-frames`,
  and now `preprocess`) judges each camera of an entry that an attempt marked written
  under the entry's own name. Before, it judged the entry as a whole, so a replaced
  output of one camera could go unreported.

#### Media scale, crops and overlays

- Changed: `scale-to-cm` and `hidra` with their scale unset read the scale of the camera
  that the tracks were made from, also through another feature's output, where they
  read the first camera's. Where the tracks name no one camera, every camera of the
  entry must record one scale. An existing run over such tracks, on an entry whose
  cameras record different scales, reads `complete-but-drifted`, and a rerun refuses the
  entry. A camera that the tracks name and that the media index no longer lists is
  refused.
- Fixed: `egocentric-crop` and `interaction-crop-pipeline` run on an entry of several
  cameras, on the video of the camera of their tracks. They failed on every such entry.
- Changed: `overlay` and `play_video` draw on the camera of the tracks, and `camera` is
  no longer required. A `camera` that differs from the tracks', and results that come
  from another camera's tracks, are refused. `play_video` with a supplied overlay over
  two camera variants takes `tracks_run_id`.
- Changed: the crops, `overlay` and `play_video` refuse an entry of several cameras
  whose tracks record no camera, as tables tracked before this change do, also with
  `camera` given.

#### Pose datasets from tracks

- Fixed: `tracks_to_yolo_pose` labels the frames of a video from the tracks of that
  video. It paired them by file name alone, and could label the frames of one camera or
  one recording with the coordinates of another. It reads the rows of the video's own
  entry, which the frames index records. Without such rows it looks to the rows of the
  video's own group, else to all that the name selects, and reads them only when they
  are of one entry. A row of another entry is read only when no other entry records a
  video of that name, and that entry records no video at all, as an imported sequence,
  or `video_stem_to_sequence` names it with another sequence name than the video's own.
  A video's cameras are those of the dataset that holds its frames, the row's those of
  the dataset that holds the row, and the recordings those of these two datasets and of
  the frames being converted. On an entry of several cameras the row must be of the
  video's camera, except that a row of another entry without a camera serves the one
  video that reads it, where one camera of its entry records its name. A video without a
  frames index row is read as of the one entry that records its name. A video without
  such a row is left out and reported on standard error, and the call raises when it
  pairs no video.
- Fixed: a video whose frames manifest records no `video_path` is left out and reported.
  The call stopped with a `KeyError`.
- Fixed: two videos of one file name, or whose names start with the same 30 characters,
  no longer write into one folder, where the frames and labels of one replaced those of
  the other. Their folder and file names add the camera or a number.
- Fixed: a call removes the `_per_video` directory of an earlier call in its output
  directory, whose images it could pair with new labels.
- Convert again the output of an earlier release made from a dataset where an entry has
  several cameras, or where two videos share a file name or their first 30 characters.

#### FERAL over sequence videos

- Fixed: `feral` over an input other than a crop runs on an entry of several cameras,
  on the video of the camera of its tracks, in training and in applying. It failed on
  every such entry. As the crops and `overlay` do, it refuses inputs that come from
  several cameras, or whose camera is unknown on such an entry. No run id moves.

#### Inventory

- Added: `DatasetInventory.untracked_cameras` and `cameras_unknown`, and the same fields
  of `InventoryWire` (`CameraEntryWire`, `CamerasUnknownWire`): the cameras of
  multi-camera entries that no tracker or `infer-*` row names, and the entries with such
  rows of unknown camera. `ArtifactRecord.camera` and `ArtifactWire.camera` name the
  camera of a tracks variant or tracker run. `mosaic inventory` prints a note for each
  list, and `--json` holds both whole.
- Added: `mosaic describe --json` and MCP `describe_dataset` have `cameras_unknown` too,
  and the text form prints a note on standard error.
- An entry of `cameras_unknown` is `resolved` once every camera of it has tracks of the
  same op, at the same or a later version, with every setting that the old tracks record
  equal, apart from the `source_tracks_run_id` of tracks made from others. A setting
  that only the later version records does not count, except `media`. An earlier version
  never counts. A default `infer-pose` 0.5 run resolves 0.4 at the same image size. A
  default `infer-points` 0.5 run does not, since `dor` changed from 0.3 to unset: add
  `"dor": 0.3` to its `--params`.
- Changed: MCP `get_inventory` returns `InventoryPage`, which adds
  `untracked_cameras_total` and `cameras_unknown_total` to `InventoryWire`. A listing
  names 20 entries of each list, and a call with `ref` names none.
- Fixed: a groups or sequences selector of `get_inventory` also covers the multi-camera
  entries that have no tracks table, so a media variant that lacks a camera of one reads
  `partial` under it.

#### Entries that share an entry key

- Changed: of two indexed entries with one entry key, such as `(a, b__c)` and
  `(a__b, c)`, the one that sorts first by group and sequence is read, whichever was
  indexed earlier, by trackers, `infer-*`, `preprocess`, `extract-frames` and the
  prerequisites plan. The other fails, also in a run scoped to it alone. The error says
  to rename it.

#### Breaking changes to recipes

- Refused: a recipe step id that holds `@`, on every dataset. Rename the step and every
  reference to it, which keeps its runs cached. An open request with such an id ends
  `failed` with `recipe_invalid`, and `applies_request_id` cannot name a finished
  request whose fit, or a step that the fit reads, has one.

#### Breaking changes to the Python API

- Changed: `register_op` refuses an op class without `scope_camera`. A plugin's op
  declares it, and `check_scope_takes` takes `scope_camera`.
- Deprecated: `camera_grain_refusal` has no caller in mosaic and is removed in the next
  release. Use `camera_scope_refusal`.
- Removed: `mosaic.core.pipeline.consumed_camera`, with `one_camera_per_entry`,
  `consumed_cameras`, `first_cameras` and `ConsumedMedia`. `resolve_entry_media` and
  `ResolvedEntryMedia` moved to `mosaic.core.pipeline.entry_cameras`, which also has
  `camera_read`, `cameras_read`, `CamerasRead`, `route_cameras_read`, `CamerasRouted`,
  `NamesCamera`, `unlisted_entry_error`, `CameraRequired`, `CameraAbsent` and
  `CameraUnknown`.
- Added: `Dataset.media_scope`, which returns a `MediaScope` of unrouted `ScopeCamera`
  values that are routed one at a time.
- Changed: `build_work_items` takes a `MediaScope` and no `unrouted` argument, and
  `unrouted_failures` takes a `CamerasRouted`, where it took the dataset and a mapping
  of errors.
- Changed: `BackfillReads.camera(entry, camera)` (`core.pipeline.tracks_axis`) replaces
  `BackfillReads.scope(entry)`. It returns the one camera to read, routed, or its
  `CameraRequired` or `CameraAbsent`, or `None` when its media does not resolve, where
  `scope` returned every camera.
- Added: `TracksCameras` (`core.pipeline.tracks_index`), whose `of(row)` returns the
  camera of a tracks row, or `""` when it is unknown. Read a row's camera through it and
  not from the `camera` cell, which an older release can have dropped.
- Removed: the `RefusalCause` member `multi_camera_variant`.
- Changed: `write_tracks_row`, `TracksRowDraft` (which `write_tracks_rows` takes),
  `publish_tracks_table` and the tracker bridges (`bridge_npz_to_tracks`,
  `bridge_analysis_h5_to_tracks`, `bridge_csv_to_tracks`,
  `bridge_predictions_to_tracks`) require `camera`.
- Changed: `preprocess_entry_failures` keys each failure by
  `((group, sequence), camera)`, where it keyed by `(group, sequence)`. The camera is
  `""` for an entry whose media does not resolve or whose entry key another entry owns.
- Changed: `cell_entry` and `held_rows` (`core.pipeline.row_families`) require the row
  family.
- Changed: `EgocentricCrop.fit` names its parameter `inputs`, where it named it
  `X_iter`.
- Added optional parameters: `shared` of `Dataset.resolve_media_scope`, `camera`,
  `scoped` and `shared` of `build_work_items`, `camera` and `scoped` of
  `resolve_work_items`, `follow` of `upstream_runs` and `camera` of
  `infer_variant_payload`. `UnresolvedEntry.error` can also be a `CameraRequired`,
  `CameraAbsent` or `FileNotFoundError`, and `MANIFEST_PLACEHOLDER`
  (`core.pipeline.run_commands`) is public.
- Changed: `entry_media_scales` and `entry_media_scale_cells` take a mapping of each
  entry to the camera to read, or `None` for every camera. `entry_cm_per_pixel` and
  `FeatureBuild` require `tracks_cameras`.
- Changed: a caller of `Dataset.reconcile` calls `mosaic.tracking.register_ops()` first.
  Without it, each tracks variant of unknown camera on an entry of several is listed as
  an error and none moves.
- Changed: `ReconcileKey` has the member `"tracking"`, and
  `mosaic.tracking.reconcile_runs.TrackingReconciler` reconciles it.
- Moved: `mosaic.tracking.common.release` to `mosaic.core.release`.
- Added: `unpinned_candidates`, `unpinned_read` and `UnknownCameraWarning`, the category
  of the warning about entries left out (`core.pipeline.tracks_index`). Code that calls
  `select_variant_rows` or `variant_candidate_rows` without a run id passes its rows
  through one of them first.
- Added: `camera_readdress`, `CameraReaddress`, `RecoveredCamera`, `CameraRoute` and
  `tracks_terms` (`core.pipeline.reconcile_cameras`), `indexed_cameras` and
  `multi_camera_entries` (`core.pipeline.entry_cameras`), and `reads_media`
  (`core.pipeline.tracking_roots`).
- Added optional parameters: `cells` of `IndexCSV.remap_run_id`, which sets named cells
  of the rows in the same write, `keep_runs` of `prune_missing` and `message` of
  `entries_unmatched`.
- Added: a feature may implement `set_tracks_cameras` (`SetsTracksCameras`) to receive
  the camera of the tracks behind each entry, and `set_mixed_cameras` with it
  (`ReadsEntryVideo`) when it places coordinates on video.

### Parameter and feature texts say what the code does

No run id, recipe hash, entry name, index column or golden line moves. No behavior
changes.

- Changed: the summary, output list and `step_size` description of `speed-angvel` say
  that `angvel` and `angvel_step` need an `ANGLE` column in the input. `derive-columns`
  can write one. `heading` says that `speed-angvel` cannot read its output.
- Changed: the descriptions of `pair-facing` `angle_thresh_deg`, `roi-occupancy`
  `center_distance`, `ffgroups` `min_event_duration`, `trajectory-smooth`
  `speed_threshold` and `heading` `method` state what each value acts on.
- Changed: a catalog search finds `roi-occupancy` by "distance to wall" and
  "thigmotaxis", and `collective-motion-metrics` by "group area", "convex hull" and
  "alpha shape".

### An arhmm fit refuses constant input, and a weekly check of external tool releases

No run id, recipe hash, entry name, index column or golden line moves, and `arhmm`
keeps its version. No environment lock changes.

- Refused: an `arhmm` fit whose input columns are all nearly constant, meaning a
  standard deviation of at most 0.001 of the column's root mean square. Such a fit
  finishes today, with states that describe rounding noise and can differ between
  machines. Running it again, or refitting it in `pipeline verify`, now fails.
- Added: an `arhmm` fit warns, naming the columns, when only some are nearly constant.
- Unchanged: a stored `arhmm` run stays as it is and is still reused, and applying a
  stored model is not checked.
- Documented: on a Mac, the warning that `AVFFrameReceiver` is implemented twice is
  expected in the Ultralytics and POLO environments and needs no repair. Each holds two
  ffmpeg builds on purpose, and a test keeps every external environment's lock from
  adding another wheel known to load ffmpeg.
- Added: a weekly `releases.yml` workflow lists the version mosaic has of each external
  tool beside its newest release, runs mosaic's tests against the newest Ultralytics,
  POLO, FERAL and lightning-action, and reports the detection defaults that the newest
  Ultralytics changed. It upgrades nothing. `src/mosaic/tracking/external/README.md`
  gives the checklist for upgrading a lock.

### A feature definition records the text of a field it restates

No run id, recipe hash, entry name, index column or golden line moves.

- Fixed: a feature definition that restates a field of a toolkit `Params` or config
  model without a `Declared`, such as `front_idx: int = 3` over `heading`'s params,
  records the inherited description, unit and descriptive name, which its sidecar,
  `describe_step_types` and `mosaic features describe` lacked. A definition already
  stored loads as before and keeps its sidecar, without that text.

### Reworded toolkit text no longer refuses a stored feature definition

No run id, recipe hash, entry name, index column or golden line moves.

- Fixed: the loader leaves the class summary, and the description and the unit of a
  params field at any depth, out when it compares a loaded feature definition with its
  stored sidecar. A definition that inherits a toolkit `Params` or config model, or
  takes its docstring from a toolkit feature class, failed with `definition_mismatch`
  once the toolkit reworded or dropped one of these texts, and defining its source again
  reused the stored version. Type, default, constraints and the other recorded facts are
  compared as before, and stored sidecars are not rewritten.

### Descriptive names and focus lists for parameters

No run id, recipe hash, entry name, index column or golden line moves.

- Added: `Declared(..., descriptive_name=...)` gives a parameter a label for a client
  that draws a form, published in the params schema as `x-mosaic-descriptive-name`. A
  client without support for it shows the field's name.
- Added: a label on every parameter of the features, label and track converters, media
  steps and operations, and on the fields of the models that a parameter holds. Most
  fields inside the plan that `retire-recipes` takes in `retirement` have none.
- Added: `Params.focus_parameters` lists the fields that a person sets first, published
  as `x-mosaic-focus-parameters`.
- Added: 24 features set a focus list: `arhmm`, `body-length`,
  `collective-motion-metrics`, `evaluate-labels`, `extract-labeled-templates`,
  `extract-templates`, `frame-aggregate`, `global-kmeans`, `global-tsne`, `heading`,
  `individual-aggregate`, `individual-wavelet`, `keypoint-kinematics`,
  `label-statistics`, `pair-egocentric`, `pair-posedistance-pca`, `pose-egocentric`,
  `roi-occupancy`, `scale-to-cm`, `sequence-aggregate`, `speed-angvel`,
  `temporal-stack`, `trajectory-smooth` and `xgboost`. No other built-in step or
  converter sets one.
- Fixed: the description of `win_sec` of `temporal-stack` says when it has an effect.
  With a positive `sigma_pool` the window reaches at least one `sigma_pool` to each
  side.
- Fixed: the description of `strategy` of `extract-templates` says that
  `farthest_first` selects only from a pool of more than `n_templates` rows, and that
  with `pool.size` unset the result equals `random`.
- Changed: a feature definition that records a label is written at sidecar format
  version 4, which an older toolkit refuses to read. A definition without one is written
  as before. The loader leaves the label out when it compares a loaded class with its
  stored sidecar, and a toolkit that adds or rewords a label does not make a stored
  definition fail with `definition_mismatch`.
- Changed: a new definition also records the labels of the toolkit fields that its
  params, or a model of its own, inherit, such as from a subclass of
  `SamplingConfig`, and is then written at format version 4. A toolkit model used as
  it is, such as `PoseConfig`, records none. mosaic 0.22.0 through 0.32.0, the
  releases that read definitions, refuse format version 4. Definitions stored before
  keep their sidecars.
- Refused: a feature definition that sets `focus_parameters` in its file, with or
  without `ClassVar`, with a `params_metadata` finding.
- Changed: a parameter table of the reference pages has a "Name" column where one of its
  fields has a label, and a model's focus list is named above its table.
- Added: a param row of `describe_step_types` and of `mosaic features describe --json`
  has a `descriptive_name` where its field has a label. The table of
  `mosaic features describe` and `mosaic pipeline catalog <name>` adds a `name` column
  when a row has one.
- Changed: `MAX_STEP_TYPE_DETAIL_CHARS`, the most characters of one step type's detail,
  is 17,000 instead of 16,000.

### Media index scopes that list files, and a reorder that touches only a sequence's own files

No run id, recipe hash, entry name, index column or golden line moves.

- Added: `MediaIndexScope.files` lists media files, an imgstore by its directory, in
  place of `directory`. `write_media_index` replaces the rows of the listed files alone,
  whatever their extension, so the files of one folder can go to several sequences or
  cameras where they are. A listed file that does not decode is skipped with a warning.
- Refused: a scope that sets both or neither of `directory` and `files`, and `files`
  with a `division`. `write_media_index` refuses a listed file that does not exist, one
  that two scopes take, two files of one list with the same basename, and a `directory`
  that is a file, before anything is probed or written.
- Changed: `MediaIndexScope` takes keyword arguments only. A call that passes
  `directory`, `group` or `sequence` by position fails.
- Fixed: `rearrange_media` rewrites only the rows of the sequence's own files. It
  reorders a sequence that shares a folder with another or spans several folders, keeps
  each file's camera, no longer drops `.mov`, `.mkv` or `.h264` clips, and no longer
  takes in other files below the folder. It refuses a file that another sequence's rows
  name too, and an arranged name that several files of one camera share.
- Fixed: `video_order` positions are looked up by a file's path instead of its basename,
  so same-named files in different folders of one sequence keep their own positions
  through a scan, an append or a reorder. A file that moved between two scans no longer
  carries its position over. An arranged name that no file of its scope has applies to
  the one kept file of the sequence with that name, and to none when several have it.
  `build_prior_order` and `densify_video_order` take a `resolve` argument for a stored
  `abs_path`.

### A verb that deletes the current store exports, and listed frames checked against each camera's length

No run id, recipe hash, entry name, index column or golden line moves.

#### `mosaic prune-exports`

- Added: `mosaic prune-exports` and `Dataset.prune_exports` delete the store exports
  under the current export recipe, which `prune-media` keeps. Each deletion empties the
  store row's `analysis_derivative_path` in `media_raw/index.csv`, drops the export's
  row of `media/index.csv` and removes the file under `media/transcode/`. A dry run
  unless `--apply`, with `--min-age-hours` (default 24) and `--json`. Kept and listed:
  an export that also holds a `playback_derivative_path` link, one whose store is not
  indexed or not on disk, a linked one with no row, and one linked under another export
  recipe. Joined exports are not covered.

#### Listed and excluded frames checked against each camera's length

- Refused: `extract-frames` with `frames` or `exclude` indices on a camera with a clip
  whose frames were never counted. The refusal names the camera and
  `mosaic reprobe-media --apply`, and comes before anything is written. Before, a
  partial sum stood in for the length, and valid last frames were refused as past the
  end. A `uniform` or `kmeans` run that excludes nothing from such a camera reads it as
  before.
- Added: `ListedFramesRefused` is exported from `mosaic.tracking.frame_extraction`.
  `ResolvedMedia.frame_count` is documented as the per-camera bound a caller may check a
  frame index against, with `None` meaning unmeasured.
- Docs: the media guide and the agent guide say that `export-joined` labels a join at
  its first clip's frame rate, and that a step-less `h264` media variant with `fps`,
  named in a tracker's `media`, gives another label.

## 0.32.0: scanned entries in tags and selections, media sources of links, reused tracker tables published with their row, the two group_from values, converters that declare keypoints, and TRex exports with no frame rate

### Scanned entries in tags and selections, and media sources of links

No run id, entry name or index column moves. Every golden line is unchanged.

#### Scanned entries in tags and selections

- Changed: tags and saved selections now accept scanned entries before their tracks are
  converted. `mosaic tags import`, every `--tag` scope, `mosaic selection save` (also
  with `--group` and `--tag`) and the MCP `save_selection` all read one set of entries:
  the tracks index, the media index, and the raw tracks rows that name a sequence. A
  media-only entry can now be saved in a selection.
- Refused: a scanned file that names no sequence (one file holding several sequences)
  gives no entry until it is converted, and a refusal names the file.

#### Media sources of links

- Fixed: `mosaic sources remove --drop-rows` now drops the rows of a media directory
  source made of links to files outside the dataset, and the count of rows left without
  a source includes them. A rescan of a media source now drops the row of a linked file
  that the probe rejects.
- Added: `mosaic scan --kind KIND --prune-unsourced` now empties a kind's index once no
  source of that kind is left, and `--json` reports the count under `pruned_rows`. A scan
  of every kind still leaves such a kind alone. The row of a link deleted before its
  source was removed is kept by `sources remove`, and this command drops it.

### A tracker rerun reuses a published table only when its row exists

No run id, entry name or converter version moves. Every golden line is unchanged.

- Fixed: a tracker rerun (`ultralytics`, `trex`, `sleap`, `litpose`) that found an
  entry's published table without a row in the variant's tracks index reused the table
  and never wrote the row. A run killed after it published
  `tracks/<variant>/<entry>.parquet` and before its commit recorded the row left that
  state, and the rerun reported `finished` with the entry in the written count while
  the table on disk had no row in `tracks/index.csv`. The rerun now publishes such a
  table again from the tool output, which writes the row. A table with a row is reused
  as before.
- Renamed: `EntryJob.recorded_first_frame` is `EntryJob.recorded_row`, a `RecordedRow`
  or `None` for an entry without a row, and the four `bridge_*` functions and
  `reusable_tracks_table` take `recorded_row` in its place.
  `recorded_first_frames` is `recorded_rows`, which reads only the dataset's own
  tracks index.

### The two group_from values and track converters that declare keypoints

#### The two group_from values

No run id, entry name or converter version moves. Every golden line is unchanged:
`group_from` enters no run id.

- Removed: the `group_from` value `"both"` of track and label conversion
  (`mosaic convert-tracks --group-from`, `Dataset.convert_all_tracks`,
  `convert_one_track`, the `convert-tracks` op and every label converter's `group_from`
  param). It filed entries exactly as `"filename"` does, and it is now refused. The fix
  is `"filename"`, which gives the same output and run id.
- Refused: any value other than exactly `infile` or `filename`, including another case
  such as `Filename`, which used to fall back silently to a default. Unset (`None`) still
  means `filename`.
- Refused: a saved recipe or request whose `convert-tracks` step names `"both"` is
  refused when it is checked: a resumed request fails with `recipe_invalid`, and
  `pipeline score` refuses it. A `convert-labels` step whose params name it is refused
  when it runs.

#### Track converters that declare keypoints

No run id or converter version moves. Every golden line is unchanged.

- Added: a track converter can declare `writes_keypoints`, a class attribute outside the
  variant's identity. The SLEAP (analysis HDF5 and `.slp`), DeepLabCut, CalMS21, NWB
  pose, s-DANNCE, Live Mouse Tracker and zebrafish 3-D workflow converters declare it.
- Changed: recipe validation now guarantees the `pose` column families, and the columns
  the converter's declared schema requires (such as `Z`), to a feature whose `tracks`
  names the `convert-tracks` step, directly or through `resample-tracks`,
  `assign-arenas` or `assign-identities` by their `source_tracks_run_id`. The "may be
  missing from its merged input" caution is gone on those steps. A feature with no such
  reference keeps it.
- Added: the converter conformance check reports a converter that declares keypoints
  whose sample table has no keypoint family.

### TRex exports with no frame rate, 3-D tracks in meters, and three counter columns kept out of fitted payloads

#### TRex exports with no frame rate

No converter changes version and no run id moves. Every golden line is unchanged.

- Refused: `trex_npz`, `trex_npz_scaled` and `trex_npz_cm` now refuse a TRex `.npz` that
  has no `time` array and records no positive, finite `frame_rate`, with
  `FrameRateUnknownError` naming the file. Earlier releases timed such a file at one frame
  per second, which divided every speed by the real frame rate. Re-export it from its
  `.results` with a current TRex, or add a `frame_rate` array. The TRex tracker, which
  knows the media's measured rate, still times such a file. A wrong one-frame-per-second
  table already on disk keeps its run id until it is re-exported and converted again.
- Docs: 3-D (`mosaic_world_v1`) tracks stay in meters. The tracks concept page and the
  users' agent guide now say that a centimeter or millimeter source is scaled to meters on
  import, that converting values back can change their last bit, and that bin edges should
  be converted to meters instead.

#### Three counter columns kept out of fitted payloads

Eleven features change version, so their run ids move. In the run-id goldens only those
features' lines move, by their version segment.

- Changed: `label_id` (`approach-avoidance`), `chunk_id` (`ffgroups-metrics`) and
  `interaction_id` (`pair-interaction-filter`, `interaction-crop-pipeline`, `feral`) are
  now bookkeeping columns (`BOOKKEEPING_COLS`), so no template, scaler, wavelet, stack or
  classifier fits them as measurements by default, and a `columns` list that names one of
  them is refused. `global-scaler` now keeps the three columns unscaled.
- Version bumps: `extract-templates` 0.5, `extract-labeled-templates` 0.9, `arhmm` 0.5,
  `temporal-stack` 0.7, `xgboost` 0.6, `lightning-action` 0.8, `individual-wavelet` 0.3,
  `pair-wavelet` 0.4, `sequence-classifier` 0.3, `multi-head-classifier` 0.2 and
  `global-scaler` 0.5.
- One-time recompute: each of those features' runs moves to a new run id and recomputes
  once, and so do the features downstream of them (a `global-tsne` over the templates
  through its hashed parent).
- Changed: the declared provides of `global-scaler`, `global-kmeans`, `global-ward`,
  `global-tsne`, `scale-to-cm` and `scale-to-bl`, which mosaic-api serves in its catalog,
  now list the three columns as kept columns.
- Added: a conformance test fails when a registered feature declares a column ending in
  `_id` that is neither an identity column (`META_COLS`) nor a bookkeeping column.
  `def:` definitions are outside it.

## 0.31.0: expected entries, claim liveness, verified reads and the output fence, working defaults up to tracking, a prediction's image size, the media scale and table digests, and worker counts within a CPU quota

### Expected entries, claim liveness, verified reads and the output fence

No run id moves and no golden line changes. No feature or op changes `version`.
`output_digest` enters no run id, and `MOSAIC_LIVENESS_INTERVAL_SECONDS` enters
no payload function, `Params` field or `ParallelSettings`.
`runlog.TERMINAL_STATUSES` is unchanged. Attempt mode stays experimental.
Several surfaces of released 0.29.0 and 0.30.0 change, and they are collected
as one breaking release at the end of this entry.

#### Expected entries and what a commit reports

Attempt mode no longer loses entries without saying so. The 0.29.0 lines that
name a killed or cancelled attempt's unreached entries and a skipped held entry
as unreported, that say a `parents_dropped` event leaves a run's outcome
unchanged, and that say `RunLogSnapshot` folds none of them, no longer hold.

- Added: the record of a batch's expected entries,
  `.mosaic/rows/<batch>/expected-entries.json`, written once and never
  rewritten (`write_expected_entries`, `read_expected_entries` and
  `ExpectedEntriesDiffer` in `mosaic.core.pipeline.expected_entries`).
  `mosaic runs expect -m DATASET --batch B --entries FILE` writes it before the
  first job of a bare Slurm array or a manual batch, from lines of
  `[TASK<TAB>]GROUP:SEQUENCE[/CAMERA]`. A job that is alone in its batch, and a
  queue that splits a step, write it themselves.
- Added: refusals, exit 65: `expected_entries_missing` (a commit of an array,
  of several attempts or of a batch named other than its one attempt, with no
  record) and `expected_entries_differ` (`mosaic runs expect` found a record of
  other entries).
- Changed: a commit judges each expected entry in every index the batch writes,
  and drops every entry that has no committed row, no recorded failure
  (`entry_error`) and no `no_row`. The `rowed` mark no longer decides loss.
  Each dropped entry carries a `reason`: `not_reached`, `interrupted`, `held`,
  `row_lost`, `ended_without_row`, `collision`, `output_replaced`, and, in a
  following job, `unaccounted`. The commit's terminal event gains `expected`,
  and `entry_end` gains `no_row` and `held_by`. The `run_id` event gains
  `rows_in`, the `index` and `run_id` pairs the attempt owes rows in, each with
  the `generation` its host listed. A commit reads `partial` when it drops an
  entry.
- Changed: a commit placed after its attempts ended waits from the writer's
  last durable line, not from its own first sight of the log. A `rows` line is
  written with `fsync`, and `alive` and `rows` lines name their process.
- Changed: a following job checks each parent's commit against the batch's
  record before it plans, and an entry-scoped graph step refuses the shortfall
  with `CoverageShortfall` unless it allows partial input. A plain `mosaic run`
  after `--after-batch` reads `"status": "partial"` and lists `parents_dropped`
  in its `--json` payload, and `RunLogSnapshot` counts the entries a
  `parents_dropped` event lists in `entries_failed`.
  `runlog.read_parents_dropped` reads them.
- Changed: every producer states the entries it owes
  (`JobContext.expect_entries`, `declare_rows_in`), cameras included, and a
  batch of several camera-keyed rows is judged camera by camera. A linked entry
  and an entry with no input record `no_row`.
- Added: a failed entry of `mosaic convert-tracks --json` gains `source`, the raw
  file that failed, when the failure is of one (`ConversionFailure.source`).
  `key` is the raw file's path for a failure that reached no entry.
- Changed: a job outside attempt mode that skips an entry because a live job
  holds it records a failed entry of type `EntryHeld` that names the holder, so
  it reads `partial`, and a job whose every entry was held reads `partial` and
  not `AllEntriesFailed`. A rerun serves the entry from the holder's row.
- Documented: an `sbatch` script ends with `exec mosaic run ...` and a run is
  stopped with `scancel --signal=TERM --batch JOBID`, so mosaic receives the
  signal and the run-log ends `cancelled`. A plain `scancel` signals the shell
  and mosaic never sees it.

#### Claims follow one liveness rule

- Changed: the claim on an entry, a run root, an export, a driver lease, a
  generation's writer and a commit is judged by one rule
  (`process_liveness.inflight_state`). A holder on this host and boot is dead
  when its pid is gone, a holder on another host is dead after ten liveness
  intervals without a run-log line, and a holder whose run-log is closed holds
  nothing. A dead same-host holder is taken over at once, where its claim read
  live for 30 minutes. A commit's claim is named by its run-log's execution id
  and judged by process.
- Added: `MOSAIC_LIVENESS_INTERVAL_SECONDS` sets the interval a job declares on
  its `started` event, 60 seconds by default. A site where a log append shows
  late on another host raises it. Readers use the interval the job recorded.
- Added: a takeover creates a token,
  `.mosaic-inflight.taken-<execution id>.<process>`, in the claimed directory
  first, which only one taker can create. A taker killed between the token and
  the claim leaves a claim that later takers read as held. A tracker entry and
  the TRex slot are reclaimed by `mosaic sweep-tracking --apply`, and a run
  root or a commit's claim by `mosaic release --execution-id ID` on the dead
  holder's host. A claim of a process that wrote no run-log reads live while
  its pid runs, and `mosaic release --force` frees it.
- Added: a holder whose claim was taken stops before it publishes, and a retry
  of an entry waits for a holder of its own batch before it skips it as
  `held_by`.
- Added: `boot_id` and `pid_ns` in claim markers and `pid_ns` in driver leases,
  so two containers that share a host name and a boot are told apart. A claim
  file that cannot be read, after a few tries, reads held, and
  `mosaic release --force` removes it.
- Changed: `mosaic release --execution-id ID` also frees the id's process claim
  and the export claims it holds, and refuses a claim of another host, and one
  of another container or of a running process unless `--force` says otherwise.

#### Verified reads

- Changed: every read of an index that decides goes through one verified view
  per process, so no read is older than the generation the process verified.
  Such a read waits up to the visibility limit for a file to show a generation
  record that matches it, then refuses with `IndexGenerationStale`,
  `parent_uncommitted` or, in a sizing verb, `index_unverified`. The reads of a
  run's `params.json` and of the sidecars a record names go through it as well,
  `read_run_params` included. A verb that only shows the dataset (`inventory`,
  `describe`, `summarize`, `sequences`, `models`, `preview`, the listings and
  the MCP server's reads) reads the file at once inside `display_reads()`.
- Added: `mosaic runs commit --repair INDEX` publishes the latest generation of
  an index that holds an older one again. It waits up to the visibility limit
  from its own first look at the file, replays the latest record if the file is
  unchanged and the record's writer is no longer live, and exits 1 while that
  writer is live. A following job and a sizing verb refuse a regressed index
  with the state `regressed`, naming it.
- Added: the sizing verbs `mosaic pipeline input-size` and `settle` take
  `--deadline`, `--unverified-since`, `--unverified-digest` and `--boot-id`. A
  read that still waits at the deadline exits 75 with status
  `not_yet_verified`, and one that passed the limit exits 65 with
  `index_unverified`.
- Changed: deciding readers take a root's compositions from the root's verified
  index, not from `sequences.csv`. A `run_id` that takes a composition in its
  scope term moves only where the file was stale, absent with digests present,
  or overridden by an adoption. An adopted sequence's composition is the one
  its copied rows compose.
- Changed: a pool of worker processes reads the generation its parent verified.
  In process mode the parent writes private copies of the frames under
  `$TMPDIR/mosaic-view-*` and removes them when the pool ends, and a later pool
  removes those a killed process left.

#### The output fence

- Added: each row of an index with an output records `output_digest`, the
  digest of the file's bytes, or of a directory's listing (each file's relative
  path and size). A row from before this release records none and is read
  unchecked. A cache hit keeps the digest it recorded.
  `file_digest.output_digest` and `output_digest_or_blank` compute it, and
  `write_parquet_digested`, `atomic_write_digested` and `atomic_savez_digested`
  write a file and return it.
- Added: a commit fences an entry when two writers of its output can exist (a
  takeover token of the batch in its claim directory, two attempts that
  recorded it, an attempt that ended it while another batch's row accounts for
  it, or another batch's row that arrived after the attempt read the index). It
  holds the entry's rows back, reads the output once, and applies the row whose
  digest the output matches. An output that matches none drops the entry
  `output_replaced`. A fenced entry holds the end of the commit for up to twice
  the visibility limit. The terminal event lists them as `fenced`. A row family
  with an output declares `dedup_keys`, and `register_row_family` takes
  `output_column` and `claim_directory`.
- Added: a following job reads each entry its parents' commits fenced before it
  plans, and refuses an output that differs from its row as a failed input,
  `output_replaced`. An index that no registered family matches is named on
  standard error, and `mosaic run` and `mosaic pipeline settle` register the
  tracking row families before they wait.
- Residual: a rename that is not yet visible at the check or comes after it,
  and every reader that does not check, are not caught.

#### One breaking release

- Breaking: a shared-mode index on a network mount (`nfs`, `nfs4`, `gpfs`,
  `cifs`, `smb3`, `smbfs`, `lustre`, or any type that is not a local disk) is
  tracked at its first write, with a generation record 0. An earlier release
  that writes such an index afterwards writes past the record, and every writer
  of this release then stops, and every verified reader waits the visibility
  limit and refuses `IndexGenerationStale`, until
  `mosaic runs commit -m dataset.yaml --accept-current INDEX`. A mount that
  refuses hard links falls back to an untracked write with a `UserWarning`,
  once for each dataset in a process.
- Breaking: index files gain the column `output_digest`. A release that
  predates it can drop the column when it writes the index, and a row without
  it reads unchecked.
- Breaking: claim markers gain `boot_id` and `pid_ns`. A reader that ignores
  unknown fields is unaffected.
- Breaking: `mosaic run` refuses a second process of a live `--execution-id`
  with `execution_running` after the liveness window, and writes nothing to the
  run-log.
- Breaking: a job outside attempt mode that skipped a held entry read
  `finished` and now reads `partial`.
- Unsupported: mixed toolkit versions on one dataset on a network mount,
  mosaic-api and the gate host included.
- Required: mosaic-queue 0.8.0 is the release that writes the record of
  expected entries and raises its floor to this toolkit. An older mosaic-queue
  gives up its commits on `expected_entries_missing`, and the compute images
  carry both. The gate host needs write access to `.mosaic/rows/` of each
  dataset it gates.
- Unchanged: nothing migrates. A batch committed before this release keeps its
  run-log, and a following job skips the check for a parent whose commit
  records no `expected`.

### Working defaults up to tracking

No op changes `version`. A changed default or a new field reaches the run id through its
own value, and no field that a request already stated changes what it means, so every run
on disk keeps its id and keeps naming what it computed. A request that omits a changed
field names a new run, and for an op whose old value a request can state, stating it names
the old run again. A `train-sleap` pose head cannot: its old value was unset, and the
profile settings fill unless `sleap_overrides` names their paths, so an existing
pose-head `train-sleap` run is requested again only by a request whose overrides name
every setting that would fill. The golden lines that moved are the ones listed below
and nothing else.

- Changed: `extract-frames` samples 20 frames by `kmeans` when it is given no `method` or
  `n_frames`. `method` defaulted to `uniform` and `n_frames` was required, so a request
  with empty params was refused. A request that sets `n_frames` and omits `method` now
  names a `kmeans-` run, where it named a `uniform-` one. A request that states its method
  keeps its run id, a request that omits `n_frames` names the run of an explicit 20, and
  the frozen extraction ids (`frames_run_id`) do not move. The Python functions
  `extract_frames_single` and `extract_frames_multi` default to the same 20 frames by
  `kmeans`, where they took 50 by `uniform`.
- Changed: `train-pose` and `train-points` default `augmentation` to the new preset
  `standard`, which sets Ultralytics' `degrees` to 180 and leaves every other key at its
  default. A request that omits `augmentation` names a new run id. A request that states a
  preset, a dictionary or `null` keeps its run id, and `null` still trains with
  Ultralytics' defaults and no rotation. `train_overrides` applies after the augmentation,
  so a `degrees` set there wins. A resumed run applies none.
- Changed: `train-sleap` fills each unset setting of a pose head from the SLEAP profile of
  the head, and writes the filled values. Rotation fills on every backbone and
  `input_scale` on every backbone without `base_model`. `filters`, `filters_rate`,
  `max_stride` and `output_stride` fill on a unet without `base_model`. The rows are
  `SLEAP_PROFILE_SETTINGS`, the profiles that SLEAP 1.6.6 ships: `centroid` 0.5, 16, 2.0,
  16, 2; `centered_instance` 1.0, 24, 2.0, 16, 4; `single_instance` 1.0, 16, 2.0, 16, 2;
  `bottomup` 1.0, 16, 2.0, 32, 4; `multi_class_bottomup` 1.0, 16, 1.5, 8, 2; and
  `multi_class_topdown` 1.0, 16, 1.5, 16, 2 (`input_scale`, `filters`, `filters_rate`,
  `max_stride`, `output_stride`). Every pose head rotates by up to 180 degrees. A field
  that `sleap_overrides` names stays unset, so the override governs. The embedding head
  fills nothing.
- Added: the `train-sleap` fields `rotation`, `filters_rate` and `output_stride`, and
  `suggested_sleap_heads(max_instances_per_frame)` in `mosaic.tracking.sleap.training`,
  which returns `single_instance` for labels of one animal per frame at most, and the
  `centroid` and `centered_instance` pair otherwise.
- Changed: a pose-head `train-sleap` fine-tune follows its base. Each unset `filters`,
  `filters_rate`, `max_stride`, `output_stride` and `input_scale` takes the value that the
  base's training configuration states, and each head section takes the stride the base
  states for it. A base without a configuration, or without those keys, gives none and
  keeps the document of before. A fine-tune's run id gains `base_settings`, and a base
  named by path gains the content digest of its configuration, so editing that file names
  a new run.
- Changed: a `sleap` request with `max_tracks` and no `candidates_method` validates, and
  its unset `candidates_method` resolves to `local_queues` beside a track cap and to
  `fixed_window` otherwise. It was refused before. It names the run of an explicit
  `local_queues`, and every other `sleap` request keeps its run id.
- Moved, requests that name a new run id: an `extract-frames` request that omits `method`
  and sets `n_frames`; a `train-pose` or `train-points` request that omits `augmentation`;
  every `train-sleap` pose-head request, because the filled settings and `rotation` enter
  its digest; and a pose-head fine-tune, which adds `base_settings`.
- Unchanged, requests that keep their run id: every `extract-frames` request that states
  its method; a `train-pose` or `train-points` request that states `augmentation`, `null`
  included; every `train-sleap` embedding request, fine-tunes included; every `sleap`
  request that validated before; and every `trex` request that validates, since the
  detection refusal below moves no id.
- Moved, golden lines: `train-pose/data`, `train-pose/run-id`,
  `train-pose/run-id-bare-base` and `train-points/data`; `train-sleap/labels`,
  `train-sleap/with-overrides`, `train-sleap/input-scale`, `train-sleap/filters` and
  `train-sleap/run-id`; and the `centered_instance` pose document built through
  `TrainSleapParams` in `sleap_pose_head_configs.json`, which gains the profile's width,
  strides and scale, the rotation keys and `use_augmentations_train`.
  `train-sleap/embedding` and the 36 documents built without settings do not move. In the
  worked pipeline recipe (`pipeline_plan_golden.json`), the `train-pose` step moves
  because it omits `augmentation`, and the `trex` step moves because it now states
  `detect_type: background_subtraction`: the recipe digest and the run ids of `train`,
  `trex`, its tracks variant, `speed`, `templates` and `tsne` change, and the `trex` id
  equals that of `trex/background-subtraction-max-individuals`.
- Refused: `train-sleap` without `head`, with the choice named. Stored `train-sleap`
  params that omitted it are refused when submitted again.
- Refused: a `trex` request with YOLO detection and no `detect_model`, that is with
  `detect_type` unset or `yolo` (in the field or in `convert_extra_settings`), which
  loaded TRex's stock COCO `yolo11n.pt`, a model with no class for most lab animals. The
  refusal names the remedies: a `train-pose` or `train-points` run id or weights path in
  `detect_model`, or `detect_type` `background_subtraction`. It moves no run id and
  retires some: the runs on disk that such a request named cannot be requested again. The
  goldens `trex/defaults` and `trex/max-individuals` become `trex/background-subtraction`
  and `trex/background-subtraction-max-individuals`.
- Refused: strides that sleap-nn would change without a message. sleap-nn raises
  `max_stride` to the largest stride of a head section, so a stated or filled pair whose
  sections pass `max_stride` is refused, naming the section, and so is a `sleap_overrides`
  `max_stride` below the sections or a section stride above it. `output_stride` must be a
  power of two no larger than `max_stride`. An override of the backbone's `output_stride`
  is refused whatever its value, because sleap-nn replaces it with the smallest section
  stride; set the `output_stride` field. At run, a fine-tune refuses a stated
  `output_stride` above its base's `max_stride`, a stated `max_stride` below a stride the
  base states, and an override of a head section's stride above the base's `max_stride`. A
  base whose sections do not follow the head's ratio is accepted and keeps its strides.
- Refused: `rotation` and `output_stride` with the embedding head, `filters_rate` with
  `convnext`, `swint` or `base_model`, and a `sleap_overrides` key that names the path of
  a set `rotation`, `filters_rate` or `output_stride`. `suggested_sleap_heads` refuses a
  negative count with `ValueError`.
- Corrected, descriptions only, so no id moves: `track_max_speed` of `trex`. Unset, TRex
  does not apply 40: its conversion writes a quarter of the video width per second,
  `width * cm_per_pixel / 4` (80, 160 and 200 for widths 320, 640 and 800 at
  `cm_per_pixel` 1), measured with TRex on clips of known size. A conversion without a
  scale limits a fast animal to a quarter of the width in pixels per second, not to 40.
  `track_max_reassign_time` is TRex's documented 0.5 seconds, which no run states. The
  `detect_model` and `detect_type` descriptions give the requirement above, and the
  `n_frames`, `candidates_method`, `max_tracks` and `augmentation` descriptions and the
  `train-sleap` field descriptions follow the new defaults. mosaic does not send the
  speed, so every `trex` run keeps its tracking.
- Corrected, description and guide: `cm_per_pixel` of `trex` and the media variant guide
  said that TRex derives an unset `cm_per_pixel` as `meta_real_width / video_width`. TRex
  2.0.0 applies 1, and a `meta_real_width` of 64 on a 640 pixel clip left it at 1, so an
  unset `cm_per_pixel` tracks in pixels and a crop changes no factor. State `cm_per_pixel`
  to track in centimeters. No run id moves.

### The image size that a prediction uses

The default of `imgsz` is now `"auto"`, the size recorded with the model's mosaic
training, and 640 without that record. It was 640. The golden corpus is unchanged.

- Moved: the run ids, and the tracks variants, of the `ultralytics` tracker,
  `infer-pose`, `infer-points` and `predict-frames` over a YOLO or POLO model with
  `imgsz` `"auto"`, when its training record holds a size other than 640. The old run
  keeps its id, its output and its recorded 640. Stating `imgsz` as 640 names it again,
  for a repeat, an extension or a republish.
- Unchanged: a run with a number in `imgsz`, and a run with `"auto"` over a model
  trained at 640. `infer-localizer` reads no size and keeps its run ids at 640 and at a
  stated size. `predict-frames` over a SLEAP or Lightning Pose model keeps its run ids,
  at `"auto"` and at a stated 640. A request submitted before the change and run after
  it plans each step again, and a size that it leaves out is `"auto"`.
- Unchanged: `imgsz` `"auto"` over a model without a training record, a weights path
  included, is 640 and keeps its run id.
- Changed: `imgsz` of `infer-pose` and `infer-points` must be above 0, as that of the
  tracker and of `predict-frames` already was. A value of 0 or less is refused when the
  params are built.
- Changed: a plan that names a prediction before its training is registered cannot name
  the run when `imgsz` is `"auto"`, because the size is read from the training record.
  The step stays unresolved until the training is registered, and a number in `imgsz`
  names it at once. A step of the `ultralytics` tracker, `infer-pose` or `infer-points`
  that names a training step of its recipe takes the size from that step's params.
- Added: `resolve_image_size(ds, ref, kind, stated)` in `mosaic.tracking.image_size`
  returns a stated number, else 640 for a kind that reads no size, else the size of the
  training record, else 640 without one. It raises `ModelNotFoundError` for a reference
  that is neither an existing path nor registered.
- Added: `infer_payload(params, model_id, imgsz)` builds the payload of an inference
  run, and `planned_infer_identity(ds, kind, version, params, declared, stated)` names a
  run before it happens.
- Changed: `infer_identity(kind, version, params, model_id, imgsz)` takes the model's
  identity and the size instead of the dataset and the model reference, and reads no
  file. `infer_run_id`, `ultralytics_settings`, `predict_frames_payload` and
  `predict_frames_run_id` take `imgsz`. `predict_frames_model` is replaced by
  `checked_model_kind(params)`, which checks the models and returns their training
  kind without reading a file, and `predict_frames_identity(ds, params, model_kind)`,
  which returns the model identity, the image size and the run id.

### The media scale an entry read, and a digest of each tracks table's values

#### The media scale an entry read

No feature changes version and no run id moves. Every golden line is unchanged. The
feature index gains the column `consumed_media_scale`.

- Changed: `scale-to-cm` (`cm_per_pixel` unset) and `hidra` (`pix_per_cm` unset) now
  record the media scale each entry read in the new feature-index column
  `consumed_media_scale`, spelled `cm_per_pixel=<value>`, or `cm_per_pixel=unrecorded`
  when the media records none. After `set_media_calibration` changes or clears a
  sequence's scale, the next run recomputes that entry under the same run id (or
  refuses it as uncalibrated, with the existing error), `mosaic inventory` reports the
  run `complete-but-drifted`, and features reading its output recompute that entry
  too. A run with an explicit scale, and every other feature, records a blank cell and
  is never compared.
- One-time recompute: rows written by earlier releases gain the record, and recompute
  once (one extra inference per media-scaled `hidra` entry), only when the feature is
  run directly with `mosaic run` or `run_feature`. A recipe, a plan or the inventory
  serves them as current, so run each media-scaled `scale-to-cm` and `hidra` run once
  directly after upgrading.

#### A digest of each tracks table's values

No run id or tracks variant moves. Every golden line is unchanged. The tracks index
gains the column `table_digest`, and the `measure-tracks` JSON gains
`table_digests_measured`.

- Changed: each tracks table's row records `table_digest`, a digest of the table's
  column names, Arrow types and values that does not depend on the parquet writer or
  its options, and a feature compares it beside the table's source composition. A
  table written again in place with other values (a republish, a tracker run with
  `--overwrite`, an inference run, a conversion with `overwrite`) now recomputes the
  features that read it, and those features' downstream features. A table written
  again with the same values is still served from the cache. Consumers of rows with no
  source composition (`upgrade-tracks`, `resample-tracks`, bridged tables over a
  transcode or outside media) are no longer undetectable.
- One-time recompute: each feature entry recomputes once when its tracks row first
  records a digest. `mosaic measure-tracks --apply` (`Dataset.measure_table_digests`)
  records the digest on older rows, decoding every table.
- Release order: every host that commits to a dataset (queue committers, compute
  images, the API's mosaic pin) must run this release first, because an older host
  blanks the `table_digest` column when it writes the index. `measure-tracks` restores
  it.

### Worker counts within a container's CPU quota, and the track space of a converted output

#### Worker counts within a container's CPU quota

No run id moves and no golden line changes. `runlog.TERMINAL_STATUSES` is unchanged.

- Changed: the default worker count, a plan's `cpus` and `default_workers`, frame
  extraction's `parallel_workers: auto` and the media probe pool count the processors
  a container's CPU quota allows (cgroup v2 `cpu.max` or v1 `cpu.cfs_quota_us`, rounded
  up, the smallest from the process's cgroup up to the root) when it is below the
  affinity count. Media scans and `write_media_index` callers in API pods therefore
  start fewer probe workers. `physical_cpus` still divides a binding quota by the
  threads per core.
- Added: the run log's `started` event gains `machine.usable_cpus` and
  `machine.usable_cpus_source` (`cgroup_v2`, `cgroup_v1`, `affinity` or `host`).
  `logical_cpus` stays the host's count, and a log written before this release reads
  `0` and `""`.

#### The track space of a converted output

No feature changes version and no run id moves: the recorded space enters no run id
or composition. Every golden line is unchanged. `params.json` gains a key, and
`TrackSpace` gains the value `body_lengths`. A convert run stored by an earlier
release keeps reporting its input's space until it is run again.

- Changed: a feature run records the track space of its output in `params.json` as
  `_output_track_space`, null when the run keeps its input's space. `scale-to-cm` with
  `mode: convert` records `plane_cm` and `scale-to-bl` with `mode: convert` records
  `body_lengths`. A run whose space differs fails when the record cannot be written. A
  feature reading the converted table is checked against that space at run time and,
  when the parent run is already stored, when a recipe is planned: a pixel-only
  feature, or a planar feature reading body lengths, is refused with
  `schema_family_mismatch` instead of computing on the wrong unit.
- Added: the track space `body_lengths` (`TrackSpace`, `mosaic features list
  --track-space`, the MCP `describe_step_types` `track_space` filter and the catalog).
  Features that declare every space accept it. Planar features and features declared
  without spaces refuse it by name. A `def:` feature pinned before this release keeps
  three spaces in its sidecar and refuses `body_lengths` until it is re-pinned. A
  sidecar written by this release that lists `body_lengths` does not validate under
  mosaic 0.30.0 or earlier, so a host that reads such a definition must run this
  release first.
- Changed: `hidra` with `pix_per_cm` unset accepts another feature's output whose run
  records that it kept its input's pixels (for example `trajectory-smooth`). It still
  refuses centimeter input, a `scale-to-cm` convert output, and a feature input whose
  run was stored before runs recorded their output space.

## 0.30.0: crops steadied by smoothed headings and head points, overlay entries with refused ground truth fail alone, and mosaic-media 0.3.7

### Crops steadied by smoothed headings and head points

`interaction-crop-pipeline` goes from `0.4` to `0.5` (default golden `0.4-33c0805241` to
`0.5-1699be5896`) and `egocentric-crop` from `0.3` to `0.4` (both goldens keep their
hash), so every crop run id moves, and with `egocentric-crop` the identity models
trained on its crops. `trajectory-smooth` keeps `0.4` and every run id: its new params
enter the identity only when set. Every other golden line is unchanged.

- Fixed: a crop row whose heading is missing takes the heading of the nearest row
  with one, in both crop features. Before, it was cut unrotated and its center offset
  was still applied, along +x. A run with no heading anywhere stays unrotated, and
  its center offset, applied along +x before, is no longer applied.
- Added: `trajectory-smooth` takes `angle_columns`, angle columns in radians filled
  (with `interpolate_pose`) along the shorter turn and smoothed on their unit vector,
  so a heading crossing +-pi is no jump; `position_columns`, one more x and y pair
  filled and smoothed as a keypoint, such as TRex's `X#head`/`Y#head`; and
  `median_window`, a running median before the Savitzky-Golay filter. Its
  `temporal_reach` adds half the median window.
- Added: `interaction-crop-pipeline` takes `center_columns`, two columns that give the
  crop center (with `center_mode: default`), and `clahe_tile_px`, which equalizes in
  tiles of that many pixels, in place of `clahe_tile_grid_size` tiles: with
  `rotate_to_heading`, the region read before rotation, and otherwise the finished
  crop.

### An overlay entry with refused ground truth fails alone

No feature changes version and no run id moves. Every golden line is unchanged.

- Fixed: an overlay with `color_by: gt` or `pair_box_feature: gt` ranks the
  ground-truth label ids of the run's other entries when one entry's labels are
  refused (a `segments_v1` or `multi_label_v1` file, or a `labels` array of more than
  one dimension), and warns naming that entry. That entry alone fails and is listed in
  `failed_entries`, where before every entry failed and the run raised
  `AllEntriesFailed`. A run with no refused labels draws the same colors as before.

### mosaic-media 0.3.7, for PyAV 19.1

No run id moves and no golden line changes.

- Changed: mosaic requires mosaic-media 0.3.7. It sets a video stream's size, pixel
  format, encoder options and thread type on the codec context, which PyAV 19.1
  expects. With mosaic-media 0.3.6 under PyAV 19.1, every video read or write emits a
  `DeprecationWarning`.

## 0.29.0: behavior label series and scoring revisions, tracks import, per-attempt index rows, multi-head classifiers, individual series and keyed joins

### Overlay ground truth from a labels source, and refused label reads

Overlay run ids move within overlay `0.2`, new in this release: the default golden goes from
`0.2-f65505be41` to `0.2-26c63038e2`. No feature changes version, and every other run
id and golden keeps its value.

- Changed: overlay 0.2 replaces `label_kind` with `labels`, a
  `GroundTruthLabelsSource` (`{"kind": "behavior"}` by default, `null` draws none). It
  reads the converted labels of a kind or the revisions of a scoring, and refuses
  `behavior`, `remap` and `mask`. A recipe that sets `label_kind` is refused. The drawn
  labels enter the run identity. An entry without ground truth is still drawn, with a
  warning. Scene-level `[-1, -1]` events label the whole frame, and ground-truth labels
  and pair boxes take the palette ranked over the run's entries.
  `load_ground_truth_labels` takes a label file or revision entry, and `build_overlay`,
  `play_video` and `play_video_with_spec` take `ground_truth` in place of `label_kind`.
- Changed: a label read over rows without ids is refused when the file holds a pair
  event stored in one direction with the first id larger and no mirrored event at its
  frame, because symmetric deduplication would silently leave that frame unlabeled. The
  refusal names the file and up to five events. It covers
  `load_labels_for_feature_frames`, `events_for_frames`, `events_for_rows` and
  `load_values`. `deduplicate_symmetric=False` reads the events.
- Changed: a label file whose `labels` array has more than one dimension is refused,
  naming the file and its shape, where it was flattened before. The check covers
  `load_labels_auto`, the label event readers, `load_ground_truth_labels` and
  `label-statistics`.

### Gaussian HMMs over latents, and average precision in evaluate-labels

No feature changes version and no run id moves in 0.29.0 for these changes. Every
golden line is unchanged.

- `arhmm` accepts `n_lags: 0`, which fits a sticky Gaussian hidden Markov model with
  one mean and covariance per state, for example over `vame` latents (`vame` ->
  `arhmm`). Each sequence is fitted on its own, and a fit is reused through `model`.
  Existing `arhmm` run ids and outputs are unchanged.
- `evaluate-labels` takes an opt-in `metrics: ["average_precision"]`. It adds each
  class's step-wise average precision to `per_class` and their mean over
  `average_over` as `mean_average_precision`, ranked by the `prob_<class>` columns over
  the rows F1 scores. A labeled row with no prediction ranks last, at probability 0.
  Under `bootstrap` the step also gives average-precision intervals, recomputed from
  the rows of each resampled set of entries. `clusters` mode and an input with no
  `prob_<class>` column are refused. A run that leaves `metrics` unset keeps its run
  id, and its `metrics.json` gains null average-precision keys.
- `mosaic.core.evaluation` adds `average_precision_scores`,
  `bootstrap_average_precision` (the entry bootstrap for average precision, on the
  draws `bootstrap_sequences` uses for the same seed) and `probability_columns`.
  `mosaic.core.resample` adds `resampled_weights`.

### Pair frames where one animal is untracked, and the pair key

No feature changes version and no run id moves in 0.29.0 for these changes. Every
golden line is unchanged: `interpolation.keep_untracked_frames` enters a run id only
when set.

- pair-egocentric, pair-position, approach-avoidance and pair-posedistance-pca: the new
  `interpolation.keep_untracked_frames` keeps a frame while at least one animal of the
  pair is tracked. The untracked animal's values are interpolated linearly across the
  gap and held at the edges, headings turn the short way round, the frame takes the
  tracked animal's time, and each animal gets a 0/1 tracked column (`A_tracked`/
  `B_tracked`, or `id1_tracked`/`id2_tracked`). pair-posedistance-pca fits its basis
  only on the frames where both animals are tracked. A sequence fit then cuts runs only
  where neither animal is tracked; a fit that lists `columns` must name the flags.
  Unset, run ids and outputs are unchanged.
- Docs: a pair row is keyed by (frame, id1, id2). `perspective` is derived from the
  ids: 0 when id1 is the lower id, 1 on the mirror row, and -1 (with id2 -1) on
  multi-head-classifier self rows. The column stays.

### Tracks import

No run id moves. Every golden line is unchanged, no feature or converter `version`
bumps, and a conversion's variant keeps the id it had. A tracks table converted at a
measured rate reconverts once, and the features over it recompute once, and two new
record kinds need every committing host to run this release first. The changes that
refuse something or change an outcome come first.

- Changed: `Dataset.write_tracks_raw_index` replaces a row only when its path lies in
  the set its walk covers (under a scope directory and not outside `_tracking`,
  `feature_definitions` or a label series, matching the call's patterns and none of its
  exclude patterns). It dropped every row under a scope directory and found again only
  the files its patterns match, so a write into an entry's directory with a narrow
  pattern no longer drops the rows of the files beside it. It also raises
  `RawEntryNamedTwice` (`mosaic.core.pipeline.tracks_raw_index`, a `ValueError`) before
  it writes anything, when two files of a format that converts one file per entry would
  name one entry that the call assigns. The check covers the entries the call assigns
  and no other row of the index.
- Changed: a conversion refuses an entry that two raw files of one such format name, as
  an entry error naming both files, before it converts either. It converted the first
  file and skipped the second without a message. A dataset with such rows, from
  `adopt_raw_rows` or an index written before 0.27.0, fails the entry on its next
  conversion. Remove the second file from the raw index (delete it and scan again, or
  narrow the source's patterns or add `exclude_patterns`), or give each file a sequence
  of its own with `--sequence-path-pattern`, and convert again. `trex_npz` merges the
  files of one sequence and is not affected.
- Changed: a conversion refuses a table that lies outside its entry's indexed media, as
  an entry error that names the entry, the first value outside and the limit. A
  standalone entry's table that holds a frame at or past the recorded frame count plus 2
  frames for each clip is refused, and so is a table whose body center `X` lies more
  than 5% of the width outside `[0, width]`, or `Y` of the height, for a converter that
  emits pixels. A division's frame bound has no tolerance and now names the first frame
  outside. An entry without indexed media, or whose media lacks the count or the size,
  is not bounded on that axis. The bounds apply on every path, the command line
  included.
- Changed: `convert_all_tracks` and `convert_one_track` write no row for a table whose
  raw row was removed while the conversion ran, and fail the entry, keyed by the table's
  source path. `write_tracks_row` and `TracksRowDraft.write` raise `RawRowRemoved`
  (`mosaic.core.pipeline.tracks_index`) for a single row, and `write_tracks_rows`
  returns the drafts it left out, whose tables the `TableCommitter` unlinks. A
  conversion queued outside the API whose import is deleted between its flush and the
  batch commit still leaves its table listed, and `Dataset.drop_raw_tracks` over the
  same directories removes it.
- Changed: a `convert-tracks` attempt that loses some entries ends `finished` with the
  lost entries in `Result.failed_entries` and their `entry_error` events, where it ended
  `failed`, and the command line reports `"status": "partial"`. A run that loses every
  entry still raises `AllEntriesFailed`. In a request the conversion step reads
  `partial`. A step that does not depend on its scope computes the entries that
  converted, and a lost entry's output arrives under the same identifier once a later
  attempt converts it. A `scope_dependent` step that reads the conversion's tracks,
  directly or through scope-free steps, is refused with `CoverageShortfall` naming the
  missing entries, or a lost file that names no sequence, until `allow_partial`. A file
  of several sequences that loses only some of them keeps its table, so its loss is
  reported by its `entry_error` and the run's `partial` status and not by coverage.
- Changed: a table that a converter timed at the entry's measured frame rate now records
  the media it was timed against, as every conversion of an entry with indexed media
  does. A row of a timed converter written before, with no `fps` set, reads as not
  current, so each such entry is converted again once and every feature over it
  recomputes once. A re-probe that changes an entry's media converts that entry again.
  The tracks cell of a feature over a conversion whose row records media carries a
  `;media=` term, and one over a converted division placed past frame 0 carries its
  `first_frame`, so each recomputes when its table is next converted. A TRex row, a row
  of a variant with an explicit `fps`, and an entry with no indexed media stay current.
  On a dataset whose media root is `media`, no media is recorded, and a table timed at a
  measured rate is served as current after a re-probe.
- Changed: a recipe's `convert-tracks` step takes a step scope, which the plan refused,
  and the request's scope narrows it as well. The step converts the entries both select,
  read against the raw rows of its format and not the media, so a request on a dataset
  without tracks converts the raw entries it names. The plan refuses a scope that
  selects no raw row, and one that selects none of the rows that name a sequence while
  it leaves every file of several sequences unread, naming the scope. Two requests that
  scope one conversion to disjoint entries are not duplicates. A scope by `sequences`
  alone, a blank group or the `infile` group policy reads every file of several
  sequences, so the step never reads complete. Scope such files by groups or entries.
- Changed: a conversion fills the blank digests of the raw rows it reads, and of each
  companion record without one, before it composes, and records them in
  `tracks_raw/index.csv`. A table converted before from rows without digests stays
  current.
- Changed: a conversion records the `correction` revision of a promoted correction in
  its variant's `params.json`, at 1 and above, and omits it at revision 0.
  `mosaic reconcile` reads the revision of a variant recorded before from its index rows
  and reports it `ok`.
- Added: `mosaic convert-tracks` takes `--entries`, `--groups` and `--sequences`, with
  the syntax and saved selections of `mosaic run`.
- Added: two record kinds of a rows file, `raw_digests` (`RawDigests`) and
  `variant_correction` (`VariantCorrection`, in `mosaic.core.pipeline.rows_file`). An
  older host refuses a rows file that holds either as `RowsFileCorrupt`, so every host
  that commits a batch, a queue's committer included, runs this release before any
  attempt records them.
- Added: `Dataset.drop_raw_tracks(directories)` removes an import's raw rows, then the
  rows of every variant that were converted from its files, and their tables, and
  returns a `DroppedImport`. `Dataset.adopt_tracks_raw_rows` adopts a linked dataset's
  raw rows of one format for named entries.
- Added: `TracksRawRow` and its row family `TRACKS_RAW_FAMILY`
  (`mosaic.core.pipeline.tracks_raw_index`), with `rebuild_tracks_raw_compositions`,
  which rewrites `tracks_raw/sequences.csv` after a commit that applies digests.
  `CompanionRecord`, which holds one companion of a raw row, moves from
  `mosaic.core.pipeline.tracks_raw_index` to `mosaic.core.pipeline.raw_companions`.
  `FrameBound` (`mosaic.core.pipeline.placement`) carries the media's frame bound of a
  table, and `write_tracks_rows` and `write_tracks_row` take a `media_composition` that
  a conversion reads at its start.
- Added: `PlannedStep.selected_entries` holds the entries a scoped conversion step
  selects.

### mosaic-media 0.3.6

No run id moves and no golden line changes. The pixels of a video that mosaic writes
through mosaic-media's writer do.

- Changed: mosaic requires mosaic-media 0.3.6. Its writer converts frames to yuv420p
  with exact rounding, so an AV1 media variant, a joined store export or an annotated
  pose-inference video written from now on is about two gray levels brighter than
  before, and closer to its source. A file written earlier keeps its pixels and its
  run id.
- Changed: an AV1 media variant with `allow_hardware` set is encoded by `av1_nvenc` on
  a GPU that encodes AV1 (Ada and newer). Before, the writer's encoder probe failed on
  every GPU and the variant was encoded by `libsvtav1`. `allow_hardware` stays out of
  the run id, so the variant's bytes depend on the host that wrote it.
- Changed: the writer refuses a frame rate that is not positive and finite with
  `MediaProbeError`, before it creates a file.

### Behavior label series

No run id and no output moves. Every golden line is unchanged, no feature or converter
`version` bumps, and a run that reads no revision keeps its id and its output bytes. The
two BORIS converters keep their outputs and variant ids. A new run of one of eleven
readers records `behavior` in its index row and in `params.json`'s
`_scope.consumed_roots`, a sidecar that declares `multi_label_reader` is written at
version 3, and the breaking changes come last.

- Changed: a new run of each of eleven readers (`calibrate-probabilities`,
  `evaluate-labels`, `event-response`, `extract-labeled-templates`, `fit-label-map`,
  `label-statistics`, `lightning-action`, `multi-head-classifier`,
  `probability-ensemble`, `sequence-classifier` and `tune-threshold`) records `behavior`
  in its index row's `consumed_roots` cell and in `params.json`'s
  `_scope.consumed_roots`. The `behavior` composition cell stays blank while the run
  reads no revision. A run written before keeps the cells it has. `feral` and
  `label-predictions` do not declare the root and refuse a labels source with
  `revisions`.
- Added: the `behavior` label series. `labels_raw/behavior/<scoring id>/rev<N>/` contains
  one scoring's events across its sequences as `events.mosaic.json`, a payload of
  format `mosaic-behavior-events` version 1 that is the revision's identity, an
  `events.csv` export beside it and `manifest.json`. `RESERVED_SERIES` is empty, so
  `behavior` is no longer a reserved name. `mosaic.core.annotations.behavior_events`
  exports `BehaviorEventSet`, `BehaviorEthogram`, `BehaviorCategory`,
  `BehaviorModifier`, `BehaviorSequence`, `BehaviorIndividual`, `BehaviorEvent`,
  `behavior_events_payload` and `read_behavior_events`, and
  `mosaic.core.annotations.projection` exports
  `write_scoring_revision(ds, *, scoring_key, events, csv, origin, origin_ref="")`,
  which saves the next revision and writes nothing for events that did not change.
- Added: `GroundTruthLabelsSource.revisions` (a tuple of `LabelRevisionRef`) reads
  revisions of the `behavior` series in place of the labels index, and
  `GroundTruthLabelsSource.categories` (a tuple of API category ids, all interval
  categories when unset) selects the categories a reader learns. Both are refused
  beside another `kind` and, for `categories`, without `revisions`, and neither enters
  `_params`. A run that reads a revision adds a `_label_revisions` term and records
  `ScopeBlock.behavior_reads` (`_scope.behavior_reads` in `params.json`), a
  `BehaviorReadRecord` for each revision and source. `BEHAVIOR_ROOT`
  (`mosaic.core.pipeline.behavior_reads`) names the root, and a status read rebuilds the
  run's `behavior` cells from the record as a `BehaviorCompositionRead`. A reference
  without `revision` reads the latest indexed revision.
- Added: a revision reads per frame, as one `individual_pair_v1` class per ids pair and
  frame, or, where the source sets `behavior` or the reader declares
  `multi_label_reader`, as `multi_label_v1` bouts and scored ranges. `RevisionLabels`,
  `LabelInput` and `open_label_arrays` in `mosaic.core.revision_labels` name and open
  one entry of a revision, and the readers of a label file (`label_file_background`,
  `load_labels_auto`, `load_labels_for_feature_frames`, `label_events`,
  `multi_label_rows`) take a `str | LabelInput`. `path_lookup` in
  `mosaic.core.pipeline.types` narrows a `DependencyLookup` to paths and refuses an entry
  whose value is a revision. `reads_multi_label` answers the flag, and
  `Flags.multi_label_reader` records it in a feature definition's sidecar. A sidecar
  whose class declares `multi_label_reader`, `True` or `False`, is written at format
  version 3, and an older toolkit refuses it by its format. Every other sidecar keeps
  version 1 or 2.
- Added: `resolve_labels_source` (`mosaic.core.pipeline.labels_source`) resolves a labels
  source once for its lookup and its identity terms. It raises `RevisionsSourceRefused`,
  a `ValueError` with `.field`, the params field of the source, for a refusal of
  a source with `revisions`: a feature without the `behavior` root, a `remap` key,
  `mask` id or selection the reading does not write, two revisions that share an entry
  or differ in their ethogram, a set of tracks variants that is not one, and a key that
  several datasets indexed with no `origin_uuid`. `resolve_feature_identity` raises it
  too, and a plan reports it as a problem at `params.<field>` of the step. A revision
  that is not indexed leaves the step unresolved.
- Added: the keywords `scoring_revisions` (the revision of each scoring key that a
  reference names without one) on `run_feature`, `resolve_feature_identity`,
  `plan_pipeline`, `plan_with_cleanup`, `planning_request`, `submit_request` and
  `run_pipeline`, and `scoring_payloads` (events not yet written, by key) on
  `resolve_feature_identity`. `series_payloads` of the plan takes `("behavior", key)`.
  `Request.scoring_revisions` records them in the request file, `Plan.scorings_read`
  records the revision a plan read for each key, and `RetirementKeeper.scoring_revisions`
  plans a kept pipeline against the revisions it read. Each is left out of its file
  while empty, and a request without one reads in an older mosaic.
- Added: `CatalogEntry.revision_fields`, the fields of `ground_truth_fields` that take
  the form `GroundTruthLabelsSource(kind="behavior", revisions=[...])`: every such field
  of a class that declares `behavior`, and none of any other class. A feature
  definition lists none, because its params cannot type a field as that source.
- Added: the `labels_left_out` run-log event, one for each entry that reads a revision
  without some of its events or frames, with `key`, `revision_key`, `revision`,
  `unlinked_events`, `self_partner_events`, `overlap_frames` and `message`. It is neither
  a status nor terminal, and the run is not `partial`.
  `RunLogSnapshot.entries_labels_left_out` counts it, `read_labels_left_out` lists it
  (`LabelsLeftOutRecord`, `LabelsLeftOutPage`), `JsonlRunLog.labels_left_out` and
  `JobContext.labels_left_out` write it, and
  `StepAttempt`, `RunStatusWire` and `StepStatusWire` report `entries_labels_left_out`,
  `labels_left_out` (`LabelsLeftOutWire`) and `labels_left_out_has_more`. The count is
  required on `RunStatusWire`. `mosaic status` prints a line for each. A reader that
  predates the event folds the log as before.
- Added: `load_values` reads a source with `revisions`. `tracks_run_id` also names the
  tracks variant whose links place the events, and without it the sources must read one
  variant. It issues one `LabelsLeftOutWarning` (`mosaic.core.pipeline`) for each entry
  that loses labels. It refuses a source whose read events are all unlinked in the
  variant, as a run does, and the message names `tracks_run_id`. A run over a source
  whose revisions hold no sequence of its entries is refused before its run root is
  made, naming the revisions and the entries asked for. `load_values` reads such a
  source as unlabeled.
- Added: `read_boris_events` reads a BORIS aggregated-events export given as text, and
  `BorisColumns.media_file` and `.fps` name two more columns. `NO_FOCAL_SUBJECT` is the
  default of `read_boris_events` and of both BORIS converters' `no_focal_subject_name`.
  `read_boris_events` refuses a file that is empty, lacks a column or has a start or stop
  that is no number, with one readable message, and reads a point event without a stop
  as stopping where it starts. A BORIS table whose subject column is empty on every row
  converts.
- Added: `LabelSeriesTamperedError.path`, the changed file's place in the series layout
  (`labels_raw/<series>/<key>/rev<N>/<file>`). A caller need not parse the message.
- Breaking: `DependencyLookup` is `dict[tuple[str, str], LabelInput]`, where it was
  `dict[tuple[str, str], Path]`. A reader that opens a lookup's files by path calls
  `path_lookup` on it.
- Breaking: `ScoredEventRecord` has the required fields `media_file`, `file_fps` and
  `partner_candidates`. `boris_event_records` is the one constructor in `src/`.
- Breaking: `LabelSeriesTamperedError(message, path)` takes the path as a second
  argument.
- Breaking: `resolve_labels_variants` and `resolve_labels_content` of
  `mosaic.core.pipeline.run` are replaced by `resolve_labels_source`, and
  `sidecar_format_version` takes `(flags, attributes)`.

### COCO identity keys, idtracker.ai 6 files, YOLO keypoint names and point labels

Run ids move for `prepare-training-data` (0.3 -> 0.4), and for every step that reads a
preparation (`train-pose` and what it trains), in 0.29.0. `mosaic reconcile` reports an
earlier preparation as one whose recorded recipe no longer reproduces its identifier,
and the next run prepares its data again and retrains its train-pose steps. No feature
changes version, and no tracker run id or tracks variant moves.

- `read_coco_keypoints` takes `identity_key` (`"track_id"` by default, or
  `"attributes.track_id"` for CVAT, `"attributes.object_id"` for sleap-io, or
  `"instance_id"`) to read instance identity from a COCO file another tool wrote. It
  warns, naming the key, when the named key is empty but another of these keys carries
  an identity. An identity of 0 reads as "0".
- A new format, `idtrackerai_h5`, reads the `trajectories.h5` of an idtracker.ai 6
  session into `mosaic_v1` pixels. It takes the same params as `idtrackerai_csv` and
  gives the same table. It reads `trajectories`, `id_probabilities` (with
  `identity_probability`), and the file's `frames_per_second` and `body_length`
  attributes. It has no companions, and a file of any other layout is refused naming
  what it holds.
- `idtrackerai_csv` now reads the version 6 export: `trajectories.csv` and
  `id_probabilities.csv` may begin with a `seconds` column, which is accepted and not
  read. Its version stays 0.1, and a `seconds` column anywhere else is refused naming
  the header.
- prepare-training-data 0.4: a yolo-pose preparation writes `kpt_names` into its
  `data.yaml`, so a YOLO pose model trained on it names its keypoints instead of
  numbering them `0`, `1`, ... . Every preparation's run id moves to 0.4, so re-running
  a recipe re-prepares its data and retrains its train-pose steps.
- Training provenance gives a pose model's keypoint count from the preparation's
  recorded keypoint schema when its `data.yaml` is gone, and reports a `data.yaml` whose
  keypoint count disagrees with that schema in `stopped_at`.
- convert-points records the CVAT `label` of each class's points in a new
  `point_labels` column of its converted-dataset row, and refuses an export in which
  one class holds points of more than one label, naming the class and the labels. An
  older converted-dataset index gains the column on its next write.
- The `mosaic_v1` and `trex_v2` schema descriptions and the tracks docs now say that a
  point model's `X`/`Y` (infer-points, infer-localizer, TRex on a point model) is the
  point the model was trained on, and that a one-keypoint pose's `X`/`Y` is that
  keypoint. Either is the body center only when the annotated point was.

### One X display per parallel TRex worker, and lone top-down halves refused

No feature changes version and no run id moves in 0.29.0 for these changes.

- `run_trex_batch` now refuses `parallel_workers` above 1 unless the new `displays`
  argument names at least one X display per worker, each served by its own Xvfb. Each
  worker runs all its videos on its own display. Before this change every worker shared
  one display, and all but one TRex process stalled without an error. A parallel call
  with no `displays` now raises `ValueError` before it starts any video.
- A `sleap` run whose models include a `centered_instance` or `multi_class_topdown`
  model but no `centroid` model is now refused before it starts. The error names the
  heads it read. `train-sleap`'s `head` description and the training guide now say that
  the default, `centered_instance`, is the second half of a top-down model and needs a
  `centroid` training, and that `single_instance`, `bottomup` and
  `multi_class_bottomup` run alone.

### Invalid saved recipes, unread steps, plan open requests and fingerprints

No feature changes version and no run id moves in 0.29.0 for these changes.

- A request whose saved recipe no longer validates (for instance after an upgrade
  tightened a feature's params) now starts no step: the driver records every unfinished
  step `failed` with the new additive refusal reason `recipe_invalid`, whose `problems`
  detail lists the validation problems, and a single step or queue attempt that meets
  such a recipe records the same refusal (exit 65) instead of exiting 1 with no reason.
- A step that only bound steps read (every step below it is bound with `bind`, or is
  itself such a step) is no longer computed: the plan marks it with the new optional
  `unread` field (`asked` 0), the request does not list its run as computed, and every
  driver, queue attempt and `mosaic pipeline settle` records it finished with no run id
  (state `unread`, a cache hit); a subset of it is refused as `subset_refused` with
  cause `unread`.
- A plan's `open_requests` (MCP `plan_recipe`, `mosaic pipeline plan`) now lists the
  running requests of any recipe that compute one of the plan's runs, the same ones a
  submission reports as duplicates, plus the orphaned requests of the plan's own
  recipe; each item's `recipe_digest` shows which recipe it belongs to.
- A plan fingerprint now also carries the steps the plan reuses, after its digest.
  Submitting with a reviewed fingerprint returns `conflict` when a run the plan reused
  was removed after the review, and still accepts another request finishing a shared
  step. Fingerprints from plans reviewed before this release read stale once.
- A cleanup or retirement confirmation no longer goes stale when another request
  finishes a step of a keeper's plan, and a `plan_recipe` paging cursor stays valid
  when another request finishes a step the plan shares.

### Reconcile without --force, tags CSV from recipe roots, and recipe diagrams

No feature changes version and no run id moves in 0.29.0 for these changes.

- Removed: `mosaic reconcile --force`, the `force` argument of `Dataset.reconcile` (and
  of `run_reconcile` and `IdentityReconciler.reconcile`), and the `"forced"` key of
  `mosaic reconcile --json`. None of them ever did anything. A caller that passed
  `--force` or `force=` or read `"forced"` must drop it. The reconcile `Verdict` and
  `FindingAction` types no longer list the values that no finding carried (`drift`,
  `orphan`, `dangling`, `non_portable`, `row_pruned`, `path_rewritten`, `deleted`).
  Reconcile removes no run directory and no output file: a run it reports and leaves
  stays on disk, and every later pass reports it again until you remove it or recompute
  it.
- MCP `manage_dataset` `import_sequence_tags` also reads the tags CSV from the server's
  `recipe_roots`, beside `source_roots`, so a client of a server with read-only sources
  can write the CSV where it writes recipes. A path outside both is refused naming both
  settings.
- `mosaic pipeline show --diagram PATH` draws a recipe to a PNG or PDF as a colored
  indented tree, each feature step named by its slug and each op by its kind, without
  opening a dataset. `--json` then names the file in a `diagram` key.

### Global-scaler dtypes, classifier row and perspective params, movement keypoint_names, and FERAL crops and chunk geometry

Run ids move for `global-scaler` (0.3 -> 0.4) and `interaction-crop-pipeline`
(0.3 -> 0.4), and once for `movement-smooth` and `movement-filter-interpolate` (no version
bump), and for every step that reads their output, in 0.29.0. `mosaic reconcile` reports
an earlier run of any of them as one whose recorded recipe no longer reproduces its
identifier, and the next run computes it again under its new id. `xgboost`,
`sequence-classifier` and `feral` keep their run ids while the new params are unset.

- global-scaler 0.4 writes each scaled column, in its output and in
  `scaled_templates.parquet`, in its input column's floating dtype (float32 input stays
  float32, other columns are written as float64). Run ids of global-scaler and of every
  run downstream of it move.
- xgboost gains `max_rows_per_class` (unset by default, drawn with `random_state`). It
  caps the train rows kept per class before the memory check, the cross-validation folds
  and every fit, and `reports.json` records each class's available and kept rows under
  `train_rows`. Run ids are unchanged while it is unset.
- sequence-classifier gains `perspective` (an int, unset by default). It predicts one
  perspective of a pair input, with half the network passes, and outputs only that
  perspective's rows. An input without a `perspective` column is refused. Run ids are
  unchanged while it is unset.
- Breaking: movement-smooth and movement-filter-interpolate no longer take
  `keypoint_names`, which never reached their output, and a recipe that sets it is
  refused with a message naming the removal. The run ids of both features move once,
  with no version bump, because the param left their identity.
- interaction-crop-pipeline 0.4 writes every crop, color and gray, as mp4v through OpenCV
  on every host. Color crops used to be AV1 on hosts whose ffmpeg could encode AV1, and
  FERAL's decord reader cannot decode AV1. A host whose OpenCV cannot open an mp4v writer
  now refuses the run and names the codec. Existing interaction-crop-pipeline runs go
  stale.
- feral: a step that applies a model through `model` or `model_dir` is refused when its
  `chunk_length`, `chunk_step` or `resize_to` differs from the value the model trained
  with. The error names each param with the step's value and the trained value.
  `chunk_shift` stays the step's own apply stride, and a `model_dir` checkpoint that
  records no chunk geometry keeps the step's values. A step that relied on the defaults
  while its model trained with other values must now set them.

### Trajectory-smooth on time, track-subsample orientation and clips, and media index backups

Run ids move for `trajectory-smooth` (0.3 -> 0.4) and `track-subsample` (0.4 -> 0.5), and
for every step that reads their output, in 0.29.0. `mosaic reconcile` reports an earlier
run of either as one whose recorded recipe no longer reproduces its identifier, and the
next run computes it again under its new id. Every other feature's run id, output and
golden keeps its value; `speed-angvel` stays at 0.3.

- trajectory-smooth 0.4: a filled centroid or pose position is now placed by its row's
  time rather than its row number, so filled values change on tables with dropped frames
  (run ids change). Tables without a time column are filled by row as before.
- trajectory-smooth (`expand_frames`, `savgol_window`, `long_run_frames`) and speed-angvel
  (`smooth_window`, `step_size`) still count their windows in rows. On a table with
  uneven time steps they now log a `time_irregular` warning naming the feature and the
  largest step. speed-angvel stays at 0.3 and its outputs are unchanged.
- track-subsample 0.5: `kmeans` and `clips` orient each pose from the new `front_idx`
  (default 0) and `rear_idx` (default 1) keypoints and never read an `ANGLE` column. They
  now refuse a table without keypoints or with too few finite rows, naming the count,
  where they used to fall back silently to a stride sample. Existing track-subsample
  outputs are stale.
- track-subsample 0.5: a `clips` clip is now `clip_len` consecutive frames of one animal,
  grouped by id, instead of consecutive rows that mixed animals on a multi-animal table.
  `kmeans` keeps per-animal rows, now documented.
- Fixed: `prune-media` and `reprobe-media` no longer overwrite an earlier backup of a
  media index made in the same second. A second backup now gets a numbered suffix
  (`index.csv.<UTC second>-1.backup`), and the backup holds the rows that the write
  replaced.
- Fixed: `reprobe-media --apply` no longer loses media index rows that a scan, transcode
  or prune wrote while it was probing. Its changes are applied to the rows read under the
  index's lock.
- Changed: `prune-media --apply` and `reprobe-media --apply` hold the dataset lock
  shared. Each is refused with a `conflict` error while `reconcile --apply` runs, and a
  running one makes `reconcile --apply` wait its turn. Dry runs take no lock.

### A second TREx environment for POLO point models

No run id and no output moves. `MOSAIC_TREX_POLO_CONDA_ENV` and `MOSAIC_TREX_POLO_BIN`
place TRex and enter no `Params` field, payload function or output, so a run's `run_id`
is the same wherever TRex ran, and every golden is unchanged. A TRex run reads them
only for a POLO point model, and a machine that sets neither runs everything in the
environment `MOSAIC_TREX_CONDA_ENV` names, as before.

- Added: `MOSAIC_TREX_POLO_CONDA_ENV` and `MOSAIC_TREX_POLO_BIN` name a second TRex
  environment whose Ultralytics is the POLO fork. Upstream Ultralytics cannot load a
  POLO point model, which pickles `LocalizationModel`, so `mosaic track trex` with a
  `train-points` model failed in a TRex environment that held upstream. `run_trex`
  now launches both phases from the second environment for a `train-points` run id, and
  for a bare weights path whose checkpoint pickles `LocalizationModel`; the checkpoint's
  pickle is read for the class name and never loaded. Any other detection model, and
  every run on a machine that names no second environment, runs in the first.
  `mosaic.tracking.trex.TREX_POLO_ENV` is the placement for the wrappers
  (`run_trex_convert(..., env=TREX_POLO_ENV)`).
- Changed: Claude Desktop's server entry copies a tool variable whose tool name holds an
  underscore, so `MOSAIC_TREX_POLO_CONDA_ENV` reaches it.

### Label-statistics over tables without an id

No run id, golden or output byte moves, and no feature version changes.

- Changed: label-statistics reads a group-level table without an id, such as
  collective-motion-metrics writes: one row per (group, sequence), or one per value of
  the new `subgroup_col` param. It emits the level of its input. It refuses pair rows
  without an id, and labels that name an individual on such a table. Runs over a table
  with an id keep their run ids.

### Lighter imports of the pipeline types and params

No run id, golden or output byte moves, and no feature version changes.

- Changed: importing `mosaic.core.pipeline.types`, its `feature` module, the pipeline
  markers, media inputs, op identity or preprocess layout no longer loads pandas or
  joblib, so `mosaic.core.pipeline.types` imports in about 4 ms instead of 450 ms. The
  types package binds its names on first access and keeps the same public names. The
  TRex, SLEAP and LitPose params take `JsonValue` from `mosaic.core.json_value`.

### Temporary-file sweep, pair-frame reports, selection tags and a faster lightning-action spool

No run id, golden or output byte moves, and no feature version changes.

- Fixed: a worker killed in the middle of an atomic write (SIGKILL, the out-of-memory
  killer, a lost node) no longer leaves its hidden temporary file in the run root.
  Temporary files now name the attempt or process that wrote them, and each run start
  removes the ones whose writer is gone. A file of a running writer stays. A file with
  no named writer goes after 24 hours. Process-named temporary files avoid reserved
  characters in file names, so they are safe on Windows and SMB mounts.
- Changed: pair-egocentric, pair-position, approach-avoidance and pair-posedistance-pca
  log per entry how many of the frames that both animals' tracks span they wrote a row
  for, with a warning that names the pairs that lost the most, including pairs whose
  animal cleaning removed entirely. Sequence-series training (`collect_runs`) adds the
  labeled frames of the runs shorter than `min_run`, and the positive frames of each
  output, to its existing warning.
- Changed: visual-network refuses a table that lacks the tail or an outline keypoint
  column, or a direct apply call, with the keypoints the table carries. In a run, a
  missing head, eye or heading-back column is still refused by the column contract,
  which names the missing columns only.
- Changed: `mosaic selection save` takes `--tag NAME=VALUE`, as `pipeline plan` and
  `summarize` do, and its `--from-scope` help names the `sequence_tags` form. The MCP
  `manage_dataset` `add_source` takes `exclude_patterns` for tracks and labels sources.
- Fixed: a pipeline step named `tracks` no longer makes the recipe tree and the pipeline
  diagram recurse without end. The refusal of an op named in a feature step's `inputs`
  says to name `tracks` in the step's `inputs` and add `"tracks": {"step": "<id>"}`
  beside `inputs`, or, for a feature that reads feature outputs only, to put a feature
  step that reads the tracks between them.
- Changed: lightning-action writes its training and prediction CSVs about 4x faster,
  with the same bytes and the same run ids.

### Partial runs, chained source reads, resample rates and pooled cameras

No run id and no golden moves, and no feature version changes. Valid resample rates keep
their run ids.

- Changed: `transcode` now ends `failed` with `AllEntriesFailed` when every entry it
  attempted failed, instead of finishing with exit 0. The JSON of `mosaic pipeline run`
  (both `--request` and `--recipe`) gains a `partial` list naming each step that lost
  entries and the entries it lost. `status` still reads `finished`, `verdict` reads
  `partial`, and `ran` and the exit code are unchanged.
- Fixed: a chained op digests and reads its source table through one open file, so the
  digest it records is that of the table it was built from. The recorded digest term is
  unchanged.
- Fixed: resample-tracks refuses a `target_fps` or `prefilter` that is zero, negative,
  nan or infinite at validation, so a recipe step fails to build and a run writes no
  tracks.
- Changed: pair-posedistance-pca stores the fit's `pose_indices` and `include` blocks in
  `model.joblib` only when they depart from the default layout, and applying a model
  fitted with other keypoints, another order or other distance blocks is refused with
  the param named. `pipeline verify` of a pair-posedistance-pca fit made before this
  release with explicit `pose_indices` or an `include_*` param off reports its
  `model.joblib` keys as different although the numbers are equal; refitting with
  `--overwrite` renews it. Fits on the default layout verify as before.
- Changed: collective-motion-metrics, local-order-metrics and frame-aggregate refuse an
  input whose camera column holds more than one value unless the run partitions by
  camera. The two collective features also refuse an id that appears under two cameras.
  Their docstrings no longer say that `subgroup_col="camera"` works with no change.
- Changed: the documentation of TRex's `track_max_speed` states the default of 40 and that,
  without `cm_per_pixel`, the unit is pixels per second.

### Overlay label colors and columns, and run-reference fields of features

Overlay run ids move in 0.29.0, which takes overlay to `0.2`, and every other run id and
golden keeps its value. The overlay's params break: `labels`, a
`GroundTruthLabelsSource` (`{"kind": "behavior"}` by default, `null` for none), replaces
`label_kind`, and a recipe that sets `label_kind` is refused. A `labels` source of
`behavior`, `remap` or `mask` is refused. The drawn labels enter the run identity, so the
default golden goes from `0.2-f65505be41` to `0.2-26c63038e2`.

- Changed: overlay 0.2 falls back past time, `entity_level` and `prob_`
  columns for the drawn label column, and prefers `syllable`. Labels take their colors
  from a 24-color palette, ranked over every entry of the `color_by` input's run, so a
  label has one color in every video whichever entries are drawn. An individual without
  a label is drawn in gray. `label_maps` also rename pair-level labels, and
  `pair_box_behaviors` match the renamed names.
- Fixed: a feature's or `def:` definition's bare `str` params field (a column name, mode,
  path or free text) is no longer a run-reference site. Cleanup no longer reads a run of
  unknown params as reading every run because of such a field
  (`speed-angvel.segment_col`), `validate` refuses a `{step: ...}` placed in one instead
  of substituting a run id, and the editor catalog's `reference_fields` lists only
  `result` and `labels` fields for features and definitions. Ops keep the `identifier`
  site.

### Per-attempt index rows

No run id and no output moves. `MOSAIC_ROWS_BATCH`, `MOSAIC_AFTER_BATCHES`,
`MOSAIC_ROWS_TASK` and `MOSAIC_VISIBILITY_LIMIT_SECONDS` enter no `Params` field,
payload function or output, and every golden is unchanged. A job without
`MOSAIC_ROWS_BATCH` writes as before, except to an index that has a generation record,
and except for the failure records, the staged tables and the caching CIFS mount below.

Attempt mode (`--rows-batch`, `--after-batch`, `mosaic runs commit` and
`MOSAIC_ROWS_BATCH`) lets jobs on several machines write one dataset. It is experimental
in this release and outside the compatibility promise: its options, run-log events and
files under `.mosaic/rows/` may change in the next release. Its known losses, each
unreported: a commit does not report the entries a killed or cancelled attempt was
computing or never started, nor an entry a rerun skipped as held by the killed attempt
(its claim reads live for 30 minutes); a job whose execution id is the name of a batch
of several jobs commits the batch alone when it ends, and the other jobs' rows are never
applied; and a job after `--after-batch` checks the commit's result and then plans from
plain reads, which on a network mount can return an older index. Before the next step,
compare the committed index with the entries the batch was given.

- Added: `mosaic runs commit --batch NAME` applies the rows of a batch of attempts to the
  indexes they name. `--attempt EXECUTION_ID` (repeatable) names the attempts, in the
  order they apply, and `--expect-tasks N` takes a job array of N tasks by the task of
  each rows file's header and waits until every task has an attempt that ended on its
  own. `--leave-out FILE` (repeatable, with `--batch` alone) records a rows file that a
  finished commit did not apply as left out, and `--accept-current INDEX` takes an index
  that a writer outside the scheme replaced, and puts back the rows that write dropped.
  `mosaic run --rows-batch NAME` runs an attempt in the batch, and `--after-batch NAME`
  (repeatable) makes a run wait for the commit of each named batch and for its machine
  to see the generations it reached.
- Added: the variables. `MOSAIC_ROWS_BATCH` puts a process in attempt mode, so it
  records its index changes in a rows file and applies none. `MOSAIC_ROWS_TASK` numbers
  the task of a job array in the rows file's header, and `SLURM_ARRAY_TASK_ID` is read
  when it is unset. `MOSAIC_AFTER_BATCHES` names, separated by commas, the batches a run
  waits for, and `mosaic pipeline settle` and `input-size` read it too.
  `MOSAIC_VISIBILITY_LIMIT_SECONDS` sets how long a machine waits for a file or a version
  that another machine wrote (1800 by default) before it reports it as not visible.
- Changed: the workers of a conversion, threads or processes, write no index record
  and no variant sidecar. A worker returns the variant's record, and the thread of the
  job writes it, in both modes. The variant sidecar and the index rows are the same as
  before.
- Added: in attempt mode an index appears with its first committed rows, and the rows of
  an attempt wait in `.mosaic/rows/<batch>/<execution_id>.<process>.jsonl` until a commit.
  Each commit to an index writes a write-once record,
  `.mosaic/index-generations/<key>/<N>.json`, that holds the digest of the index before
  and after, and a writer whose base is not the latest generation's result builds again
  over the newer one. An index
  with a record is tracked, and every writer of it commits a generation, shared mode
  included, which records to `.mosaic/rows/direct/<process>.jsonl`. A write on a stale
  base raises `IndexGenerationStale` after the visibility limit instead of dropping
  rows. A commit deletes records older than 14 days, except the latest two, and the
  rows files they all cover.
- Added: refusals, each a reason of a commit or of a run after a batch with a `detail`:
  `rows_not_visible` (some rows file or run-log did not show within the limit, and the
  same command run again continues), `tasks_missing` (the task indexes),
  `batch_committed` (a finished commit was asked for rows it did not apply, which are
  run again under a new batch), `rows_uncommitted` (an attempt's own commit at its end
  failed) and `parent_uncommitted` (a run after a batch whose commit is unfinished,
  failed, given up or not visible, with the case in `detail.state`).
  `mosaic runs commit` exits 65 with the first three, and 0 when the commit finished or
  another commit of the batch holds it. The run after the batch exits 65 with
  `parent_uncommitted`. `rows_uncommitted` is `commit: failed` on the attempt's terminal
  event and a message on standard error, and leaves the attempt's exit code as its
  computation ended.
- Added: a commit reports what it could not apply as `entries_dropped`, with a key
  collision between new entries, a row a killed attempt never recorded, and an entry of
  an attempt whose records name no index (an empty `index`). It ends `finished` with
  failed entries and reads `partial`. A pipeline step after it reads them as its
  parents' failed entries and refuses the shortfall unless it allows partial input. A
  `mosaic run --feature` or `--kind` after `--after-batch` does not refuse: it prints
  the dropped entries in its scope on standard error, one line each, records them in a
  `parents_dropped` event of its run-log, and goes on with its outcome unchanged. Read
  `entries_dropped` (`mosaic runs commit --json`) for all of them. `files_left_out`
  lists the rows files a commit does not apply. A new entry whose key a committed row of
  the same run already holds removes that row and drops both entries, and a row of
  another run stays.
- Added: `mosaic reconcile --apply` and `Dataset.reconcile(apply=True)` raise
  `UncommittedRows` while a rows file of a batch is not committed. It lists the batches
  with their `mosaic runs commit` commands, and the batches whose finished commit left a
  file unapplied as `finished_batches` with their `--leave-out` commands.
- Added: `--accept-current` also takes up a `params.json` of a run or a variant that no
  longer matches its record, as it is, and lists the files under `sidecars`. It never
  overwrites a `params.json` that is present and rebuilds one that is missing from the
  retained records. A feature run's `params.json` and a tracks variant's are merged by
  the commit in attempt mode: the asked scope as a union, the variant's models as a
  union in commit order, every other field from the last record.
- Added: run-log content. The events `rows` and `committed` and the `commit_given_up`
  event of the gate, the fields `rows_batch` and `rows_file` on `started`, `rows_final`
  and `commit` on an attempt's own terminal event, `rowed` on `entry_end`, and
  `entries_dropped` on a commit's terminal event and `files_left_out` on a `committed`
  event. A plain run after a batch writes a `parents_dropped` event. Each commit has its
  own run-log, `mosaic.runlog.derived_execution_id(batch, "commit", 1)`.
  `RunLogSnapshot` folds none of them, a reader that predates them skips them, and
  `runlog.TERMINAL_STATUSES` is unchanged. `batch_commit_state`, `attempt_commit_state`,
  `commit_execution_id` and `record_commit_given_up` read and write them, for the queue
  and the API.
- Added: every producer that writes a row for each entry marks the entry as `rowed`
  once it owes the row, `convert-tracks`, `resample-tracks`, `assign-arenas`,
  `assign-identities` and `convert-labels` included, so a commit reports a marked entry
  whose row a killed attempt lost. An entry the attempt never marked is not reported
  (see the known losses above). Marking an entry `rowed` before the attempt names
  its run raises `RuntimeError` in attempt mode.
- Added: the recorder of an attempt belongs to the context of its job, so two jobs in
  two threads of one process, such as a notebook or the MCP server, record into their
  own rows files.
- Added: errors and warnings `DirectIndexWriteRefused` (an attempt-mode write that
  names no change to record, or one made outside the job's context, as by a pool
  worker), `RowsFileCorrupt`, `IndexFenceUnsupported` (a mount that refuses hard links)
  and `UnprobedMountWarning` (attempt mode on a mount other than NFS, GPFS and a local
  disk, a CIFS share included). An index is written through `write_index_file`, and a
  reader that must see a committed generation through `verified_index_read`.
- Breaking: the failure records of an entry or a step are one write-once file per
  failure, `<record name>.facts/<execution_id>.<n>.json`, and an exclusion is
  `exclusions/<request_id>/<step_id>.<execution_id>.json`, so two machines never rewrite
  one file. The earlier single files are still read and counted. To retry a quarantined
  entry, delete its `.facts` folder, and the `<key>.json` beside it when an earlier
  release wrote one
  ([Failed entries](docs/concepts/pipelines.md#failed-entries-waiting-and-quarantined)).
  This applies in both modes.
- Breaking: a staged table is `.stage-<execution_id>-<uuid>.staged`, and an op removes at
  its start the staged files of its own attempt and of an attempt that has ended or whose
  process is dead, where it removed every staged file of the variant, a running shard's
  included. An attempt that started again is judged by its last start. A conversion
  outside an attempt names its staged tables `.stage-<uuid>.staged`, and the sweep
  removes the files under that name as before.
- Breaking: every write under the index lock on a Linux CIFS mount whose `actimeo` or
  `closetimeo` is above 0, or whose `actimeo` is not set, raises `IndexLockUnsupported`
  naming the remount with `actimeo=0,closetimeo=0` (`actimeo=0` where the mount shows no
  `closetimeo`), where `index_lock` warned. That is an index write and the writes of the
  manifest, of saved selections and of definitions, a pipeline submission, a driver
  takeover, the params of `select-frames` and an arena layout file. A refusal creates
  nothing, and reads and dry runs are not refused. A process in attempt mode, the commit
  and `--accept-current` are not refused, since the fence checks what it reads by
  digest, except an attempt-mode job that updates the manifest (`convert-labels` or a
  write that divides a recording), which refuses before it converts a file or records
  a row. The fence and the verified readers retry an open that fails with `EINVAL`
  within the visibility limit, as they retry an absent file.
- Added: `MOSAIC_ALLOW_CACHING_MOUNT=1` in the environment of a process lets those
  writes go ahead on a caching CIFS mount. Each mount then warns once per process with
  `CachingMountWarning`, which names the mount, its options and the risk. Set it only
  where one machine alone writes the dataset, never for jobs on several machines. Any
  other value refuses, the variable is read per process, and a dataset stores nothing
  about it.
- Breaking: an index with a generation record stops every commit when a writer outside
  the scheme replaces it, such as an earlier release or an edit by hand, until
  `mosaic runs commit -m dataset.yaml --accept-current INDEX`. Do not mix releases among
  the writers of one dataset on several machines.

### Individual series across a recording

No identifier moves for the series field. A run at its default, `series: "entry"`, keeps
its run id, its outputs and every golden. The run ids that move for
`method: motionmapper` are in the section below. One import path moves, as a breaking
change.

- Breaking: `series_columns` and `iter_series` moved from
  `mosaic.behavior.feature_library.helpers` to `mosaic.core.individuals`, the one
  definition of the series key that `core` and the features now share. A feature
  definition (`def:`) or script imports them from `mosaic.core.individuals`, and
  `helpers` no longer exports them. The change is one line:
  `from mosaic.core.individuals import iter_series, series_columns`.
- Added: `arhmm` and `individual-wavelet` take `series: "entry" | "recording"`,
  `"entry"` by default. `"recording"` reads each individual's rows across the sequences
  of a recording part, the stretch between breaks of a continuous group, and a result
  then no longer depends on where the recording was cut. The field enters the run id
  only when it is `"recording"`. A divided entry run under `"entry"` prints a note that
  its result depends on the cut.
- Added: under `"recording"` an `arhmm` run is a maximal stretch of consecutive rows
  with finite model inputs. A missing frame, a non-finite input and a part's end each
  end one, the run does not fill a value in, and a run of `n_lags` rows or fewer stays
  without a state. The wavelet reads each individual on the frame axis of the part, and
  a coefficient whose support covers a frame the individual lacks is NaN. A run reads
  the sequences its windows and runs cover, those outside its scope included. An entry
  whose needed sequence the upstream run was asked for and lacks fails with an
  `entry_error`, and the run ends `partial`.
- Added: a run under `"recording"` refuses five causes and names each: sequences sharing
  or restarting frame numbers, sequences with different sample steps, a table without
  `frame`, `overlap_frames`, and an upstream run with an unreadable `params.json` that
  lacks a sequence of a divided recording the step reads. `mosaic pipeline validate`
  reports `overlap_frames` on such a step at `run.overlap_frames`.
- Added: the neighbors cell of a run under `"recording"` records the sequences each
  entry read, their cells and what ended each side. A cached entry recomputes when one
  changes, when a sequence is added, when a break is filled, or when an upstream run's
  scope widens past an edge the entry recorded, whether or not the upstream has the
  sequence yet. `mosaic status`, `mosaic pipeline plan` and `Pipeline.run` report it
  stale. An `overlap_frames` run gains the same drift detection for its neighbors.
- Added: `fit_scope.json` of a `"recording"` fit records each training entry's recording
  `part`, and a fit whose entry moves to another part is fitted again. The key is absent
  for every other run, and every existing `fit_scope.json` stays as it was. The `arhmm`
  model bundle of a `"recording"` fit has `excluded`, the rows left out by reason. The
  fit prints the same counts, and each applied entry prints how many of its rows lack a
  state.
- Added: `ReadsSeriesContext`, `SeriesContext` and `SeriesWindow` are exported from
  `mosaic.core.pipeline.types`, for a feature that reads series across a recording, and
  `InputStream.parts` names the recording part of each entry a fit reads.
  `mosaic pipeline verify` refits a `"recording"` fit and decodes every stored entry
  again through the walk the run used.

### A motionmapper wavelet that reads eight scales and no further

Run ids move for `method: motionmapper` only. The ids of `individual-wavelet`
and `pair-wavelet` under `method: pywt`, and every other feature's, keep their
values.

- `individual-wavelet` and `pair-wavelet` under `method: motionmapper` now
  convolve each series with the sampled Morlet kernel cut at eight scales,
  instead of multiplying the padded series' spectrum by the continuous Fourier
  response. The old response, sampled up to the Nyquist frequency, left a tail
  across the whole transform for a band near Nyquist, so a row of such a band
  depended on distant samples and on the length of the series. A row now reads
  at most `ceil(8 s fps)` samples to each side, `s` being the largest scale of
  the band.
- Output moves only where the old transform was not local: a band near Nyquist
  (at 30 frames per second, an `f_max` from about 8 Hz up, which moves a value
  by about 3e-4 at 8 Hz and by more than 1 at 14 Hz), and a series shorter than
  the longest reach, where the old transform wrapped the kernel around its
  padded series. A band far from Nyquist on a longer series changes only by the
  rounding of the transform, about 1e-11 in the log amplitude for the default
  band.
- The run id of a `method: motionmapper` run takes the term
  `kernel: "sampled"`. `mosaic reconcile` reports a run written before this
  change as one whose recorded recipe no longer reproduces its identifier, and
  the next run computes it again under its new id.
  `method: pywt` runs, and the `edge` and `log_floor` semantics, do not change.

### Keyed join of feature results

No identifier moves. A step that does not declare `join` hashes, merges and writes as it
did, and every existing run id, recipe digest, output and golden keeps its value.

- Added: a step of several inputs declares how its later inputs merge onto input 0 with
  `run.join` in a recipe, or `join=InputJoin(...)` in `run_feature` and
  `Dataset.run_feature` (`InputJoin` is exported from `mosaic.core.pipeline`).
  `missing` (`"keep"` by default, or `"refuse"`) sets the fate of a row of input 0 that
  a later input does not cover. `extra` (`"refuse"` by default, or `"drop"`) sets the
  fate of a row of a later input that matches none. The merge keeps input 0's row order
  and row count and refuses a later input that repeats a key. It makes a later input's
  integer and boolean columns nullable, and runs before the step's frame and time
  filters.
- Added: a declared step runs the entries of input 0. An entry without an output of a
  later input fails alone as `JoinedInputMissing`. An entry whose rows break the
  declaration fails alone as `JoinRefused`. Both subclass `EntryRowsMissing`, each is an
  `entry_error`, and the run ends `partial`.
- Added: validation reports `join` at `run.join` on a step of one input, a stacking
  feature, a frame-only join, and a step whose declared columns make a position widen
  individual rows onto pair rows. `run_feature` raises `ValueError` for the first three.
  A widening position fails each entry as `JoinRefused` instead.
- Added: a declared run's identifier includes `_join`, and `params.json` records `_join`
  for every run, `null` when unset. `mosaic reconcile`, the drift check and the
  inventory (`ArtifactDetailWire.join`) read it back. A run without it reads as
  undeclared.
- Added: the run-log events `rows_unmatched` (an entry and input position where a merge
  dropped rows) and `entries_unmatched` (entries that the inputs' intersection left out
  of a run with a scope). `mosaic status`, `mosaic run` and the status wires report
  `entries_rows_unmatched` and `entries_unmatched`. A declared `extra: "drop"` records
  its dropped rows as `rows_unmatched` too. An undeclared merge still drops rows and
  entries without marking the run `partial`, and a step that must keep them declares
  `join`.
- Added: validation cautions at `inputs` where a param names a column of two inputs. The
  caution says which input the step reads. A later input's column is numbered
  `<column>__<position>`.

### Apply-only GPU runs on the inference lane, and the kpms license in the features reference

No identifier moves: no feature, op or converter version changes, and no run id moves.

- A global feature that can run on a GPU now declares `fitted_model_fields`, the params
  fields that name a fitted model for it to apply: `model` for kpms, vame,
  lightning-action, the three global identity models, multi-head-classifier,
  sequence-classifier, and xgboost and global-kmeans on `device="cuda"`, and `model` or
  `model_dir` for feral. A run that sets one, by a
  model or by a step reference to the fit step, fits nothing and is now offered to
  `gpu-infer` instead of `gpu-train`, both in the plan and through `lane_for_step` at
  submit. A fit stays on `gpu-train`, as does a feral run that applies a model cached in
  its run root with neither field set.
- The same declaration decides whether a fitter step fits when planned and which steps
  an applied fit (`applies_request_id`) locks, so a feral step given only `model_dir`
  counts as applying a model there as well.
- `docs/reference/features.md` states a feature's license restriction under its
  heading, so kpms now carries its non-commercial notice there.

### Republish for every tracker, and one keypoint index rule

Run ids move for the keypoint features: heading moves to 0.2, kpms to 0.3,
keypoint-kinematics to 0.3, pose-egocentric to 0.2, pair-world to 0.4, pair-keypoints to
0.4, body-length to 0.2 and hidra to 0.5. No tracker run id or tracks variant moves.

- `mosaic track sleap|litpose|ultralytics --republish` (and `mosaic run --kind <tracker>
  --republish`) rebuilds each entry's tracks table from the output a finished run kept,
  without running the tracker. SLEAP exports a missing analysis file again from the kept
  `.slp` and never predicts. An Ultralytics republish needs no Ultralytics environment.
  The variant keeps the tool release it recorded when it was tracked.
- A republish now refuses an entry whose recorded tracker output is gone, as well as a
  swept entry. The entry is recorded as failed and the tracker is not run. This includes
  a TRex republish whose `.results` file is gone.
- A republish's closing line now reads `republished run_id=... (N/M sequences)` and
  counts the tables it published. Before, it printed 0 of M. Its error and stderr
  messages now say whether to republish again or to run without `--republish`.
- A keypoint index is now the number in the keypoint's column name in every feature that
  takes one: 3 is `poseX3`/`poseY3` on a table numbered from 1 or missing a keypoint, as
  on one numbered from 0, and `keypoint_names` lists names by that number (its length is
  one past the highest keypoint number). An index whose columns the table lacks now
  refuses, naming the missing columns and the keypoints the table carries, where heading
  and kpms used to read another keypoint by position. heading moves to 0.2, kpms to 0.3,
  keypoint-kinematics to 0.3, pose-egocentric to 0.2 (`ego_x{k}` now carries the column
  number), pair-world to 0.4, pair-keypoints to 0.4 and body-length to 0.2.
- heading with its default `front_idx=0` and `rear_idx=1` now refuses a table numbered
  from 1 instead of reading its first two keypoints.
- egocentric-crop and interaction-crop-pipeline now refuse when the table has keypoints
  but lacks a `heading_points` pair the heading reads, instead of writing every crop
  unrotated without warning. Only a table with no keypoint columns is still cropped
  unrotated.
- hidra (0.5) keys `keypoint_map` by the name at each selected keypoint's column number,
  so `pose_indices=[2, 4]` sends kp2 and kp4 rather than kp0 and kp1, and refuses a
  `keypoint_names` list that ends before a selected number.
- kpms reads only keypoints with both an x and a y column, so a lone `poseX` column is
  skipped instead of failing with a `KeyError`.

### Reused Ultralytics identities, guarded tracker settings, SLEAP retrains, empty pose conversions, and a typed package

No existing identifier moves: no feature, op or converter version changes, and every
existing run id and tracks variant keeps its value.

- A reused Ultralytics entry now records the identity count the runner reported. If that
  report is gone, it counts the distinct `track_id` values in the predictions. If the
  predictions can't be read, it keeps the count the run's row already records. Before,
  it recorded 0 when the run did not convert to tracks or the conversion failed. The
  keypoint count now comes from the probed model, so a reuse no longer reads the whole
  predictions table.
- Changed: the TREx `convert_extra_settings` and `track_extra_settings`, the SLEAP
  `sleap_extra_settings` and the Lightning Pose inference `litpose_overrides` now refuse,
  when the params are built, any key that replaces the input, output or model mosaic
  sets, or that names a file or directory the tool reads. One `ValueError` names every
  refused key and says why. TREx tuning keys that mosaic also sets from a typed field can
  still be overridden. `sleap_extra_settings` also refuses `device` and `batch_size`.
- The Lightning Pose training overrides now apply their checks to keys written with a
  Hydra `+`, `++` or `~` mark as well. So `+training.num_workers` or
  `++training.max_epochs` is refused like the bare key.
- `train-sleap` with `overwrite=True` keeps the earlier model and its index row when the
  retrain is refused before training starts, for example on a missing stock backbone
  checkpoint or a SLEAP install that cannot be found.
- `train_sleap` returns the model directory that its own run wrote, so a run root that
  still holds an earlier attempt's model no longer registers that earlier checkpoint
  when sleap-nn writes `model-1` beside it.
- An idle timeout after SLEAP training ends, at the last epoch or by early stopping,
  raises `SleapEvaluationIdleTimeoutExpired`. Its message names sleap-nn's evaluation
  after training and `idle_timeout`. The `train-sleap` `idle_timeout` description says
  the window must cover that silent pass.
- Changed: the seven pose-training converters (`convert_cvat_points`,
  `convert_cvat_points_polo`, `convert_coco_keypoints`, `convert_coco_points`,
  `convert_lightning_pose`, `convert_coco_localizer`, `convert_cvat_localizer`) now
  raise `ValueError` and write nothing when no annotated image is found under
  `images_dir`, when no Lightning Pose frame record has a CSV row, or when no image
  yields a label or a positive patch. Before, they printed a warning and returned as if
  the conversion had worked. The message names the annotation file, `images_dir`, the
  counts and the first images not found. When a `class_names` filter excluded every
  point, it also lists the classes asked for and the classes in the export.
  `repad_yolo_pose` raises the same way.
- mosaic now ships a `py.typed` marker and declares the `Typing :: Typed` classifier, so
  type checkers check consumers against mosaic's declared interface; `MediaIndexScope`
  (`mosaic.core.dataset`), `LINKED_KINDS` (`mosaic.core.manifest`) and
  `attempt_liveness` (`mosaic.core.pipeline.graph.liveness`) stay public there.

### Catalog searches by some words, stale tag selections, step progress, offline identity checkpoints, and retirement keepers per tracks variant

No existing identifier moves: no feature, op or converter version changes, and every
existing run id and tracks variant keeps its value. A retirement keeper without a tracks
run id or a tag revision dumps as before, so the run id of an existing retirement does not
move.

- `mosaic agent install --mcp` and `--desktop` now refuse a `--dataset` that is neither a
  dataset manifest nor a directory holding one, naming the path and writing nothing.
- When no step type has every word of a query, `describe_step_types` and `mosaic
  features list --query` now list the ones that have some, most matched words first.
  `unmatched_words` (or a note on stderr) names the words that nothing has. The hint to
  write a feature definition now appears only when no word matches, and it names the
  words.
- Changed: a tag selection (`--tag`, `sequence_tags` in `--scope`/`--step-scope`, the MCP
  `sequence_tags`) that reaches an entry the dataset no longer holds is now refused. The
  message names those entries and says to run `mosaic sequence-tags import` again.
- A pipeline step served from the cache now reports its covered entries as its progress
  (N of N, fraction 1.0), not 0 of 0.
- The `get_request_status` text summary names a running step's phase, for example
  `xgboost running (fit phase)`, so a long fit no longer reads as stalled at 0.
- `convert-points` reports the images it converts and `prepare-training-data` reports the
  frames it writes as run progress. `convert_cvat_points_polo` takes an
  `on_progress(done, total)` callback.
- `describe_step_types` takes a `lane` filter (for example `gpu-train` or
  `feature-compute`).
- Changed: step type details (`describe_step_types`, `mosaic features describe --json`,
  `mosaic pipeline catalog <name> --json`) now leave out `passthrough`,
  `payload_families`, `unavailable` and `license_note`, and each param row's `required`,
  `constructed`, `constraints` and `reference`, when they are false, empty or null. A
  missing key reads as that value.
- The summaries of `extract-templates` and `extract-labeled-templates` say that the step
  writes only the sampled rows.
- The plan caution for a dataset with no converted tracks names how many raw tracks
  files the scan found.
- `mosaic agent guide` lists the datasets one level below the working directory when the
  directory is inside none.
- The agent guide explains how to read it in parts, which runs a retirement keeps by
  default and how to reclaim them (`--keep-newest 0 --min-age-hours 0`), and how to set
  xgboost's `n_jobs` on a shared host.
- `JobContext.report_progress(done, total)` records progress from an op's own loop and
  declares the total again when it changes.
- `ClassifierIdentityNetwork.from_checkpoint`, and with it the identity-model apply
  step, now loads a checkpoint fitted with `freeze_backbone=False` without downloading
  pretrained weights and without contacting the Hugging Face Hub, provided timm
  registers the backbone (a bare tag such as `resnet18`, or a `timm/` Hub id such as
  `timm/convnext_tiny.fb_in1k`). An identity-classifier checkpoint now records its
  backbone's timm architecture, `pretrained_cfg` and Hub `model_args`. An unfrozen
  checkpoint of a Hub-only backbone such as `BVRA/MegaDescriptor-L-384` therefore loads
  with no Hub access. The checkpoint format version is unchanged, and older checkpoints
  load as before. A checkpoint fitted under timm older than 1.0.31, a frozen checkpoint
  and an embedding network still fetch from the Hub.
- When an identity backbone fails to download or to read the Hugging Face cache (for
  example, a cache on an NFS home that refuses file locks), the `OSError` now names the
  cache directory and says to set `HF_HOME` to a local disk.
- `mosaic pipeline retire` takes `--tracks-run-id`, so a keeper over an entry with two
  tracks variants plans against the variant you name instead of keeping every run of its
  storages (`keeper_unresolved`). `RetirementKeeper` gains an optional `tracks_run_id`.
- A retirement keeper selected with `--tag` is planned at the tag revision that the
  selection resolved. `RetirementKeeper.tag_revision` is optional, and the retirement
  fingerprint includes it when it is set.
- A reviewed plan fingerprint stays valid when another request finishes a step the plan
  shares, such as another run of a parallel sweep. A partial run of the plan's own
  steps, a new tracks entry, or a step whose run id or entries change still returns
  `conflict`. A run the plan reuses that is removed after the review leaves the
  fingerprint unchanged, and the submission then computes that step again.
- A cleanup or retirement that hits an OS error while finishing an interrupted removal
  records that run as one lost entry (`entry_error`, `failed`) and goes on with the
  other approved runs, instead of failing the whole attempt.

### NWB track files, multi-input entries with an empty input, media scans in worker processes, and recipe preflight

No existing identifier moves: no feature, op or converter version changes, and every
existing run id and tracks variant keeps its value.

- Added: `nwb_pose` (`0.1`) and `nwb_position` (`0.1`) convert Neurodata Without Borders
  files: ndx-pose `PoseEstimation` containers to `mosaic_v1` pixels, one id per container
  named in `track_name`, and `SpatialSeries` under `Position` or `BehavioralTimeSeries`
  to `mosaic_cm_v1` centimeters, with `series_pattern` for a container of several series
  and `unit` for a file that states its unit wrongly. Time comes from the file. They need
  the new `nwb` extra (`pip install "mosaic-behavior[nwb]"`).
- The `keypoints` and `aliases` param descriptions of `sleap_slp` now name a keypoint in
  the file instead of a skeleton node (descriptions only; no variant moves).
- Changed: a multi-input feature run now fails an entry in which any input holds no rows
  while another input loaded rows, as an `entry_error` (`InputRowsMissing`). Such an
  entry used to be written without that input's columns. `load_values` skips such an
  entry with a note on standard error. Outputs that earlier runs wrote without those
  columns stay cached until they are overwritten.
- A cancel that arrives while a feature run waits for a free worker or for memory now
  stops the run before it dispatches another entry.
- A process worker that binds its dataset (interaction and egocentric crops, FERAL) no
  longer creates missing dataset root directories.
- Changed: a media file source now indexes every file it lists, whatever its suffix
  (`.mkv`, `.mov`, `.h264`). A listed file that a rule skips (a resource fork, a
  tracker's generated file, a media variant, a file inside an imgstore) is reported as a
  `listed_file_skipped` finding.
- Changed: a media scan, `index_media` and `write_media_index` probe videos in worker
  processes, one per physical core (at most 32, and no more than there are files to
  probe), instead of four threads. A rescan reuses the measurement of a file whose
  resolved path, size and mtime are unchanged and probes only new or changed files.
  `--reassign` and `mosaic reprobe-media` probe every file again. A Python script that
  scans media should put the call under `if __name__ == "__main__":`. Without the guard
  the scan warns and probes inline, and the worker processes run the script's code above
  the scan call again.
- The `coverage_shortfall` refusal now counts only the step's own target: `covered` plus
  the missing entries equals the target, an entry two parents lack is listed once, and a
  status parent that lost entries outside the target is reported as "parent X is
  incomplete".
- A recipe whose tracks readers each name their variant with a `tracks` reference, or
  that reads no tracks (trackers, converters), now plans, submits and runs over entries
  that hold tracks of two schema families. A feature step that reads tracks without a
  reference is still refused with `schema_family_mismatch`, and the message now names
  both fixes: `tracks_run_id` (`--tracks-run-id`) and a `tracks` reference. A step whose
  own variant holds two families is refused by name.
- A recipe now marks a `resample-tracks`, `assign-arenas` or `assign-identities` step
  complete-but-drifted when its source tables were written again under an unchanged
  composition, and a recipe run writes the affected tables again. `assign-arenas` also
  catches a moved first frame. The plan digests each source table once per process.
  `resample-tracks` and `assign-arenas` variants written by an earlier release are
  compared only after their next overwrite.

### SLEAP packages, DeepLabCut and Lightning Pose label files, and an empty first DeepLabCut frame

The `deeplabcut` track converter moves to `0.4`, so its tracks variant identities move.
No other identifier or name on disk moves.

- `sleap_slp` and `sleap_slp_events` read a SLEAP package (`.pkg.slp`) as the `.slp` it
  packages, and name its entry by its stem less `.pkg`; `LabelConverter.sequence_from_stem`
  names a labels file's sequence. A file of several videos is refused with their names.
- Added: `read_deeplabcut_labels` in `mosaic.core.annotations.readers` reads DeepLabCut
  `CollectedData_<scorer>.csv`/`.h5` and Lightning Pose `CollectedData.csv` hand-label
  files (single- and multi-animal, older one-column and newer three-column image paths)
  into an annotation set. Save it with `widen` and `write_keypoint_set_revision`, then
  train it through `prepare-training-data`. A multi-animal file's unique bodyparts are
  refused unless `drop_unique_bodyparts=True`.
- Changed: the `deeplabcut` track converter moves to `0.4`, so its tracks variant
  identities move. A file whose first frame has no detection now keeps that frame as
  frame 0, where `0.3` dropped it and numbered every later frame one too low.
- Changed: a DeepLabCut or Lightning Pose CSV whose rows differ in length (for example a
  hand-edited header) is refused with the file named, instead of a bare pandas tokenizer
  error.

### Wavelet clamp warning

Log only. No output, param, feature version or run id moves.

- `individual-wavelet` and `pair-wavelet` log one `[name]` warning when at least 99 % of
  the finite coefficients of an input column, across its frequencies, sit at
  `log_floor`. The warning names the column with its counts, such as `36,999 of 37,000
  finite coefficients`, and says that lowering `log_floor` restores a column whose
  values are small and that a column that does not vary carries nothing at any floor. A
  column with no finite coefficient is not named.

### Speed-angvel series boundaries

No identifier moves. A step with `segment_col` and `max_step_s` unset hashes as it did,
`speed-angvel` stays at `0.3`, and every existing run id, output and golden keeps its
value.

- `speed-angvel` gains `segment_col` and `max_step_s` (seconds, above 0). A new series
  starts at every row of an individual whose `segment_col` value differs from the
  individual's previous row, and at a row more than `max_step_s` seconds after it. Speed,
  `vx`, `vy`, `angvel`, the `step_size` columns and `speed_smooth` are computed within a
  series: the first row of a series has NaN, a step of several rows does not reach back
  into an earlier series, and smoothing does not read across a series' start. A step's
  value lands on the later row, as before.
- A table of tracks from two cameras with a `cam_id` column, rows of one `id`
  interleaved, takes `segment_col: cam_id`. A switch of camera then has no speed, and an
  id that alternates between the cameras has no step. `segment_col` joins `requires`, so
  a step whose input declares its columns without the named one is refused at plan time.

### A conversion step whose sources changed is planned again

No identifier moves. A conversion's run id stays params-only.

- Fixed: a `convert-tracks` step of a recipe read complete from the presence of its
  entries and source files alone, so after a rescan that recorded a companion file that
  appeared, vanished or changed, or an edit of the source file itself, `run_pipeline`
  served the stale table from cache (`convert cached`). The plan now marks a held entry
  that a raw row of the step's format names as missing when the composition its row
  recorded differs from the raw source's now, by the rule `convert_all_tracks` already
  skips on, and the run converts it again. A row that records no composition stays
  converted.

### POSIX record locks for the index and dataset locks

Every run id, feature version, variant id and golden keeps its value, and no output's
bytes change.

- Index locks and the dataset lock are POSIX record locks (`fcntl`) over the whole lock
  file, in place of `flock`. Writers on different hosts are serialized on a filesystem
  whose locks span hosts. Writers on 20 hosts of one GPFS volume lost no rows in a test.
  The lock files keep their names and stay empty.
- **On NFS, concurrent writers on several machines are still not safe.** A machine can
  read an index that another machine replaced as the older version, and write it back
  without that machine's rows, with no error. The lock excludes the machines and does
  not prevent this. Write such a dataset from one machine at a time.
- **Upgrade every process that writes a dataset before running them at once.** On a
  local disk and on GPFS, an older release's `flock` and this release's record lock do
  not exclude each other, and a writer of each can lose the other's rows. On NFS they do
  exclude each other.
- A record lock belongs to the process. Closing any handle on a lock file drops the
  process's lock, so code in a process that writes through mosaic, such as a notebook,
  must not open one. Threads of one process exclude each other through an in-process
  lock, and a forked child holds nothing and takes each lock afresh. A study copy and
  the pose-training data copy skip the lock files, and a study copy also leaves the
  dataset lock's holder records behind.
- A lock that fails with `EIO` or another unexpected errno for 1 s raises
  `IndexLockUnsupported`, naming the mount, the errno and how long the attempts took,
  where it polled for the whole timeout before.

### Calibrated classifier probabilities and an edge param on the motionmapper wavelet

Every existing run id and golden keeps its value.

- New feature `calibrate-probabilities` (0.1) fits a Platt (default) or isotonic map per
  class on the out-of-fold `prob_<class>` of a classifier or ensemble fitted with
  `cv_folds`, and calibrates each row with maps fitted on the other folds. It copies the
  input fold table, so `tune-threshold`, `smooth-probabilities` and
  `probability-ensemble` take its output, and it reports the Brier score before and after
  in `calibration_report.json`. The feature count is 74.
- `individual-wavelet` and `pair-wavelet` take `edge: zero | reflect`, which sets how
  `method: motionmapper` pads each series at its two ends. `zero`, the default, is the
  current linear convolution and keeps every run id, because `edge` stays out of identity
  while it is `zero`. `reflect` mirrors the series about its end samples and changes only
  rows within eight scales of an end. `edge: reflect` is refused under `method: pywt`.

### One reuse rule for trained models and prepared data, and decimal byte sizes

Every run id and golden keeps its value.

- convert-points reuses a conversion only when its index row is finished and its
  `data.yaml` is on disk, so a run that died before recording its row is rebuilt instead
  of returning a run id nothing resolves. The reuse check for trained models, prepared
  data and both inventories now shares one rule in `core/pipeline/models.py`.
- Memory, cleanup and worker-memory messages print sizes in decimal units through
  `format_size`, so one GB label no longer means two sizes. The CalMS21 template notebook
  spells behavior in American English, and the shiners notebook gives its download as
  about 1.1 GB.

### Declared converter schemas, one CalMS21 parse, worker options on convert-tracks and blank aggregate rows

`individual-aggregate` and `frame-aggregate` move to `0.4`, so their run ids move. Every
other run id and golden keeps its value.

- A track converter must declare an `output_schema` that names a registered track
  schema: `register_track_converter` raises a `ValueError` otherwise, and
  `TrackingRoot.output_schema` has no default. Previously a producer that forgot it was
  recorded under the legacy centimeter schema `trex_v1`.
- A CalMS21 file is parsed once per conversion: the track converter keeps the parsed
  contents only while it converts that file, so a long-lived process holds no parsed file
  after the conversion, and a `calms21_json` label converter is registered beside
  `calms21_npy`.
- `mosaic convert-tracks` takes `--workers`, `--parallel-mode`,
  `--min-free-memory-fraction` and `--admission-margin`, and `mosaic run --kind` hands
  them to an op that converts entries at once and refuses them for any other op.
- `individual-aggregate` and `frame-aggregate` (both 0.4) write blank rows for an entry
  whose `filter_expr` keeps no row: one per individual, or per frame that had rows before
  the filter, with 0 for `sum`, `count` and `duration` and NaN for every other
  aggregation, so `load_run_matrix` reads the run. A subset that keeps no row of the
  whole entry also writes blank rows. **Run ids of both features move.**
- Add a conformance check that refuses a column family declared in a feature's
  `requires` or in a `when_present`, where the plan reads it as absent.

### Sequence-fit memory from labeled rows, recurrent heads past cuDNN's limit, empty frame exclusions and the `extract_frames` parameter model

`extract-labeled-templates` moves to `0.8`, so its run id moves, and so does the run id
of every classifier built on a templates run. Every other run id and golden keeps its
value. `mosaic.tracking.extract_frames` takes a parameter model in place of keyword
arguments.

- Fitting a sequence-classifier no longer remaps its training labels to class indices one
  frame at a time. One vectorized lookup per run does it, and the classes are found once.
  Run ids and outputs are unchanged.
- extract-labeled-templates names the cause when it draws no template: its refusal now
  carries the feature prefix and the counts of entries streamed, entries with a label
  file, and labeled rows by class.
- Training a recurrent head (`gru`) of `sequence-classifier` or `multi-head-classifier` on
  CUDA with crops over 65,535 frames now runs those steps without cuDNN instead of failing
  with `CUDNN_STATUS_NOT_SUPPORTED`.
- `extract-labeled-templates` moves 0.7 to 0.8: `template_provenance.parquet` gains
  `labeled_rows`, the rows each entry's labels cover summed over its series. **Its run id
  moves, and so does the run id of every `sequence-classifier`, `multi-head-classifier`,
  `xgboost` and `lightning-action` run built on an older templates run.**
  `sequence-classifier` and `multi-head-classifier` now estimate a fit's memory from
  `labeled_rows` and refuse it before they keep a run, with named `columns` before the
  stream is read. Templates from an older run keep the check after the runs are held.
- `extract_frames` and the `extract-frames` and `select-frames` ops drop an `exclude` item
  that names no frames, so an entry mapped to an empty list names the same run as one left
  out, and an `exclude` of only empty items reads as unset.
- `HASH_EXCLUDE` marks throughput settings only. A field whose term the op adds to the
  run's name itself (the `revision`, `frames`, `exclude` and `exclude_spacing` of
  extract-frames, the `media` of the tracker ops and the `base_config` of train-litpose) is
  now `IDENTITY_TERM` and publishes `x-mosaic-identity-term` in its params schema in place
  of `x-mosaic-hash-exclude`. Run identifiers are unchanged.
- Breaking: `mosaic.tracking.extract_frames` now takes
  `extract_frames(ds, params, scope=None, *, overwrite=False, execution_id=None, owner="", track=True, progress_callback=None, cancel_token=None)`,
  where `params` is an `ExtractFramesParams` (now exported from
  `mosaic.tracking.frame_extraction`). The loose keyword arguments (`n_frames`, `method`,
  `exclude`, `revision`, the k-means and parallelism settings) are removed, and a `list`
  extraction passes `ExtractFramesParams(method="list", frames=(EntryFrames(...), ...))` in
  place of the entry-to-indices mapping. Replace
  `extract_frames(ds, n_frames=20, method="kmeans")` with
  `extract_frames(ds, ExtractFramesParams(n_frames=20, method="kmeans"))`.

### Track spaces for result-only definitions and pixel readers, pair boxes in the overlay

Two identifiers move. `resample-tracks` variants are named `resample-tracks.0.4-<digest>`
and overlay run ids move to `0.2`. Every other run id and golden keeps its value.

- A definition (or feature) whose `Inputs` take no tracks and that declares no
  `track_spaces` is now listed under every track space, so
  `mosaic features list --track-space world_m` and
  `describe_step_types(track_space="world_m")` include it.
- `resample-tracks` is version `0.4`. Its variants are named
  `resample-tracks.0.4-<digest>`, and a variant resampled under `0.3` is not reused.
  With `prefilter` set, a table with a Z column (a `mosaic_world_v1` table) measures
  displacement in 3D, so a vertical jump is rejected. A table without Z is unchanged.
  `assign-arenas` and `tracks_to_yolo_pose` refuse a `mosaic_cm_v1`, `trex_v1` or
  `mosaic_world_v1` table per entry, naming the schema and the space.
  `require_pixel_positions` moved to `mosaic.core.pipeline.track_space`.
- Changed: `overlay` 0.2 draws union boxes from a pair-level result: a result at pair
  level placed before `"tracks"` in its inputs is widened with the tracks, `n_ids` and
  `n_frames` count the tracks it draws, and an overlay with no tracks input draws the
  tracks variant its results read. Overlay run ids move to 0.2.

### Refits keep no stale run table, complex columns, blind tracks inputs and `reached_by` through feature inputs

No identifier moves.

- Fixed: a refit that does not write or rewrite every table its feature declares in
  `run_tables` now fails with `RunTablesMissing` and removes the earlier fit's declared
  tables, so `load_run_table`, `mosaic preview --table` and `pipeline verify` no longer
  serve a stale table.
- Fixed: a feature output with a complex-dtype column now fails its entry with an error
  that names the feature, the entry, the column and its dtype and says to write the real
  and imaginary parts as two columns, in place of a bare pyarrow conversion error.
- Fixed: a run reading tracks beside a feature input whose upstream recorded no tracks
  composition now warns that the upstream half of its tracks cell cannot be checked,
  naming each blind input.
- `reached_by` follows the feature inputs each run pins under `_inputs`, for every root.
  A run built on the output of a reached run is listed once, after the direct rows, with
  the verdict of its most changed upstream. The delete set now removes such a run when
  its upstream moved, and the promotion check counts it and says so.

### Multi-head-classifier and head selectors

No identifier moves. A step with `head`, `head_category` and `blend` unset hashes as it
did, and every existing run id, feature version and golden keeps its value.
`tune-threshold` and `probability-ensemble` stay at `0.2`.

- `multi-head-classifier` (`0.1`, `[deep-learning]`, GPU worker) trains one network on
  `multi_label_v1` labels with an output for each behavior, and counts a frame in the
  loss for the outputs that score it. It takes the networks, `cv_folds` and the training
  settings of `sequence-classifier`, and adds `category`, `category_separator`,
  `category_column`, `category_embedding`, `heads` (`per_category` or `shared`) and
  `class_weight`. Its `head` is the network.
- Its output has `prob_<behavior>` for each behavior and a `category` column. On a
  table of pairs it also has one self row for each frame and focal individual (`id2` and
  `perspective` of `-1`) with the mean of the individual's self behaviors over its pair
  rows. A row's other behaviors are NaN. `evaluate-labels` with `perspective` unset
  refuses such a table, and a head selector picks the rows to read.
- Its `cv_folds.parquet` lists `group`, `sequence`, `fold`, `category`, `n_rows` and,
  for each behavior, `positive_<name>` and `scored_<name>`. The same train entries,
  `cv_seed` and `cv_group_by` give each entry the fold that `sequence-classifier` and
  `xgboost` give it. The model file is `multi_head_classifier_model.joblib`.
- `head` and `head_category` are new fields of `tune-threshold` and
  `probability-ensemble`. `head` reads one behavior's `prob_<head>` column as a binary
  problem (`default_class` 0), `head_category` limits the step to one category's rows
  (in `tune-threshold`, by the input's fold table), and a `decision_threshold` naming a
  `tune-threshold` step is refused when that step tuned another `head` or
  `head_category`. `smooth-probabilities` refuses thresholds tuned on a head. Both steps
  declare `requires` for `prob_<head>` and, under `head_category`, `category`, and keep
  `category` from their input.
- `probability-ensemble` gains `blend`, `classes` by default. `blend: "behaviors"`
  blends multi-head runs, or blends of them, behavior by behavior, and omits
  `predicted_label`. `default_class` is optional in the step's JSON schema and still
  required under `blend: "classes"`, which refuses a missing one when params are built.
  Under `head` or `blend: "behaviors"` the step refuses members that differ on having a
  `category` column. It also refuses fold tables that disagree on it. `predicted_label`
  moves from the columns the step always adds to the columns it adds under
  `blend: "classes"`, the default. A recipe without `blend` still has it.
- `Conditional` of `Provides` gains `when_equals`, the value its `when_param` must equal
  instead of being set, and a `when_equals` without a `when_param` is refused. The
  editor's `ConditionalColumns` and `ColumnProvider` gain `when_equals` beside
  `when_param`, an additive field, and the provider phrase reads "blend is classes".
  `provides_json` writes it only when set, and a stored `provides` reads as before.
- `train_network` takes `targets` in place of `classes`, and `loss` (a function of the
  logits and the targets) and `categories` in place of `weights` and `label_smoothing`.
  `assemble_network` gains `activation`, `n_categories` and `category_embedding`, and
  `predict_probabilities` gains `activation` and `category`. `sequence-classifier`
  trains and predicts with the same bytes as before.
- A fit of `sequence-classifier` allocates its standardized matrix and its targets
  once, run by run, and holds a float64 copy of one run at a time. `train_network`
  keeps the frames, targets and categories on the host and moves one batch at a time to
  the device. The memory check before a fit counts the matrix, the targets and the
  statistics of the longest run that the fit adds to the runs it holds. The networks,
  run ids and models of `sequence-classifier` are unchanged.
- Fixed: applying `sequence-classifier` or `multi-head-classifier` with a `gru` head on
  a GPU no longer fails on a stretch longer than 65,535 frames. Such a stretch runs
  without cuDNN, which does not take a longer sequence in its recurrent kernels. A
  shorter stretch and the other heads are unchanged.
- Python API: `mosaic.behavior.feature_library.multi_head_classifier`
  (`MultiHeadClassifier`, `MultiHeadClassifierBundle`, `MultiHeadClassifierModel`,
  `MultiHeadClassifierModelArtifact`), `sequence_series` (`reference_in`,
  `templates_train_entries`, `collect_runs`, `predict_series`, `rebuild_network`),
  `sequence_training.cross_entropy_loss`, `masked_bce_loss`, `run_statistics`,
  `stack_runs`, `fit_peak_bytes` and `OutputBlocks` (which `train_network` takes as
  `blocks`), and in `classifier_common` the `CATEGORY_COLUMN` and `HEAD_CLASSES`
  constants, `refuse_head_selection`, `refuse_behavior_columns`,
  `fold_table_categories`, `head_rows`, `head_probabilities` and
  `member_column_sets`.
  `mosaic.core.pipeline.column_contract.condition_holds` tests a `ParamIs` condition
  against a step's values. The `sequence_classifier` parameter descriptions and
  `MIN_STD` are public names the new feature shares.

### Multi_label_v1 labels and behavior on a labels source

No identifier moves. A labels source or a step reference with `behavior` unset, and a
`sleap_slp_events` conversion with `layout` at its default, hash as they did. Every run
id, label variant id and golden keeps its value.

- The `multi_label_v1` label format stores bouts of behaviors that may overlap. It also
  stores scored ranges, the frames on which each `(individual, target, behavior)` was
  scored. A row and behavior is `1` inside a bout, `0` inside a scored range and outside
  every bout, and `-1` (unlabeled) elsewhere. A file that breaks a rule of the format is
  refused on reading, naming the file and the first row.
- `label_format` takes the value `multi_label_v1` on rows of a labels index. Its
  `n_frames` is the largest scored end frame, 0 for a file with no scored range, and
  `index_labels_variant` reads such a file in place. A placed payload moves its bout and
  scored frames by the recording's first frame. The manifest still records one format
  per kind, from the last conversion. Each reader uses the format the file records.
- `LabelConverter.payload_format(params)` returns the `label_format` of the payloads a
  conversion writes. It defaults to `label_format`, and `Dataset.convert_all_labels`
  records its value on each index row and in the manifest.
- `behavior` is a new field of a labels source (`GroundTruthLabelsSource`) and of a
  recipe step reference that feeds a labels field. It names the behavior of a
  `multi_label_v1` file to read as `1`, `0` or unlabeled, after `mask` and `remap`,
  which then act on the file's behaviors. A `multi_label_v1` file read without it, and a
  `behavior` on a file of another format, are refused. `label-statistics` and
  `label-predictions` refuse a set `behavior`.
- Every reader of a label file's frames refuses a `multi_label_v1` file and names the
  remedy: `load_labels_auto`, `label_events`, `events_for_frames`, `events_for_rows`,
  `Dataset.get_labels_for_individual`, `Dataset.get_labels_at_frame`, the preview, the
  overlay's `load_ground_truth_labels` and `label-statistics`.
- `sleap_slp_events` gains `layout`, `"classes"` by default. `"multi_label"` writes a
  `multi_label_v1` file: each class is a behavior, `none` is omitted, overlapping bouts
  stay, and each `(agent, target, class)` is scored separately. It also gains
  `directed: "both"`, which puts pair and self rows in one file under
  `layout: "multi_label"`. A file over the size limit of the dense layout with a
  malformed `events_key` row now reports the malformed row first.
- `unpredicted_label_rows` lists the labeled rows of a behavior of a `multi_label_v1`
  file. A table row whose `id2` is `-1` now covers forward only: it covers only the key
  of the same individual with a second id of `-1`, and a pair key or a key of another
  individual stays uncovered. The pair tables read against an event file hold no row
  whose `id2` is `-1`, and its counts do not move. `evaluate-labels` scores a table
  whose rows are all of one track under direction `-1`.
- `evaluate-labels` and `feral` read class names through `label_class_names`
  (`{0: "none", 1: <behavior>}` for a projected file) and `label_vocabulary`. An id
  without a name takes its number as its name. A file whose `label_names` and
  `label_ids` differ in length is refused, where it was cut to the shorter or read as
  empty.
- The `sequence-classifier` parameter descriptions and the description of the `kind`
  field of a labels source are shorter, to keep the step's detail under the cap.
  Behavior is as before.
- Python API: `mosaic.core.multi_label` (`MultiLabelFile`, `MULTI_LABEL_FORMAT`,
  `MULTI_LABEL_FRAME_KEYS`, `multi_label_rows`, `controlled_rows`, `refuse_multi_label`,
  `multi_label_refusal`, `MultiLabelRefused`), `MultiLabelFile.n_frames`,
  `mosaic.core.pipeline.loading.label_class_names`,
  `mosaic.core.pipeline.label_controls.LabelBehavior` and
  `GroundTruthLabelsSource.refuse_behavior(reader, field)`.
  `mosaic.core.label_intervals.integer_vector` is shared by the readers of `segments_v1`
  and `multi_label_v1`, and the bound message of a `segments_v1` label now reads
  `label must fit in int32`.

### Evaluate-labels and tune-threshold score labeled rows with no prediction

`evaluate-labels` moves from `0.2` to `0.3` and `tune-threshold` from `0.1` to
`0.2`. Both gain `unpredicted` (`"miss"` or `"skip"`, default `"miss"`), which enters
their run ids, so a step recomputes under a new run id and the runs under the old ones
stay where they are.

- A labeled row of a label file that the input holds no row for, or holds with a
  missing prediction, was left out of the score. An upstream feature that drops rows,
  such as the frames of a pair with an untracked animal, therefore raised the score of
  the model downstream. Under `"miss"` such a row is a false negative of its labeled
  class and a hit or a false positive of no class. `"skip"` scores as before.
- `evaluate-labels` scores every labeled row of each label file: each frame and
  individuals that an event covers whose class is not unlabeled, after `mask` and
  `remap`, in the rows of the prediction table (a pair row per direction, a row per
  individual, or a row per frame). `perspective` limits it to one direction, and
  `mean_probabilities` counts a pair once. A labeled entry that the step's scope names
  and no input holds counts in full, and a step with no scope counts none. In
  `clusters` mode a missed row is a miss through the label map and is left out of the
  majority map and the cluster agreement scores.
- `metrics.json` gains `n_unpredicted` and `n_unpredicted_entries`, each output row
  gains `n_unpredicted`, and `pool_reports` adds the counts. `n_scored` and each
  class's `support` include the missed rows, `confusion` does not, and an entry with no
  table has no output row.
- `tune-threshold` counts each such row of a fold entry as a false negative at every
  candidate threshold, in its fold, so both the chosen cuts and the plain and nested
  estimates move. Its report gains `unpredicted` and `n_unpredicted`.
- Python API: `mosaic.core.pipeline.loading.unpredicted_label_rows` lists the labeled
  rows that no row covers, and `mosaic.core.evaluation.NO_CLASS` is the class such a
  row is predicted as. `mosaic.core.helpers.label_events` reads a label file's events,
  and `matching_events` is public.

### Faster SLEAP inference

Every `sleap` run id moves once, and a `sleap` run recomputes under its new
name. The run ids and versions of `train-sleap` and `predict-frames` stay.

- `SLEAP_VERSION` moves from `1.6` to `1.7`. Run roots and tracks variants
  named `sleap.1.6-*` are named `sleap.1.7-*`.
- Every SLEAP inference runs `sleap-nn predict`: a pose run with or without
  tracking, an embedding run and the frame adapter. `sleap-nn track` is no
  longer run. Every run sends `--integral_refinement integral`, sleap-nn 0.3's
  default. A later sleap-nn release that changes the default leaves the
  computation of the same params as it was. The installed release is recorded
  as `sleap_nn_version` in each run's provenance and is outside every
  identifier.
- Python API, a break with no alias: `run_sleap_track` and `SleapTrackResult`
  are removed. `mosaic.tracking.sleap.run_sleap_predict` runs every inference.
  It takes the tracking options as a `SleapTrackerArgs` value, or `None` for no
  tracking, and returns a `SleapNoDetections` report or `None`.
  `sleap_track_device_args` is now `sleap_device_args`. `SleapTrackerArgs` and
  `SleapNoDetections` are exported from `mosaic.tracking.sleap`. The `track`
  phase name and its markers on disk keep their names, and a finished entry is
  still found.
- A `sleap` run whose only model is a centroid model runs and publishes a table
  of one keypoint. sleap-nn's `track` refused it.
- The two verbs agree. The cases were a bottom-up model, a top-down pair, a
  single-instance model, a frame range and the frames of `predict-frames`, each
  on CUDA and on CPU. `track` and `predict` gave the same instance counts, NaN
  patterns and track assignments, with keypoints within 1e-3 px.
  `predict-frames` therefore keeps its version. On CUDA the point scores of a
  top-down pair differ in their last digits. sleap-nn runs `track` through its
  earlier inference pipeline and `predict` through its newer one. Each verb
  repeated alone gives identical scores. The code path is the cause, and
  run-to-run noise is not.
- `sleap` gains `input_scale`, `runtime` (`checkpoint`, `onnx` or `tensorrt`)
  and `precision` (`fp32`, `fp16` or `bf16`). All three are hashed. An fp16
  run, a TensorRT run and a run at another scale are new variants. `bf16` is
  declared for a later sleap-nn release and refused now. `input_scale` is
  accepted for one model. `sleap_extra_settings` may not name `input_scale`,
  `runtime` or `precision`.
- `train-sleap` gains `input_scale`, the training resolution, and `filters`,
  the base width of a UNet. Both are dropped from the identity while unset. No
  existing run id moves. `filters` is refused with `base_model` and with a
  convnext or swint backbone.
- The new op `export-sleap` (version `0.1`, category `train`) stores one model
  or a top-down pair as an ONNX graph. The settings baked into the graph are
  written to `mosaic_export.json`. The op registers a model of kind
  `export-sleap` in `models/export-sleap/index.csv`. `sleap` names it by run id
  like a training run, or by a directory that contains `mosaic_export.json`.
  Its params are `model`, `peak_threshold`, `max_instances`, `input_scale`,
  `input_height`, `input_width` and `idle_timeout`. All of them except
  `idle_timeout` are part of the run id.
- `sleap` with `runtime="onnx"` or `"tensorrt"` refuses frames of another size
  than the export was traced at, a `peak_threshold` other than the export's, a
  `max_instances` above its cap and an `input_scale`, each before the run is
  minted. `runtime` must match the kind of the model it is given.
- sleap-nn releases below 0.4 do not pad an exported input to its model's
  `max_stride`. When the scaled size is not a multiple of the stride, the
  keypoints are scaled along that axis. `export-sleap` refuses such an export.
  `sleap` refuses to run one made elsewhere and judges it by the release in its
  sidecar.
- A `tensorrt` run builds its engine from the stored ONNX graph, once per
  machine, at the first entry that predicts. `MOSAIC_SLEAP_ENGINE_CACHE` names
  the cache, and `~/.cache/mosaic/sleap-engines` is the default. The cache is
  outside every dataset, and its key is outside every identifier. `engine_key`,
  `tensorrt_version` and `gpu_name` are new columns of the `sleap` index, blank
  unless the run is `tensorrt`. The builder times its kernels on the card. Two
  builds of one key can therefore differ in the last digits of the keypoints.
  Runs that use one engine agree. A run on another host, cache root, batch size
  or sleap-nn release can build another engine and differ, and the columns say
  which engine each entry used. A `tensorrt` run is the exception to one run id
  giving one output.
- With sleap-nn below 0.4, `tensorrt` needs TensorRT 10. TensorRT 11 or later
  is refused with the instruction to install a 10.x wheel. `fp16` is refused on
  a card without fast fp16.
- `train-sleap` and `export-sleap` refuse sleap-nn 0.4.0 and later, its
  pre-releases included. `sleap` accepts sleap-nn 0.4.

### A label file without its index row is converted again

No identifier and no default table moves.

- Fixed: `Dataset.convert_all_labels` without `overwrite` kept a label file whenever the
  file existed, so a conversion whose index write failed (for example on the index lock
  under concurrent runs) left the file with no row in `labels/<kind>/index.csv`, and
  every rerun reported it as skipped. A file now counts as converted only when the index
  holds a row of its variant and entry that names it. A file without its row is
  converted again and its row written, and the outcome counts it as written.

### SLEAP labels files

No existing converter version, default table or identifier moves. One track format is
added, and one extra.

- `sleap_slp` (version `0.1`) converts a SLEAP labels file (`.slp`) of one video to
  `mosaic_v1` pixels through `sleap-io`. `keypoints`, `aliases`, `instances`,
  `untracked`, `rate_key` and `keep_empty_frames` are part of its variant identity.
- The `sleap-io` extra (`sleap-io>=0.9.2`) installs the reader. It is outside `all`, and
  a conversion without it refuses and names the extra.
- `sleap_analysis_h5` writes its rows through the function that `sleap_slp` shares, and
  its tables are unchanged.
- `sleap_slp_events` (version `0.1`, kind `behavior`, format `individual_pair_v1`) reads
  the bouts of the same file as the labels of its tracks, by the `id` that `sleap_slp`
  writes. `classes`, `directed`, `scored_key` and `overlap` are part of its variant
  identity. A row is labeled where every class is scored on it, by the file's list of
  `agent,target,action` triplets under `scored_key`. Each frame of a labeled row that no
  bout covers is class 0, and every other row has no event, so the file's
  `background_id` of `-1` leaves it unlabeled. A class is scored in a file when any
  member is scored on any row, and the conversion refuses a scored class whose member
  is none of the file's event types, which catches a misspelled member of a union. A
  class that the file scores on no row converts with no labeled row.
- `sleap_slp_events` takes `absent` on a class (`"refuse"` by default, or `"allow"`).
  Set to `"allow"`, a member that is none of the file's event types has no bouts in that
  file instead of refusing it, so one union converts recordings that each annotate a
  subset of the behaviors. A scored class of which the file holds no member is refused
  either way, which keeps a misspelled union caught. At its default `absent` leaves the
  class out of the identity, so the version stays `0.1`. Set, it joins the variant
  identity.
- `DeclaredModel.drop_at_default` moves up from `Params`, so a nested model leaves a
  field at its default out of its identity too. `Params` keeps the method.
- `sleap_slp_events` takes `events_key`, the provenance key whose rows
  `[agent, target, action, start_frame, stop_frame]` are the bouts in place of the
  file's events, with an exclusive stop frame. Unset, the conversion and its
  identity are those of the version without the field, so the version stays `0.1`.
  Set, it joins the variant identity. The other parameters and the refusals apply to
  these bouts as to the events. `missing_events` (`"refuse"` by default, or `"events"`)
  chooses what a file that lacks the key does: refuse, or take its bouts from its own
  events. A malformed key is refused either way, and `missing_events` without
  `events_key` is refused. Unset or at its default it leaves the identity as it was.
- `mosaic.core.track_library.sleap_slp.frame_count` is public, as the one count of a
  labels file's frames.

### The `hidra` scale from the media

`hidra` is at version `0.4`, so the version segment of each of its run ids moves,
and the digest does not. Its `pix_per_cm` field keeps its type and its default.

- A set `pix_per_cm` applies to every entry, as before.
- Unset, each entry's scale is the reciprocal of the `cm_per_pixel` that its media
  records (`Dataset.media_calibration`, the camera a tracker reads). An entry that
  records none fails, and the other entries run. Unset, the run id records that the
  scale comes from the media, and not the scale: a recalibration serves the earlier
  output until the run is overwritten or `pix_per_cm` is stated, as for `scale-to-cm`.
- Unset is refused when the tracks are in centimeters (`plane_cm`, as `trex_v1` and
  `mosaic_cm_v1`) or are read from another feature's output, whose unit is not
  recorded and may be `scale-to-cm`'s. The media scale would convert them again. State
  `pix_per_cm` for those, `1` for centimeters. The refusal changes no output of an
  accepted input.
- `scale-to-cm` and `hidra` read the calibration of an entry through one function,
  `entry_cm_per_pixel` (`behavior/feature_library/media_scale.py`). `scale-to-cm` is
  unchanged.

### Idtracker.ai CSV trajectories

A new format, `idtrackerai_csv`, reads the `trajectories.csv` of an idtracker.ai 5
session into `mosaic_v1` pixels. No existing identifier and no default table moves, and
no converter version changes.

- `idtrackerai_csv` takes `keep_empty_frames` (default true), `identity_probability`
  and `body_length`, each left out of the identity at its default. Every frame is kept
  by default, and `id` is the animal's column counted from 0. A header other than
  `x1,y1,...,xN,yN` is refused naming the header, so an export of another layout is not
  read.
- Two companions sit beside the file: `attributes.json`, which supplies the frame rate
  (`frames_per_second`) and, with `body_length`, the column `tracker_body_length`, and
  `id_probabilities.csv`, which supplies `id_prob` with `identity_probability`. Both
  are listed whatever the params, so a change to either, or adding or removing one,
  makes a conversion stale. `attributes.json` is read only when `fps` is unset or
  `body_length` is set, and `id_probabilities.csv` only with `identity_probability`.
- A `body_length` or `frames_per_second` of `NaN`, `Infinity` or `-Infinity` in
  `attributes.json` is refused naming the file and the token, as any value that is not
  a finite number is.
- The frame rate is `fps`, else `frames_per_second`, else the entry's measured media
  rate, else `fps_default`. `scale-to-cm` and `scale-to-bl` scale
  `tracker_body_length`.
- A source picks one kind of the export (`with_gaps_csv`, `without_gaps_csv` or
  `validated_csv`) by its file pattern, and names each sequence from its session folder
  with `--sequence-path-pattern`. The default patterns do not fit, because they index
  the `id_probabilities.csv` and `areas.csv` of each kind.
- `idtracker_matlab_mat` shares its params with the new format, so the generated
  descriptions of its `identity_probability` and `body_length` now name both sources.
  The fields, their defaults and the identity do not change. Its refusal of
  `body_length` without a `datosegm.mat` now says that the file is absent.
- `mosaic.core.track_library.csv_columns` gains `read_csv_header`, which reads the
  column names of a CSV's first line. `zebrafish_3d_workflow_csv` reads its header
  through it, with the same refusals.

### A stopped frame extraction is extracted again

No identifier and no default table moves.

- Fixed: a stopped, interrupted or killed `extract-frames` run no longer leaves frame
  directories that every later run skips. A camera counts as done only when the frames
  index holds its row, and the row is written as the camera finishes. Each camera's
  frames are staged and renamed into place, and a stopped or failed run removes what it
  wrote and did not index. A directory left without a row, including one from an
  earlier run, is extracted again by the next run, also with `overwrite=True`.
- Changed: each execution of an `extract-frames` run claims the cameras it extracts,
  so split executions of one run go on side by side. An execution skips a camera that
  another live execution holds. A killed run's cameras stay held until its attempt is
  recorded as ended or its claim expires.

### One CLAHE per interaction crop thread

No identifier and no default table moves.

- Fixed: `interaction-crop-pipeline` runs that computed several entries at once with
  `use_clahe` wrote crops that differed from a serial run's, because the threads shared
  one CLAHE object. This includes every run that asked for `--parallel-mode process`,
  since this feature cannot run in worker processes and computes its entries in
  threads. Each thread now has its own. Crop runs written with `use_clahe` and more than
  one worker before this fix may hold wrong frames. The run's `params.json` shows
  `use_clahe`, and the run log shows the worker count.
  `mosaic run --feature interaction-crop-pipeline --overwrite` in one process
  recomputes them.

### Arhmm time and progress, global-tsne threads, unresolved models

`arhmm` is at version `0.4` and `global-tsne` at version `0.6`, so each of their run
ids moves. Every run id downstream of a `global-tsne` run moves with it.

- Changed: `arhmm` (version `0.4`) warns once per entry when a fit or apply reads an
  input whose time axis is uneven after `downsample_rate` (a `time_irregular` event,
  counted by `mosaic status`). Its output keeps the input's `time` column, so
  `label-statistics` and other consumers of `time` plan over an `arhmm` step alone.
- Added: each `arhmm` fit iteration reports its restart, iteration, `n_iter` and log
  likelihood through the progress callback, in both backends, and a cancel stops the
  fit at the next iteration instead of after it returns. A run-log snapshot keeps the
  metrics of the latest epoch event, and a step attempt, a request's step status and
  the run status carry them as `epoch_metrics`. The message of a cancel that signalled
  a request driver names the 30 minutes after which a step is killed.
- Changed: `global-tsne` (version `0.6`) leaves `n_jobs` out of its run id, and
  `n_jobs` sets only the optimization and mapping threads. The Annoy neighbor search
  builds with a fixed thread count, so a fit no longer depends on `n_jobs`.
- Fixed: `global-kmeans`, `global-scaler`, `global-ward`, `global-tsne`, `xgboost` and
  `lightning-action` given a `model` that resolves to no file raise a
  `FileNotFoundError` naming the feature, the referenced run id and the pattern, in
  place of failing on missing templates (and, for `xgboost` and `lightning-action`, a
  fit-time `RuntimeError`).

### Label conversions follow their sources, and conversions name their failures

No identifier and no default table moves. A labels variant may hold an
`empty_sources.json` beside its files.

- Changed: `convert-labels` and `Dataset.convert_all_labels` convert an entry again,
  without `--overwrite`, when its label file changed since it was converted, compared
  per source file by checksum. A source without a checksum keeps its files, and the run
  says how many could not be checked. Two label files that produce the same entry are
  refused for every converter, naming both. The outcome and `--json` add `reconverted`
  and `unchecked`.
- Fixed: a `convert-labels` step planned complete after a raw labels file was added or
  edited, so `pipeline run` converted nothing. The step now plans partial while a raw
  file its converter selects has no converted labels from that file as it is now, the
  plan names those files, and a run converts only them. A file that converts to no
  entry is recorded in the variant's `empty_sources.json` and is not parsed again while
  its checksum is unchanged.
- Fixed: a request with two `convert-tracks` steps of different formats no longer ends
  in a `coverage_shortfall` refusal at the second step after it has written its tables,
  and `convert_all_tracks` called with a `source_format` no longer reports the tables of
  other formats as superseded entries or prints a `drop_entries` call that would delete
  them.
- Added: `mosaic convert-tracks --json` and `mosaic convert-labels --json` report
  `failed_entries`, a list of `{key, entry, error}` for each raw file, sequence or entry
  that did not convert, in raw index order. `entry` is `{group, sequence}`, or `null`
  when the failure reached no entry. `failed` stays as their count.
  `ConversionOutcome` and `LabelConversionOutcome` record each failure as a
  `ConversionFailure`.

### Run-log decoding, entry losses, binned blank rows and unindexed files

`sequence-aggregate` is at version `0.5`, so the run id of every `sequence-aggregate`
step moves.

- Fixed: a run-log line that is not UTF-8 is skipped like a torn line, and counted in
  the log read's `skipped_lines`, instead of raising from every run-log reader
  (`read_run`, `read_runs`, `inflight_state`, `mosaic runs`, `mosaic pipeline status`).
  `mosaic.runlog.run_log_lines` now takes the log's bytes and returns the lines with
  the count of lines skipped for not being UTF-8.
- Fixed: a feature run reports an entry whose output cannot be trimmed for overlap or
  converted to Arrow as that entry's loss (`entry_error`, `Result.failed_entries`,
  status `partial`) and goes on with the other entries, instead of ending the run. An
  `OSError` while writing still ends it.
- Fixed: with `bin_s`, `sequence-aggregate` (version `0.5`) gives the blank row of a
  group that a filter or subset leaves no row one row for each bin that a row of the
  group starts in before the filter, instead of one row with NaN `bin_start` and
  `bin_end`, so a step that joins it by its bins no longer fails with a missing-bin
  entry error.
- Fixed: a feature run that ends without recording a finish and holds a file with no
  index row now reads inconsistent instead of complete or partial, judged from its
  run-logs, and a plan asks for the entries that have a file and no row, so one
  resubmit gives the run a row for every file. The liveness rule moves to
  `mosaic.core.pipeline.process_liveness`.

### Preprocess and exports wait for a held entry, and the joined export's encoder

No identifier and no default table moves.

- Fixed: a `preprocess` run waits for an entry another execution is encoding, then
  reuses the file the holder published or encodes the entry itself, instead of
  finishing with that entry skipped. The encode keeps its claim refreshed while ffmpeg
  finishes the file and while it is counted and probed.
- Fixed: `export-joined` and `export-store` no longer race when two runs cover one clip
  set or store at once. Each holds the clip set or store from its reuse check through
  the write and link registration, and a second run waits for the first and then reuses
  what it published. Two recipes of one clip set no longer both write a join: the
  second is refused as a second current join after waiting.
- Fixed: `export-joined` with `reencode=true` refuses by name, before any clip is
  re-encoded, when the ffmpeg on `PATH` lacks the majority codec's encoder (`libx264`,
  `libx265` or `libsvtav1`). The error names the clips, the target codec and the
  encoder, and notes that an LGPL build never includes `libx264` or `libx265`. The
  `h264` variant of `preprocess` uses the same check. A failure while re-encoding,
  listing or reading the frame rate of a join no longer leaves `.normalised<i>` clips or
  a `.concat.txt` listing beside the destination.

### BORIS pair behaviors, and label names with commas

`boris_aggregated_csv` and `boris_pandas_pickle` are at version `0.6`, so every BORIS
labels variant gets a new identifier. The `label_ids` and `label_names` cells of a
labels index are written in a new form, which an older mosaic misreads.

- Fixed: an event of a `pair_behaviors` behavior in a BORIS conversion takes as its
  partner the one value of its modifiers (split on `|`) that names another subject of
  the same observation, and is written as `[s, p]` and `[p, s]` on every frame instead
  of `[s, -1]`. An event with no such value or several, or whose subject or partner
  lacks an id in `subject_id_map` (or maps both to one id), is refused with its
  observation, subject, behavior and start time. Conversions that set no
  `pair_behaviors` write the same arrays. `category_col` is declared unwired because no
  converter keeps the category. The new `boris_event_records` reader in
  `mosaic.core.annotations.readers.scored_events` holds the partner rule.
- Fixed: the `label_ids` and `label_names` cells of a labels index are written as JSON
  lists, so a label name that contains a comma, such as the BORIS behavior
  "approach, fast", keeps its id and no longer shifts every later name onto the wrong
  id. Indexes written before this change still read. `Dataset.get_label_map` refuses a
  row whose ids and names differ in length, where a comma split a name, and names
  `mosaic convert-labels --overwrite` to rewrite it, and the artifact preview leaves the
  class names out of such a row. A custom converter's label ids are written as numbers
  like every other route's. An older mosaic misreads an index written in the new form,
  so convert or read such a dataset with this version.

### Pose-egocentric over pixel and centimeter tracks

No run id moves, and `pose-egocentric` stays at version `0.1`. Its output over world
tables is unchanged.

- Added: `pose-egocentric` accepts pixel and centimeter tables (`image_px`, `plane_cm`)
  as well as world tables. Over 2D tracks it computes each individual's posture in an
  image-plane body frame (`x` right, `y` down) and writes `ego_x{k}` and `ego_y{k}`,
  with no `ego_z`, and with `context` it adds `body_yaw`, `origin_x` and `origin_y`. A
  2D table of unknown space, a table whose columns disagree with its declared space,
  and inputs of more than one space are refused per entry with a message that names
  the remedy. These refusals come when the step runs, not when it is planned. The
  feature runs in threads when worker processes are asked for.

### A failed tool's whole output, TRex pixel formats and unrouted entries

No identifier and no default table moves. The media index gains two columns.

- Changed: a failed external tool's error message quotes the first and last 2000
  characters of each output stream and says how many it left out, where it kept only
  the last 500. Both streams are kept whole in `.mosaic/runs/<execution id>.<tool>.log`
  beside the run-log, also for an entry a run loses to a tool, a decode probe's codec
  refusal and the Lightning Pose version probe. The `failed` and `entry_error` run-log
  events name the file in `tool_log`, which `mosaic status`, `mosaic runs`,
  `mosaic runs errors` and the MCP run status show. A report of a failed run quotes a
  recorded message longer than 2000 characters by its start and its end around a line
  that counts the omitted characters.
- Fixed: TRex is refused an H.264 file that is not 8-bit 4:2:0 (such as `yuv444p` or a
  10-bit format) before it starts, naming the pixel format and the H.264 media variant
  as the remedy, instead of failing inside TRex with "Cannot generate segmentation: EOF
  before anything was written". A tool decoder declares the pixel formats it reads per
  codec (`ToolDecoder.pixel_formats`). `MOSAIC_ALLOW_TOOL_PIXEL_FORMATS` hands such a
  file over for an environment that decodes in software.
- Fixed: a tracker run (sleap, trex, litpose, ultralytics) and an inference op
  (`infer-pose`, `infer-points`, `infer-localizer`) fail an entry alone when it requires
  an analysis transcode it lacks, with an `entry_error` that keeps its traceback and a
  `partial` report, and go on with the other entries. Before, the first such entry ended
  the run. A run that loses every entry raises `AllEntriesFailed`. The media index
  records why each row needs a transcode in `analysis_transcode_reasons` and
  `stream_transcode_reasons`, `mosaic reprobe-media --apply` fills them for existing
  rows, and the media inventory counts the rows needing a transcode by reason under
  `needs_transcode:<reason>`.

### Classifier folds keep a divided recording whole, and the lightning-action rnn head

`lightning-action` is at version `0.7`, so each of its run ids moves. A classifier
trained on a dataset with a divided recording gets a new run id.

- Fixed: the cross-validation folds of `xgboost`, `sequence-classifier` and
  `lightning-action` keep the sequences of a continuous group together, so a fold no
  longer holds out one division of a recording and trains on its neighbors. The three
  gain `cv_continuous_groups`, which the run sets from the dataset's declared
  continuous groups that hold a train entry of the templates run. A training set
  without a divided recording keeps its folds and run ids. One with a divided recording
  gets folds that hold out whole recordings, and a new run id. No version moves.
- Fixed: `lightning-action` (version `0.7`) takes `rnn_type` (`lstm` or `gru`) and
  `bidirectional` for its `rnn` head, which always built a unidirectional LSTM. It
  takes `num_workers`, which stays out of the run id and defaults to 1, so a fit
  completes where `/dev/shm` is 64 MB.

### Global-kmeans fits on cuda with cuML only, and kpms checkpoint params

`kpms` is at version `0.2`, so every `kpms` run id moves. No `global-kmeans` run id
moves.

- Changed: `global-kmeans` `device` accepts only `cpu` and `cuda`. A `cuda` fit
  requires cuML (25.02 or newer) and raises `CumlNotInstalled` where cuML is not
  importable, instead of fitting with scikit-learn under the same run id. The model
  bundle records the library that fit it, and a `cuda` run refuses a cached or named
  scikit-learn fit. docs/installation.md describes installing cuML.
- Changed: `kpms` (version `0.2`) drops its `resume` param, because a fit checkpoints
  into a temporary directory deleted when the fit ends and never found a checkpoint to
  resume from. `save_every_n_iters` no longer enters the run id.

### The content of authored labels enters a feature's run id

Every existing `id-tag-columns` run over `id_tags_v1` labels, and every consumer pinned
to it, gets a new run id once, and so does `extract-labeled-templates` over an
authored `behavior` kind. A feature that reads no authored labels keeps its run id.
`id-tag-columns` stays at version `0.1`.

- Fixed: an authored label row (an `id_tags` file, or a `behavior` kind written by
  `convert_labels_custom`) records no `run_id`, so editing its file left the run id of
  every feature that reads it unchanged and the cache served the old output. A feature
  run now hashes one digest of the authored label files it reads (`_labels_content`),
  measured off disk over the whole dataset and omitted when the feature reads none.
  `params.json` records it as `_scope.labels_content`, and `fit_scope.json` as
  `labels_content`. An edit of one sequence's labels renames the run, which recomputes
  it and its consumers. Converting the same file content again keeps the run id. A
  labels kind whose rows record a `run_id` adds no term.
- Fixed: `id-tag-columns` gives a sequence without a labels file null field columns
  instead of an empty table, so a consumer's merged frame carries the same columns for
  every sequence. With `fields` unset, every entry carries the sorted union of the
  fields of all labels files read. A labels file that cannot be read fails the run and
  names the file, where it was skipped as if absent.
- Fixed: the `meta__<key>` arrays of a labels file are sequence metadata and never
  become columns, and a sequence with several ids no longer loses all its tags to
  them. A numpy float or bool tag keeps its value and type. `Dataset.load_id_labels`
  and `id-tag-columns` read the file through one reader,
  `mosaic.core.pipeline.id_tags.read_id_tags`.

### Per-clip merges, groups from several folders, Tracktor frames, pose confidences and scoped conversions

The Tracktor converters are at version `0.2` and `movement-filter-interpolate` at
version `0.2`, so their variant and run ids move. A per-file conversion that set
`params_by_format` for its format gets a new variant id. A manifest whose group path
pattern has several capture groups is written at version 8. The published
declaration of `convert-tracks` changes from `scope_takes: "none"` to `"any"`.

- Fixed: merging the per-clip files of one sequence (a `merges_per_sequence` converter
  such as `trex_npz`, or `--merge-per-sequence`) refuses an individual whose frame
  range overlaps in two files, naming the entry, the id and both ranges. Before, only a
  repeated (frame, id) row was refused, so clips numbered from zero that share no row
  (for example frames 0, 2, 4 and 1, 3, 5) merged onto one axis.
- Added: a tracks or labels source's `--group-path-pattern` with several capture
  groups names the group from all of them, joined by `_` (for example `N10_wtA` from
  two folders). A group that holds `__` or ends in `_` is refused where it is named
  (a scan, an index write, a promotion, a converter's entry). A manifest with such a
  pattern is written at version 8, which an older mosaic refuses to open. A manifest
  below version 8 with such a pattern took the first capture alone as the group, so it
  is refused until its extra groups are non-capturing, `(?:...)`, or its
  `manifest_version` is 8.
- Fixed: the Tracktor converters (`tracktor_corrected_tsv`, `tracktor_raw_csv`,
  version `0.2`) write `frame` as the release's frame minus 1, the video's frame index
  counted from 0, where it was the release's own number, one ahead of its video. The
  release's frame 62 is frame 61, and a file with a frame below 1 is refused.
  `first_frame` keeps counting in the release's numbering (default 62). Tables
  converted with `0.1` are stale and convert again.
- Fixed: `movement-filter-interpolate` (version `0.2`) and `to_movement_dataset` read
  each keypoint's confidence from the `poseP` column of its own suffix. Tables with
  1-based or named suffixes, or with dropped keypoints, got another keypoint's
  confidence or the default. `mosaic.core.pose_columns` gains
  `pose_confidence_columns`.
- Added: `convert-tracks` takes a scope (`mosaic run --kind convert-tracks --entries
  group:sequence`, or `--groups`, `--sequences` and `--scope`) and converts only the
  entries it names, read against the raw sources, so it works with no media. A scope
  that names no entry of the raw sources is refused. A recipe still plans the step with
  no scope, and a step scope on it is refused.
- Fixed: `params_by_format` reaches formats that do not merge per sequence, so a SLEAP
  file beside a TRex file converts at the rate named for it. A format that
  `params_by_format` does not name takes the top-level converter settings.

### A locked reconcile, label variants in a request, CalMS21 Task 3 kinds and the media output check

`calms21_npy` is at version `0.4`, so a rerun of an existing CalMS21 conversion gets a
new variant. `egocentric-crop` tables gain two columns under the same run ids. No other
identifier moves.

- Fixed: `mosaic reconcile --apply` and `Dataset.reconcile(apply=True)` hold an
  exclusive dataset lock for the whole pass. Runs, ops, Dataset index writes, track,
  label and id-tag conversions, a pipeline's cleanup and `Pipeline.clean` (not a dry
  run) hold it shared. Either side refuses at once and names the holder, and a refused
  cleanup is recorded as failed without failing its request. A relocation records its
  move first, and the next apply finishes a move that was cut off between the
  directory move and the index rewrite. `--stop-on-error` (`stop_on_error=True`)
  raises `ReconcileStopped` at the first error before any later move and names the
  findings already applied. On Windows, which has no flock, neither side takes the
  lock: `--apply` runs as before, and the recorded moves and `--stop-on-error` still
  apply.
- Added: a request can name the label variant each step reads, one per label kind.
  `mosaic pipeline plan`, `submit` and `run` take a repeatable `--labels-run-id
  KIND=VARIANT`, `submit_request` and `run_pipeline` take `labels_run_ids`, and so do
  the MCP tools `plan_recipe` and `submit_pipeline`. A step planned with a named
  variant has the same run id as `mosaic run --feature --labels-run-id`. Without one,
  an executed step reading a label kind where an entry holds two labeled variants is
  refused with `variant_ambiguous`, naming the entry, the kind, the variants and the
  request field. It applies at plan, submit and the step's start, and it no longer
  fails a pinned step or a step that reads no labels. A named variant the dataset does
  not hold is a plan problem at `labels`. A request file with `labels_run_ids` loads
  only in a mosaic that has this field. `mosaic run --graph-request --labels-run-id`
  now names `mosaic pipeline submit --labels-run-id`.
- Fixed: the `calms21_npy` label converter (version `0.4`) no longer names every task
  with the Task 1 vocabulary. It reads each sequence's `metadata.vocab`: Task 1 and
  Task 2 sequences keep the `behavior` kind and its ids, and a Task 3 sequence
  converts into the kind that its behavior names (such as `approach`), with `other`
  as id 0 and the behavior as id 1, so no kind holds two meanings of an id. A
  vocabulary that is neither of the two is refused, naming the sequence. A converter
  whose files name kinds of their own (`data_named_kinds`, as `calms21_npy` does)
  refuses a conversion of a kind that none of the selected files' sequences belong
  to, but only while that kind holds no labels, and the message lists the kinds the
  files hold. Every other converter that parses to nothing keeps recording its empty
  files.
- Fixed: a `media` feature renders an entry again when a file it wrote is missing, by
  default, through a pipeline step, a settle, an input-size read and the live
  `Pipeline`. A lost `overlay` video, `egocentric-crop` video or frame directory, or
  `interaction-crop-pipeline` clip is restored by the next run, and the entries that are
  whole stay as they are. `run_feature` runs a feature's own `check_output` on every
  cache-hit candidate, so its `check_output` argument (and `Dataset.run_feature`'s) now
  adds only the full parquet read, where it ran the feature's validator in place of that
  read (a change to the published Python API). A step's input size counts the entries
  that fail the check, so the queue sizes the re-render. `egocentric-crop` tables gain
  `video` and `frames` columns, so their bytes change under the same run ids, and each
  cached table without them is rendered once. A dataset that links another renders a
  linked `egocentric-crop` run in full once, into its own run root, and leaves the
  linked dataset unchanged. Status reads (the inventory, `pipeline status`,
  `Pipeline.status` and the API rows) still count parquets only.

### SLEAP idle limits by device, and training overrides that a field sets

No identifier moves. `train-sleap` and `train-litpose` now refuse some requests that
ran before.

- Fixed: a SLEAP run on a CPU was killed by an idle limit sized for a GPU. An entry's
  limit is the larger of `idle_timeout` and its frames times a per-frame budget of 1 s
  on a CPU or 0.05 s on a GPU. A `device` of `auto` or unset counts as a GPU where the
  environment probe sees a CUDA device, and as a CPU otherwise. The probe now reports
  the CUDA device on every call. An entry of unknown length is budgeted as 72,000
  frames, so a GPU run keeps its 3,600 s. The expiry is raised as
  `SleapIdleTimeoutExpired`, a subclass of `IdleTimeoutExpired`, and its message names
  the frames, the per-frame budget, the device and `idle_timeout`.
- Changed, a refusal of requests that ran before: `train-sleap` and `train-litpose`
  refuse a `sleap_overrides` or `litpose_overrides` key that names a config path a
  field or the op sets, or a section that holds one, and name the field to set
  instead. On SLEAP that covers the epochs, the seed, the validation fraction, both
  label files, the checkpoint directory, the run name, `save_ckpt`, the backbone and
  head sections other than the chosen ones, and the keys of each typed setting that is
  set. Hydra's `+`, `++` and `~` prefixes do not escape it. On Lightning Pose it covers
  `model.model_type`, `model.backbone`, `training.max_epochs` and the `model` and
  `training` sections. Before, such a key silently won, so one training had two run
  ids, the progress and the model index read the typed epochs, and a key like
  `trainer_config.ckpt_dir` failed a run that had already trained. Keys inside the
  chosen backbone or head section, the `base_model` and `device` defaults, and
  Lightning Pose's epoch-coupled keys stay accepted. No run id changes.

## 0.28.0: run tables, Tracktor rows and carried columns, and the idTracker MATLAB and 3D workflow HDF5 formats

### The 3D workflow's HDF5

A new format, `zebrafish_3d_workflow_h5`, reads the HDF5 of a zebrafish 3D tracking
workflow into `mosaic_world_v1` meters. No existing identifier and no default table
moves, and no converter version changes.

- `zebrafish_3d_workflow_h5` takes `arrays` (`smooth`, the default, `raw` or `both`) and
  `keep_empty_frames` (default true, so every fish has a row on every frame), each left
  out of the identity at its default. Its ids count from 0, as the fish are indexed in
  the file. Under `both` the raw body points follow the smooth ones as further
  keypoints, and `X`, `Y` and `Z` stay the center of the smooth points.
- `zebrafish_3d_workflow_csv` gains `keep_empty_frames`, default false, which leaves its
  identity and its table unchanged. Set, a fish whose keypoints are all empty on a row
  keeps the row with NaN values.
- Both formats record the file's frame count in the tracks index's `frames_read`, and
  `mosaic measure-tracks --apply` fills the blank cell of a CSV conversion made before
  the count was recorded.
- `mosaic.core.track_library.safe_load` gains `checked_hdf5_datasets`, which looks up
  the named datasets of an HDF5 group and refuses one that fails the member checks, or
  the group's datasets together when they would load to more than
  `MOSAIC_RAW_ARRAY_LIMIT_BYTES`. `sleap_analysis_h5` reads through it, with the same
  refusals as before.

### idTracker MATLAB trajectories

A new format, `idtracker_matlab_mat`, reads the `trajectories.mat` of a MATLAB idTracker
run into `mosaic_v1` pixels. No existing identifier and no default table moves, and no
converter version changes.

- `idtracker_matlab_mat` takes three params, `keep_empty_frames` (default true),
  `identity_probability` and `body_length`, each left out of the identity at its
  default. The `datosegm.mat` beside the file is its companion: it supplies the frame
  rate (`framerate`) and, with `body_length`, the column `tracker_body_length`, in
  pixels. A change to the companion makes a conversion stale. `scale-to-cm` (0.3) and
  `scale-to-bl` (0.2), of the section below, scale `tracker_body_length`.
- `mosaic.core.track_library.safe_load` gains `check_mat_v5`, which bounds the memory of
  a MATLAB v5 MAT-file, and `mat_file_variables` and `load_mat_variables`, the only
  MAT-file readers. Both refuse a file that would load to more than
  `MOSAIC_RAW_ARRAY_LIMIT_BYTES`, whatever its size on disk, before they read it, and a
  MATLAB v7.3 file with a message that names the version. A file that holds a sparse,
  object, function-handle or opaque value is refused too.
- `sdannce_mat` reads through them, so it refuses a `.mat` file that would load to more
  than `MOSAIC_RAW_ARRAY_LIMIT_BYTES`, or that holds one of those values, where it had
  no memory bound. Any other file converts to the table it did before.

### Tracktor rows and carried columns

No converter version and no default table moves: a Tracktor conversion without the new
params writes the table and the variant it wrote before. Two features move, and every
run id of both does.

- `keep_empty_frames` keeps the rows of `tracktor_corrected_tsv` and `tracktor_raw_csv`
  whose position is `NA`, from `first_frame` on, with NaN `X` and `Y`. It adds no frame
  the file lacks. `first_frame: 0` keeps the file's early frames.
- `carry` on `tracktor_corrected_tsv` writes columns that the files record: the
  corrected table's `seconds_diff`, `pos_x_wma`, `pos_y_wma`, `travelled_dist_diff`,
  `angle_diff_based`, `age` and `N`, and the arena center from the raw table, which is
  written as `arena_center_x` and `arena_center_y`. Any other column keeps its name
  unless the entry declares a rename, and a length takes a name that `scale-to-cm`
  scales. A name that begins like a keypoint column (`poseX`, `poseY`, `poseZ`,
  `poseP`) or a point-set column (`bbox_`, `midline_`), or contains `#`, is refused,
  because a carried column is one recorded value and a keypoint feature would read it
  as a keypoint. A center that is not one finite value through the raw table, or a file
  without the raw table beside it, refuses that file's conversion. `tracktor_raw_csv`
  refuses a non-empty `carry` when its params are built, because its ids swap between
  animals and the corrected table's per-fly columns do not follow its rows.
- `scale-to-cm` moves to 0.3 and `scale-to-bl` to 0.2. Both scale the carried lengths
  `pos_x_wma`, `pos_y_wma`, `travelled_dist_diff`, `arena_center_x`, `arena_center_y`
  and `tracker_body_length`, so every run id of the two features moves once and their
  runs recompute.
- The length classifier moved to `mosaic.core.length_columns`, so a converter in `core`
  can share it with the features. `scalable_columns` is now imported from there, and no
  alias is left at `mosaic.behavior.feature_library.scale_to_cm`.
- `promote_correction` refuses a raw Tracktor table, whose conversion needs the
  corrected table beside it, and the message names `tracktor_corrected_tsv`, the format
  to promote. A converter declares such a format through
  `TrackConverter.correction_format`.
- The `mosaic_v1` description now says that a converter may carry a column its source
  records, under the source's name or a declared rename, and computes none of the
  derived quantities.

### Run tables

A feature declares `run_tables`, the parquet files its `save_state` writes
into its run root, and a reader, a command and a resource serve them. No run
id, feature `version` or output moves: `run_tables` is outside every run id,
and `evaluate-labels` keeps its version `0.2`.

- A fitted run whose declared table is absent from its run root raises
  `RunTablesMissing` before any entry is applied, and the fit removes the files
  its save wrote. A later run fits again and raises again until the table is
  written, so no run serves entries from a fit without its tables. A run that
  applies a given `model` has no fit of its own and is not checked.
- `load_run_table(ds, result, name, columns=...)` reads a declared table of a
  finished run at its stored dtypes. It reads the declaration of the version
  that wrote the run, so a newer version of a definition does not change what
  an older run declares.
- `mosaic preview feature/<name>/<run_id> --table NAME` previews a declared
  table, and `--json` prints the same model as the resource. `--entry` is
  optional: give exactly one of `--entry` and `--table`.
- The MCP resource
  `mosaic://dataset/{id}/artifacts/feature/{name}/{run_id}/tables/{table}{?limit}`
  returns the bounded preview of a declared table, and answers a table the run
  does not declare as `not_found`.
- `mosaic pipeline verify` compares each declared table. A table missing from
  the new fit or from the stored run makes the step `error`, and the reason
  names the file and the side. An `evaluate-labels` step whose report compares
  nothing is `error` only when its `confusion.parquet` compares nothing too.
- `evaluate-labels` declares `confusion.parquet`.
- A definition that declares tables is stored in sidecar format version 2,
  which an earlier toolkit refuses to read. Every other definition stays at
  version 1.
- `ArtifactPreview` keeps its JSON keys and values. Its keys come in a new
  order.

### A feature run's workers read an overlapped step's input

No run id or output moves. A feature run's workers read the input of a step run with
`overlap_frames` and the inputs of its neighboring entries, window the neighboring
entries by frame and trim the output to the entry's own frames, as they read every other
entry's input. The cross join is the one shape whose input the run still reads in its
own process, and it computes in threads whatever the mode. In process mode the
overlapped table no longer crosses to the worker, which cuts the bytes sent to each
worker per entry from the table's size to a description of the load: in the overlap
section of `benchmarks/step-cost/README.md`, from 2,248,545 bytes to 2,475. A
neighboring entry's input that cannot be read ends the run with its error, as before. An
entry without pair rows is recorded as lost with the same error type and message, and
the run goes on. A neighboring entry without pair rows gives no context, as before.

A process worker's base subtracts no table, because a run hands a process worker no
table.

In that bench a process run of 160 entries with 8 workers had a cold wall of 12.62 s and
12.36 s after the change, against 13.55 s and 13.36 s before, in two pairs of runs in
either order. The run's process used 9.2 s and 9.0 s of CPU where it used 13.4 s and
13.0 s, and a worker's mean CPU rose from 83.0% and 78.8% to 104.0% and 102.0%. In
thread mode the cold wall of the step rose, from 10.88 s to 13.39 s in the first pair
and from 10.65 s to 13.70 s in the second. The bench does not explain the rise. Where
the wall matters, run an overlapped step with `--parallel-mode process`.

The `entry_end` measures of an overlapped entry shift as those of the other shapes did
("a feature run's workers read each entry's input"). Its flight starts at its dispatch,
so at most the worker count of entries are in flight at once, and its `apply_seconds`
contains its load and its neighboring entries' loads. A process worker's peak and
growth contain them.

## 0.27.1: stock weights from MOSAIC_PRETRAINED_DIR

`MOSAIC_PRETRAINED_DIR` names a folder of stock weights, so a training run on a machine
without network access starts from a stock base model. The folder holds Ultralytics
assets under `ultralytics/<asset name>` and torch.hub checkpoints under
`torch/hub/checkpoints/<file name>`. mosaic reads it and never writes to it.

`train-pose` and `train-points` read a bare `.pt` model name from `ultralytics/`. Every
tool subprocess finds the checkpoints through symlinks that mosaic creates in its torch
home (`TORCH_HOME`, else `$XDG_CACHE_HOME/torch`, else `~/.cache/torch`), which carry
the ImageNet weights of a SLEAP backbone and the animal-pose weights of a Lightning
Pose backbone. A file that the folder lacks fails the run before the tool starts, with
`PretrainedWeightsMissing`, error kind `unavailable`, naming the variable and the
missing file. `train-sleap` checks the backbone that its config and overrides end up
with, and `train-litpose` the two animal mmpose backbones. Unset, every request, run
environment and file is as before.

No identifier moves. A run's id records the model name, as before, and not the path it
resolved to.

## 0.27.0: entry-key joins, tag identity and a path map from the environment

### A path map from the environment

No identifier moves. The environment variable `MOSAIC_PATH_MAP`, a JSON object
of recorded prefixes mapped to the prefixes where this machine mounts the same
storage, repairs an absolute path that does not exist as recorded: an index
cell, a root, a source or a link. Every dataset open applies it, including a
run's workers. A path written outside the dataset keeps the recorded prefix. A
malformed value raises `PathMapError`, which names the variable. mosaic-queue
exports it from a site's `data_root_map`.

Breaking: `Dataset.remap_roots` merges its pairs with the map in place and no
longer rewrites `Dataset.roots`, so a `save()` no longer writes the mapped
prefix into `dataset.yaml`. `Dataset.get_root` returns the mapped root only when
the recorded root does not exist, and uses an existing recorded root as written.
Before, `remap_roots` rewrote every matching root unconditionally, so a caller
of `remap_roots({"/old": "/new"})` while `/old` exists now keeps reading `/old`.
A caller that read the mapped root from `Dataset.roots` after `remap_roots`
reads it from `get_root` now.

### Entry-key join and tag identity

`FEATURE_IDENTITY_SCHEME` is `"7"`, and each new run root records it. The first read of
each dataset after the upgrade rebuilds its inventory cache. Run
`mosaic reconcile --apply` once. It refreshes the marker of every feature run whose id
it confirms and marks each entry written before this release that the entry-key join
merges differently. Status then reports the step of a marked entry as due.

A step whose inputs both have `bin_start`, `bin_end` or `arena` joins on them: its
output has no `<key>__<n>` copy of the key, and rows whose keys differ between the
inputs do not match. Each entry records the keys it joined (`consumed_summary_join`). A
run recomputes an entry that the new rule merges differently once in any case. A rerun
of an older multi-input run, of some entries or all, leaves its marker below `"7"`.
Reconcile then still marks the entries outside the rerun, and the reconcile pending note
that status prints stays until `mosaic reconcile` writes the marks. A joined summary key
that is empty (NaN) on a side refuses the merge.

Every `sequence-tag-columns` run id and each run downstream of one moves. The feature is
at version `0.2`, and its tag term digests the definitions of the named tags (each name
and its type) without the saving dataset's `origin_uuid`. `_label_revisions` hashes the
sorted `[key, digest]` pairs of the label series revisions read, with no origin. Two
datasets that hold the same tag definitions mint one run id. Each such run computes once
under its new id, and the old run roots stay until a cleanup removes them.
`mosaic reconcile` reports such a run as `identity_shift_recompute`, with the reason
that its tag term was digested over the tag values, and moves neither it nor the runs
that read it.

The output of `sequence-tag-columns` over tracks is unchanged where the tracks have no
`arena`. The step reads any input, a `sequence-aggregate` summary or a pair table as
well as tracks, and copies the input's `frame`, `time`, `group`, `sequence`, `id`,
`id1`, `id2`, `perspective`, `arena`, `bin_start` and `bin_end` where it has them. The
output gains `arena` over tracks that have it. Over an input without `id`, a summary for
example, it has no `id` column. A plan refuses a field named like a key column that the
input guarantees, such as a tag called `arena` over tracks with `arena`, and cautions
where the input may have it. The run fails each entry whose input has such a column.
Rename the field in `field_renames`.

A tag value is not part of any run id. Each entry's row records the digest of its values
of the named tags (the `tags` composition of `consumed_composition`), and `params.json`
records the named tags and the revision read under `_scope.tag_read`. A tag edit
recomputes only the entries whose values of the named tags changed, compared with the
latest revision of the dataset that saved the tags the run read, and the entries that
read them downstream. Status and a plan report those entries as drifted, and a fit that
read them is fitted again. Changing the type of a named tag moves the run id. A feature
that reads tags declares `tags` in `consumed_roots`, and a plan refuses one that does
not. `mosaic pipeline verify` skips a fit whose tag values changed until the step runs
again, then refits it from the revision its run recorded, and a tag import does not make
it report a difference (`test_verify_after_a_tag_import_reports_no_false_differs`).

Joins that are legal:

- Inputs that share no alignment column join on the summary keys that both have, or by
  the entry where one side names nobody (none of `id`, `id1`, `id2`). A binned
  `individual-aggregate` beside a binned `sequence-aggregate` joins on the bins, and
  without `bin_s` the recording's row joins every individual's row, as in a
  `derive-columns` step that reads both. A per-frame table beside a per-entry collective
  joins by the entry, and so do two unidentified tables where the one without bins or
  arena has one row.
- An individual-level input widens onto pair rows on `id` plus the summary keys both
  sides have where the two share no frame or time.
- The side that is repeated has one row per key, and a row of the other side with no
  row for its key refuses. An unidentified table with a summary key that the other
  input lacks refuses, since its value cannot be repeated onto rows it does not
  describe.

A step that joins an unidentified input fails an entry where that input holds no rows
while another loaded rows and the input shares no frame or time with the inputs that
loaded rows, with `BroadcastRowsMissing`, a sibling of `PairRowsMissing` under the new
base `EntryRowsMissing`. The run is partial, a fit skips the entry, and a run whose
input is empty at every entry raises `AllEntriesFailed`. An entry that an earlier
partial run wrote while that input was empty is served from the cache, since its
recorded and current cells are both blank, where the new rule would fail it with
`BroadcastRowsMissing`. Run such a step again with `overwrite` to recompute it.

A step that widens individual inputs onto pair rows fails an entry where an
individual-level input holds no rows while the pair input does, with
`IndividualRowsMissing`, the counterpart of `PairRowsMissing` under `EntryRowsMissing`.
That entry was written without the input's `<column>__id1` and `<column>__id2` columns
before, so the run's entries held mixed schemas. It is partial in the same way.

`iter_manifest`'s `on_pairs_missing` is `on_rows_missing`, and the `skip_pairs_missing`
helper is `skip_rows_missing`, with no alias. The callback receives either error.

`mosaic reconcile` marks a row as `legacy:<keys>` before it raises the run's marker.
It blocks a run whose inputs it cannot read as `unresolvable_pre_provenance`, and a run
or variant whose new address is taken as `identity_shift_recompute`, with no move
recorded. Each backup of an index has a unique name.

Validation reads each join from the columns the inputs declare. It refuses an
unidentified input with a summary key that the other input cannot have, where the other
input names an individual or has bins or an arena. It cautions where the join by the
entry takes a table that sets `subgroup_col` (the run decides by rows, and accepts the
join where the other side has one row) and where an `as-input` step takes its level from
an input that names nobody. The merged input names summary keys as the merge joins them.
The built-in catalog's `tracks` declaration lists `arena` as conditional, which shows in
its wire form, and a step that needs `arena` from the tracks is a caution, where it was
a problem.

### Position columns of the pair interaction filter

No run id moves. `pair-interaction-filter` gains `position_columns`, the two
columns, x then y, that its distance check reads, as `["X#head", "Y#head"]` for the
head point a TRex track keeps beside its body centroid in `X`/`Y`. A table that
lacks either column is refused, with no fallback to `X`/`Y`. The field is refused
beside `pose_head_index` or `use_pixel_coords: false`. While it is unset it is left
out of the run's identity, so every existing run of the feature keeps its
identifier and its version `0.3`; a run that sets it has an identifier of its own.
The description of `use_pixel_coords` now states what an unset `pose_head_index`
reads: `x_pixels`/`y_pixels` where the table has them, and `X`/`Y` where it does not,
without a message. That behavior is unchanged.

### Scan provenance and sequence names

No run id moves. `tracks_raw/index.csv` gains a trailing `companions` column,
which lists the files beside a raw file that its converter may read, each with
its size, modification time and checksum, and is blank for a converter that
lists none. An older index reads as if every cell were blank. The two Tracktor
converters list the other Tracktor table of the pair. A changed, new or removed
sibling now marks a conversion stale. The first scan after upgrading adds those
siblings to their sequences' `tracks_raw` compositions. Their conversions then
run once more under unchanged run ids, with identical tables, and the features
above them recompute once. A sequence whose converter lists no companion keeps
its composition.

`sequence_path_pattern` names a tracks or labels source's sequences from the
folders of each file (`mosaic sources add --sequence-path-pattern`). A manifest
that declares it is written at version 7, which older code refuses to open. A
manifest that declares none is written at the version it was before.

A scan now refuses two files of a format that does not merge several files into
one sequence when they name one entry, before it writes anything. A conversion
keeps the first file of an entry and drops the other without a message. The
refusal covers sequences named from the file stem too. A scan that used to
succeed may now stop. Name the files differently, narrow the source's patterns,
or name the sequences from their path. Formats that merge several files into a
sequence, a promoted correction and rows that name no sequence, such as those of
a source with `multi_sequences_per_file`, are exempt. A promotion now refuses
several files for one entry of a format that does not merge several files into
one sequence, CalMS21 and the window formats included, in a dry run too, because
they convert into one variant that keeps one of them.

A promoted correction of a format that does not merge several files into one
sequence, such as Tracktor or SLEAP, now converts into a variant of its own.
Before, it and its upload wrote one variant and one of them was lost. After a
promotion and a conversion, an entry then has two variants, and a run that names
no tracks variant refuses it (`AmbiguousTracksVariant`) until the run names one.
A dataset whose corrections of such a format were converted with `--overwrite`
may hold a corrected table in the upload's variant. Run
`mosaic convert-tracks --overwrite` once, with the `--params` that conversion
used, to restore the upload's tables. Then recompute each feature above those
entries, chained features included, with
`mosaic run --feature <slug> --tracks-run-id <variant> --overwrite`
(`mosaic pipeline run` reuses cached runs). The restored tables keep their
compositions. The features computed from the corrected tables stay current until
recomputed.

`mosaic scan --checksum-workers N` reads the checksums of tracks and labels
files, and of the files beside them, in N threads. It defaults to 1 and changes
no row, digest or output.

### A feature run's workers read a pair-filtered step's input

No run id or output moves. A feature run's workers read the input of a step with a
nearest-neighbor pair filter and build the filter themselves, as they read every other
entry's input, except with overlap or the cross join, which the run's process still
loads. A pool thread builds the neighbor lookup from the run's dataset, and a process
worker from the dataset it opens without creating any of its roots. In process mode the
filtered table no longer crosses to the worker, which cuts the bytes sent to each worker
per entry from the table's size to a description of the load: in the pair-filter
section of `benchmarks/step-cost/README.md`, from 5,901,990 bytes to 2,301. A neighbor
table that cannot be read ends the run with its error, as before. An entry without pair
rows is recorded as lost with the same error type and message, and the run goes on. In
that bench the thread-8 wall of the step was 0.96 s longer in the first pair of runs and
0.28 s shorter in the second, within the spread of the run order.

The `entry_end` measures of a pair-filtered entry its worker loads shift as those of the
other shapes did ("a feature run's workers read each entry's input"). Its flight starts
at its dispatch, so at most the worker count of entries are in flight at once, and its
`apply_seconds` contains its lookup and its load. A process worker's peak and growth
contain them.

### SLEAP every frame and the recorded frame count

No run id moves. `sleap_analysis_h5` takes `keep_empty_frames`, whose default keeps
today's table and its variant. Set to true, every track has a row on every frame of the
file, with NaN where it is absent, and the variant gains a term. Every conversion of a
converter that counts its file's frames records `frames_read` in the tracks index,
SLEAP's among them. `mosaic measure-tracks --apply` fills a SLEAP conversion's cell from
its source and keeps it while the source holds that count. It used to clear it.

### MotionMapper wavelet method

No run id or output moves. `pair-wavelet` and `individual-wavelet` gain `method:
motionmapper` with `omega0`, which computes the log amplitude of the normalized Morlet
wavelet of Berman et al. (2014) and writes it as float64. It refuses a `wavelet` other
than the default, which the Morlet wavelet of `omega0` replaces, and its runs have
identities of their own. The `pywt` default is unchanged.

### A feature run's workers read a widening step's input

No run id or output moves. A feature run's workers read the input of a feature
that widens individual-level inputs onto pair rows, as they read every other
entry's input, except with overlap or the cross join, which the run's process
still loads. In process mode the widened table no longer crosses to the worker,
which cuts the bytes sent to each worker per entry from the table's size to a
description of the load: in the widening section of
`benchmarks/step-cost/README.md`, from 18,146,565 bytes to 2,429. An entry
without pair rows is recorded as lost with the same error type and message, and
the run goes on. In that bench the thread-mode steps before the stack ran 12 to
13 s slower, because up to eight pool threads run the pandas merge at once
beside an `apply` that holds the GIL, which "Multi-input loads in pool threads"
in the same README measures. The code takes no lock. Run a feature whose `apply`
holds the GIL with `--parallel-mode process`.

The `entry_end` measures of a widening entry its worker loads shift as those of
the other shapes did ("a feature run's workers read each entry's input"). Its
flight starts at its dispatch, so at most the worker count of entries are in
flight at once, and its `apply_seconds` contains its load. A process worker's
peak and growth contain its load.

### Registered features for recurring definitions

No other run id or output moves.

- `pair-world` moves to version 0.3 and writes its measurements as float64 where 0.2
  rounded them to float32, so a `bearing` of straight behind is exactly `-pi`. Its run
  ids change with the version: the `0.2-` prefix becomes `0.3-` and the hash stays the
  same, so a run of 0.2 is not reused.
- `derive-columns` is a new feature that appends columns computed from row arithmetic
  over its input's columns, such as `speed * 30 / 100`. It refuses an output name equal
  to `pi`, `nan` or `inf`. No existing run id changes.
- `frame-aggregate`, `sequence-aggregate` and `individual-aggregate` gain the
  `first_pass` aggregation and its `order_col` option. Their run ids stay while
  `first_pass` is not in `aggs` and `order_col` is unset or `time`.
- `frame-aggregate`, `sequence-aggregate` and `individual-aggregate` accept a list of
  columns in `subgroup_col`. Their run ids stay while `subgroup_col` is unset, one
  column or a list of one, and only a longer list is a new run.
- A step that names several columns in a list param, such as `subgroup_col`,
  `keep_columns` or the aggregates' `columns`, now needs every one of them in its
  input, and a recipe whose input lacks one is refused when it is planned. A column
  the input lacked used to pass the plan whenever another listed column was present.
  The `cols` of `individual-wavelet` and `pair-wavelet` still need only one.
  `scale-to-cm` and `scale-to-bl` check `columns` the same way, and `arhmm`,
  `extract-templates`, `extract-labeled-templates` and `temporal-stack` now check
  theirs at plan time instead of failing each entry. `scale-to-cm` and `scale-to-bl`
  refuse an empty `columns` list, which failed every entry.
- `frame-aggregate`, `sequence-aggregate` and `individual-aggregate` gain the `subsets`
  option, a mapping of names to filters that adds a `subset` key column after the
  subgroup columns. Their run ids stay while `subsets` is unset.
- `frame-aggregate` and `sequence-aggregate` read every row under `pairs: auto` when
  `subsets` is set or a `value_bins` column is not declared symmetric, as they do when
  `filter_expr` is set.
- `neighbor-delta-response` gains `x_col`, `y_col`, `delta_response`, `reference_cols`,
  `response_cols` and `partner_cols`: other position columns, a vector per focal row as
  the frame of the offsets, projections of the focal's response and the neighbor's
  vector on it, and a switch that skips the windowed delta. Its run ids stay while they
  are unset, and the step's output is unchanged. A plan's message for a missing delta
  column now says it is written when `delta_response` is set.
- `neighbor-delta-response` gains `neighbor_columns`, other columns written for the
  focal as `<column>` and for the neighbor as `neighbor_<column>`. Its run ids stay
  while the list is empty, and the step's output is unchanged.
- `frame-aggregate`, `sequence-aggregate` and `individual-aggregate` gain `value_bins`,
  bins on the values of numeric columns that add a `<column>_bin` key column after
  `subset`, and `dense`, which writes every bin. Their run ids stay while `value_bins`
  is unset and `dense` is false. An `edges` list or generator is capped at 10000 edges.
- `frame-aggregate`, `sequence-aggregate` and `individual-aggregate` gain the `circmean`
  and `circstd` aggregations for angles in radians. Their run ids stay while neither is
  in `aggs`.
- `frame-aggregate`, `sequence-aggregate` and `individual-aggregate` gain the `quantile`
  aggregation, with `quantiles` and `quantile_method`, which write a column
  `<column>_quantile_<text>` for each quantile. Their run ids stay while `quantiles` is
  unset and `quantile_method` is `linear`.
- `frame-aggregate`, `sequence-aggregate` and `individual-aggregate` now refuse a
  `quantile_method` other than `linear` without `quantile` in `aggs`, and a
  `keep_columns` or `subgroup_col` entry named like a column an aggregation writes
  (`x_mean`, `x_quantile_50`), which the aggregation used to overwrite without a word.
- `track-coverage` is a new feature that counts, per entry and arena, the frames where
  animals are present under rules over columns, and the gaps between them. It refuses a
  null arena. No existing run id changes.
- `collective-motion-metrics` gains `hull_perimeter`, which writes the perimeter of the
  convex hull of each group's finite positions in id order under every `area_method`.
  Its run ids stay while `hull_perimeter` is false.
- `body-length` gains `statistic` (`median`, `mean` or `percentile`, with `percentile`),
  `per` (`id` or `sequence`), `dimensions` (2 or 3) and `segment_statistic`, and now
  accepts world-frame tables (`mosaic_world_v1`) with `dimensions: 3`, where it
  measures the chain in 3D. With `source: keypoints`, a world-frame table under
  `dimensions: 2` fails its entry naming `dimensions: 3`. `dimensions: 3` and
  `segment_statistic` are refused with `source: column`, which reads no keypoints. Its
  run ids stay while the options are unset.
- `roi-occupancy` gains `center_angle` and `angle_center`, which add the columns
  `arena_center_angle` and `arena_center_angle_step`, and its `rois` may be empty when
  `center_angle` is set. Its run ids stay while `center_angle` is false and
  `angle_center` is unset, and an existing recipe's output is unchanged.
- `movement-smooth` gains `rolling_edges`, whose `zero_padded` value computes the
  rolling mean as `np.convolve(x, np.ones(window) / window, mode="same")` in float64
  without importing `movement`. With that value it refuses `fps` and a `polyorder` or
  `savgol_mode` off its default. Its run ids stay while `rolling_edges` is
  `min_periods`, and the output of the `rolling` and `savgol` paths and of
  `movement-filter-interpolate` is unchanged.
- The MCP tools' `limit` takes up to 150 where it took 100, so one page of
  `describe_step_types` still lists every registered step type.

### Features that read only results compute in every track space

No run id or output moves. The catalog's `track_spaces` (`describe_step_types`,
`mosaic features list --track-space`, the editor catalog's `declaration.track_spaces`)
now lists `world_m` for nineteen features: `arhmm`, `attention-target`,
`evaluate-labels`, `extract-labeled-templates`, `extract-templates`, `fit-label-map`,
`global-kmeans`, `global-scaler`, `global-tsne`, `global-ward`, `individual-wavelet`,
`lightning-action`, `pair-wavelet`, `probability-ensemble`, `sequence-classifier`,
`smooth-probabilities`, `temporal-stack`, `tune-threshold` and `xgboost`. A step type
that interprets no coordinate was listed under the two planar spaces only, because a
feature that declares nothing computes there.

Seventeen of them take the results of earlier steps and no tracks, and a feature of that
kind is never refused for a track space, so only its catalog listing changes. The two
wavelets also read tracks directly, so a plan over `mosaic_world_v1` tracks no longer
refuses a wavelet that reads them, and a `Z` column is one more series to it.

`global-identity-model`, `global-identity-embedding` and
`global-identity-dinov2-temporal` declare the planar spaces they already had, since they
fit on crop images cut in pixels, and their catalog listing does not change.

### Installed track converters

No run id moves. An installed converter's variant is minted as a built-in's,
from the converter's `version` and params, and the goldens do not change.

A package can declare a track converter in the `mosaic.track_converters`
entry-point group, and the command line, a queue's workers and mosaic-api find
it wherever it is installed. The entry point's name is the converter's
`src_format`, a namespace and a name joined by `__`, which no built-in format
contains. An entry point that collides with a built-in or another entry point,
breaks the rule, names a class with another `src_format` or an unreadable
`version`, or fails to load is refused and recorded, and the built-ins keep
working. A recipe that names a format that is not installed fails planning with
a message that names it. A converter package's tests call
`mosaic.core.track_library.conformance.converter_problems` on its classes,
which returns one sentence for each way a class breaks the converter contract.

`register_track_converter` refuses a format that a class of another module or
qualified name holds, where it overwrote the registered class. A class of the
same module and name replaces it, so a notebook cell run again keeps working.

`tracks/index.csv` gains a trailing `converter_distribution` cell, the
installed package and its version as `<name> <version>`. It is blank for a
built-in converter, and an index written before it reads as blank. It is
provenance and enters no run id.

### 3D `pair-posedistance-pca`

No run id or output moves. `pair-posedistance-pca` has a `dimensions` param, 2 by
default. `dimensions: 3` reads `poseZ{k}` as well and measures the distances between
keypoints in 3D on a world-frame table. A model fitted at `dimensions: 3` records its
axes, so the feature refuses to apply it at `dimensions: 2`, and a model fitted before
the param existed is applied at 2 only.

The feature now accepts every track space. At `dimensions: 2`, a world-frame table fails
with a message that names `dimensions: 3`, where a plan refused the table as
`schema_family_mismatch` before. A fit fails the run, and a step that applies a `model`
fails each entry. The failure comes when the step runs, not when it is planned. At
`dimensions: 3`, a planar table fails with a missing-columns error that names the
`poseZ` columns.

### The s-DANNCE track converter

No existing run id or output moves, and `zebrafish_3d_workflow_csv` is
unchanged. A new track converter, `sdannce_mat` (version 0.1), reads the `.mat`
file of the social s-DANNCE rat dataset (Klibaite et al. 2025) into
`mosaic_world_v1`. A file is a MATLAB v5 MAT-file with one `sdannce` struct.
The converter reads `m1` and `m2` (`(frames, 3, 23)`, millimeters), `ratint`,
`ratp_int` and `issoc`, and writes the base columns of the schema: `frame`,
`time`, `id`, `X`, `Y`, `Z`, `group`, `sequence` and `poseX/Y/Z{k}`. The
cluster labels, the embeddings and the recording metadata stay out of the
table. `RAT23_KEYPOINT_NAMES` in `core/track_library/sdannce.py` lists the 23
keypoints for a feature's `keypoint_names`.

Its params are `meters_per_unit` (default 0.001), `axes` (default
`["x", "y", "z"]`, a proper rotation, so a reflection is refused at
construction), `fps` and `fallback_fps`. The file records no frame rate, so a
table is timed as SLEAP and the zebrafish converter time one: `fps`, else the
entry's measured media rate, else the dataset's `fps_default` (the published
files run at 50 Hz), else `FrameRateUnknownError`.

`id` is the animal's `ratint` number, and the converter declares
`carries_tracklets`. A social file gives two animals, `m1` under `ratint` and
`m2` under `ratp_int`, and a lone file, whose `m2` is empty, gives one. The
release publishes a dyad session once for each focal animal, with `m1` and `m2`
swapped, so index one file per session. Every animal has a row on every frame
of its array, an all-NaN animal-frame included, with its NaN keypoints kept.
`X`/`Y`/`Z` is the mean of the keypoints with all three axes on that row, and
NaN where none has. Rows are sorted by `frame`, then `id`.

The converter refuses a v7.3 (HDF5) file with the command that saves it again,
a file that is not a MAT-file or has no `sdannce` struct, an `m1` or `m2` that
is not a float array of `(frames, 3, 23)`, a file whose `issoc` disagrees with
`m2`, a full `m2` with an empty `ratp_int`, and equal `ratint` and `ratp_int`.
It reads the rat cohorts, and files of the dataset's mouse cohort are
unchecked. It loads a file with `scipy.io.loadmat` and no memory bound, unlike
the loaders of `core/track_library/safe_load.py`.

The axes validator, the unit and axis transform and the table rows of a 3D
converter move into `core/track_library/world_frame.py` (`WorldAxes`,
`to_world`, `animal_columns`, `stacked_table`), which both 3D converters import.

### Process workers build the feature once

No run id or output moves, and no feature `version` changes. A feature run's process
workers build the feature at their first entry and apply every entry they are handed
with that instance, as a run in threads does. They built it again for each entry, and
the run sent the build's arguments with each one. A build that fails costs its entry,
and the worker builds again for its next. The bench (`benchmarks/step-cost/README.md`,
"Workers built once, before and after") shows the bytes sent to the workers per entry
falling from 2,294 to 2,067, a build of about 1.9 s per worker that its first entry
contains, and the mean `apply_seconds` over all entries about the same, 0.222 s before
and about 0.202 s after. The workers' mean CPU stays near 102%.

The entry whose worker built the feature for it contains the build in its
`apply_seconds` and its flight, and its `entry_end` event records `build_seconds`.
`EntryMeasure` and `EntryCost` declare it as an optional last field, `None` for an entry
whose worker found the feature built or that ran in the run's own process, and the event
leaves it out then.

A stop signal to the process group no longer kills a feature run's process workers. They
finish the entries they hold while the run's process lives. A run that cancels on the
signal (`mosaic run` and the pipeline driver), or that raises `KeyboardInterrupt` on
SIGINT, records those entries and ends `cancelled`, where it lost them. A SIGTERM to a
run without the cancel handler ends its process, and its workers end with it. A second
signal to a process with the cancel handler kills the workers, and so does a second
interrupt that abandons the settle in a notebook. A worker that dies stops the others,
whether other calls are in flight, the pool is idle or the worker was the last one
started, so the run's process ends promptly.

A cancel that arrives while a run's last entries are in flight, in threads or in process
workers, ends the run `cancelled` with every row recorded, where it ended `finished`, or
`partial` with failed entries.

A feature that declares `close()` runs in threads when process mode is asked, as a
feature that defines `set_scope` does, because a worker keeps its instance for the
pool's life and nothing would close it.

### The Live Mouse Tracker rebuild op

No released identifier moves. Every existing op keeps its version and its run ids.
The new `rebuild-lmt-events` op starts at version `0.1`.

This release reads Live Mouse Tracker databases: the `lmt_sqlite` track converter
(`lmt_v1`, pixels) and the `id_tags` and `lmt_events` label converters.
`mosaic convert-labels` runs them with `--source-format lmt_sqlite`. The `lmt_events`
vocabulary holds 67 event names, among them every name that the default builders of
lmt-analysis write.

The op copies each `lmt_sqlite` raw file into the dataset and rebuilds its events on
the copy with lmt-analysis, in an environment the user builds. A dataset's manifest
gains the root `_tracking/rebuild-lmt-events/`. `lmt_sqlite` and `lmt_events` take the
optional `rebuild_run_id`. Left unset, they read the raw file. An `lmt_events` file
then holds the keys `rebuild_run_id` and `lmt_analysis_commit` as empty text.

`RetentionClass` gains `rebuild`, and `sweep-tracking` gains `--rebuild-days`, with a
default of 14 days. `ToolReads` gains `none`, for a root whose op reads no media. The
step-type declarations of tracking ops read `reads_media` from the root's `reads`, with
the same value for every existing op.

### Example downloads and Claude Desktop registration

No run id or output moves. `mosaic examples list` and `mosaic examples fetch` download
the example datasets of the notebooks from Hugging Face, verify them and unpack them
into `~/mosaic-examples/<name>/`, and `mosaic agent install --desktop` registers
`mosaic agent serve` in Claude Desktop's configuration file, with `--desktop-config` and
`--trust-pickled-files`.

The notebooks fetch through `mosaic.examples`, so they no longer need `huggingface_hub`,
and their download directory moves from `~/mosaic-examples/<name>-example/` to
`~/mosaic-examples/<name>/`. The notebooks do not adopt a download in the old directory:
they download again into the new one, and the old directory can be deleted to free its
space. The `calms21-template` notebook joins its labels on the `perspective` column as
well, so each pair row keeps its own label.

`mosaic pipeline cleanup` and `mosaic pipeline retire` print sizes in decimal units (1
MB is 1,000,000 bytes), as `mosaic examples` does, where they printed powers of 1024
under the same unit names.

### `id-tag-columns` attaches text and other non-integer values

No run id moves, and `id-tag-columns` keeps version `0.1`. The feature now
attaches a NumPy string, float or bool as it is stored. It used to convert
every NumPy value to `int`: a string raised and dropped the entry's tags, a
numeric-looking string such as `000004395862` became `4395862`, a float was
truncated, and a bool became `0` or `1`.

Only a file written by a direct `save_id_labels` call with NumPy values
changes. `convert_id_tags_from_csv` stores Python scalars, so its files, the
archived guppies analysis included, give the same output. A cached run over a
NumPy-valued file keeps its earlier output until it is rerun with
`--overwrite`.

### A feature run's workers read each entry's input

No run id or output moves. A feature run's workers read each entry's input
themselves, in every mode, except for overlap and the cross join, which the
run's process still loads. In process mode the input no longer crosses to the
worker, which cuts the bytes sent to each worker per entry from the input's size
to a description of the load: in the step-cost bench, from 2,162,061 bytes to
2,294. An input that cannot be read still fails the run with the same error.

An entry's `entry_end` measures shift for an entry its worker loads. Its flight
starts at its dispatch, so at most the worker count of entries are in flight at
once, and its `apply_seconds` contains its load. A process worker's peak and
growth contain its load. The `started` event of a run-log records
`mosaic_version`, which separates the sizing records of this engine from those
of an earlier one.

### A feature run's workers write each entry's output

No run id or output moves. A feature run's workers write each entry's output
themselves, in every mode, and the run records the output's row once the worker
reports it written. In process mode the output no longer returns to the run's
process, which cuts the data sent back from each worker per entry from the
output's size to a short report: in the step-cost bench, from 2,449,668 bytes
to 334 bytes. An error writing an output still fails the run.

An output can now be on disk without an index row when the run's process is
killed (SIGKILL or the out-of-memory killer) after a worker wrote it, when a
second interrupt leaves thread workers, or process workers interrupted through
the parent alone, running, or when a process worker is killed or interrupted by
a signal to the process group after writing it. A rerun serves such an output
without computing it again when nothing records what it was made from. A
process worker killed while it writes (by the out-of-memory killer or a SIGTERM
to the process group) leaves a hidden temporary file in the run's directory,
which no reader takes as output.

A process entry's worker peak and growth now include its write, and the run's
memory sample after a process entry no longer holds its output.

### A feature run that stops early records the entries in flight

No run id or output moves. A feature run that stops early, on a cancel, an
interrupt or an error, now waits for the entries its workers are computing and
records their outputs, so a rerun does not compute them again. Stopping takes
as long as the slowest entry in flight, and a notebook interrupt in thread mode
returns after them; in a notebook or the Python API, a second interrupt stops
without them. A process worker that dies no longer drops the outputs of entries
that finished just before it. Process workers that a signal to the process
group reaches, such as a terminal's Ctrl-C, a notebook's interrupt in process
mode or a group cancel, still lose their entries in flight.

### A run's CPU figures count a process from when the run first sees it

No run id or output moves. A run's CPU figures count a process from the moment
the run first sees it, and a worker is seen as soon as its pool starts it. On
macOS they now count the CPU of reaped child processes, as on Linux. A run
spends less fixed time on each entry. A subprocess that a feature starts is
missing from the memory figures for up to half a second after it starts, and
the CPU it uses before the run first sees it is not counted.

### A fit whose inputs changed is fitted again

No run id, golden file or feature `version` moves. The record, the digests and
`_fit_references` are recorded and not hashed, and `FEATURE_IDENTITY_SCHEME` stays.

A fit step whose inputs changed since it was fitted is fitted again under its run id the
next time it runs: a training entry converted again from changed sources, a declared
root or an upstream run moved under one, a training entry gone from the dataset, or a
fit it reads fitted again. The entries of the fit and of every step that reads it
recompute. `fit_scope.json` gains `fit_inputs` (the cells of each entry the fit read),
`execution_id` (the attempt that fitted) and `via[].state_digest` (the digest of each
fit it read), and `params.json` gains `_fit_references`. A fit saved without
`fit_inputs` is served, with one warning that names `--refit`.

`refit` (`--refit` on `mosaic run`, `mosaic pipeline plan`, `submit` and `run`,
`Request.refit`, `Pipeline.run(refit=...)`) fits a step again on request, once per
request, while `overwrite` keeps its meaning and does not fit. `mosaic run --refit` is
refused with `--kind`, `--probe` and `--step-entries`. `execute_step` fits a step that
the request names, whichever driver runs it, and `step_argv` omits the flag. A request
file without `refit` reads as before, and `plan_fingerprint` adds the key only when a
refit is due or asked.

`consumed_model_state` records one part per fit a row reads (`model`, `templates`,
`label_map`, `init_from`, `decision_threshold`) and a `_state` part for the state the
run loaded. A bare digest for one part keeps the cell of an apply through `model` alone,
and the other cells recompute once, as do the rows of a fit run. A feature input's part
of `consumed_input_composition` includes the upstream row's `consumed_model_state`. A
fit written again then recomputes the rows below it. `drifted_entries` reports every
entry of a run whose fit drifted.

A refit offers `load_state` an empty directory. It raises `CannotFitAgain` (a
`conflict`, causes `loads_elsewhere` and `wrote_outside_run_root`) for a feature that
loads its state from elsewhere or writes outside its run root. A feature that writes
into its run root during `fit` takes the root from `bind_run_root(run_root)`, and
`feral`, `kpms` and `vame` implement it. A feature that resumes a checkpoint takes
`bind_fit_inputs(digest)`, and `feral` resumes only for the same inputs.
`global-kmeans`, `global-scaler`, `global-tsne`, `global-ward` and `xgboost` clear
`fits` when given a `model`, and the five features that declare `fit_set_pinned_by`
report their training entries as `fitted_entries`.

The plan wire (`PlannedStepWire.refit`) and the inventory wire (`ArtifactWire.refit`)
gain a `RefitWire`, `mosaic inventory show` prints a `Refit:` line, `Pipeline.status`
gains a `refit` column, and the MCP's `plan_recipe` steps include `refit` as one line of
text. A fit stored in a linked dataset is not fitted again from the reading dataset. The
run refuses with the new reason `linked_fit_drifted`, and `--refit` fits it into the
reading dataset. `subset_refused` gains the cause `refit`. `mosaic pipeline verify`
skips a step due a refit and counts it unfinished.

### A feature definition applies its fit through `model`

No existing run id, sidecar or golden file moves. A definition that sets `fits = True`
may declare the params field `model` as `DefinitionModel | None`
(`mosaic.core.pipeline.types`), a reference to one fit run of the definition itself. A
step given a `model` applies that fit and fits nothing, and its `load_state` reads the
state from `artifact_paths["model"]`. A recipe names the fit step,
`"model": {"step": "fit"}`, and params written by hand name the fit's `run_id`. The
declaration check admits `model`, where it refused every reference to another run.

Two errors refuse a reference that leads to no usable fit, each with a `reason`.
`definition_model_missing` has the reasons `unpinned` (no `run_id`, with the fits of the
version in `detail.candidates`), `missing` (no such run) and `unfitted` (the fit has not
saved its state). `definition_model_refused` has `other_feature`, `is_apply`,
`other_version` (another version of the definition made the fit) and `not_loaded` (the
step's `load_state` returned `False`). A fit in a linked dataset is read and compared
through the link. While a link that provides features is unreachable, `missing`,
`unfitted` and `unpinned` without a candidate raise `LinkUnreachableError` instead.

A fit records a digest of the state its `save_state` wrote as the `state_digest` key of
`fit_scope.json`, and each feature row that read a `model` records the digest it read in
the new `consumed_model_state` column of the index, and a row that reads several fits
records several parts, as the entry above says. An apply of a fit written again under
its run id recomputes its cached entries, and `mosaic inventory` and a plan name those
entries as `complete-but-drifted`. An apply row and its fit from before the digest
record none and are served, and the run warns that a rewrite of the fit goes undetected:
remove the run and fit it again to record one. An old row against a fit that records a
digest recomputes once. A `fit_scope.json` raises `FitStateUnreadable` when it is not a
JSON object or its `state_digest` is not a string (`error_kind` `conflict`, `detail`
`feature` and `run_id`), before any entry runs. An apply reads from its fit's run root
only the files `save_state` wrote. A toolkit from before the column drops it when it
rewrites an index, and the next run recomputes those entries once.

## 0.26.0: linked datasets, indexing tables in place and copying a model run root

### Indexing tables in place and copying a model run root

No run id or output byte moves. `index_tracks_variant(ds, run_id, *, std_format,
carries_tracklets)` writes one row of the tracks index for each `<entry key>.parquet`
under `tracks/<run_id>/` and returns their number. It reads the tables and records them
without converting, so it serves a dataset whose tables arrived by copy. A row has the
`producer` that the run id names and the measured counts, and its source, md5, consumed
roots, consumed composition and first frame are blank, as for a conversion whose source
file the dataset does not contain. A rerun replaces the rows by key. It raises
`ValueError` before it writes anything for a run id that is not an op run id, a variant
directory without a `params.json`, a sidecar whose op is not the run id's, a table whose
`group` and `sequence` columns are not the one entry that its file name gives, a table
that fails the strict schema check for `std_format`, and a variant whose rows in the
index record a source, md5, consumed roots, consumed composition or consumed media
composition, as a conversion or a tracker writes them.

`index_labels_variant(ds, label_kind, run_id)` does the same for the `<entry key>.npz`
files under `labels/<label_kind>/<run_id>/` and returns their number. A row has the
`producer` that the run id names, and the `label_format`, the frame count (one past the
last frame, 0 for a file without frames), and the comma-joined label ids and names that
the file holds, and its source, md5, consumed roots and consumed composition are blank.
It raises `ValueError` before it writes anything for a run id that is not an op run id,
a variant directory without a `params.json`, a sidecar whose op is not the run id's or
whose kind is not `label_kind`, a file that lacks one of those arrays or its `group` or
`sequence`, a file whose `group` and `sequence` are not the entry that its name gives,
and a variant whose rows in the kind's index record a source, md5, consumed roots or
consumed composition, as a conversion writes them. A file whose entry key collides with
another entry raises `EntryKeyCollisionError` and no row is written.
`write_labels_rows` is the batch writer of the labels index: it appends the rows of one
kind in one write, and `write_labels_row` calls it with one row.

`copy_run_root(src, dst, *, root_key="models", kind, run_id, dry_run=True)`
(`mosaic.tracking.ops.copy_run_root`) copies a finished trained model's run root from
one dataset into another under the same run id, and appends its row to the
destination's index with the source row's times. Each path cell under the source's
`models` root names the same place under the destination's, and a path cell elsewhere
keeps the path it resolves to. A cell is stored as the destination stores its own
paths, so a path outside the destination is stored absolute. The copied run root holds
a new file, `.mosaic-origin.json`, which names the source dataset's name, uuid and path
and a digest of the copied files. The source's in-flight marker and `.mosaic-train/` are
not copied. A dry run returns a `CopyReport` and writes nothing. A second copy from the
same dataset changes nothing, and the next copy completes one that stopped part way. The
call raises `CopyRefusedError`, whose `reason` names the refusal, before it writes
anything for a dataset without a uuid, a root other than `models`, a kind of prepared
data, a run id of another kind, a run that the source did not finish, a source run root
that is a link, a copy into the same dataset, a destination without a `models` root, and
a run id that the destination holds from another origin. `EXCHANGE_DIRECTORY` moves to
`mosaic.core.pipeline.markers`, and `MODEL_INDEX_PATH_COLUMNS`
(`mosaic.core.pipeline.models`) names the path columns of a `models` index.

### Derived data through linked datasets

No run id or output byte moves. The manifest key `libraries` becomes `links`, and each
link names the kinds of derived data it provides in `provides`: `models`, `features`,
`tracks`, `label-series`, `frames` and `labels`, every kind by default. A manifest that
declares a link is written at manifest version 6, which an older mosaic refuses with
`ManifestVersionError` instead of computing again what the link holds. A manifest
without a link is written at the version it was written at before. A manifest below
version 6 reads its `libraries` as links that provide `models`, and its next save writes
`links` at version 6. A `libraries` key in a version 6 manifest is kept as an unknown
key and resolves nothing.

The Python names and the CLI group follow: `LibraryLink` is `DatasetLink`,
`LibraryMismatchError` is `LinkMismatchError`, `LinkedLibrary` is `LinkedDataset`,
`Dataset.libraries`, `add_library` and `remove_library` are `Dataset.links`, `add_link`
and `remove_link`, `Dataset.linked_libraries` is `Dataset.lookup_order`, and
`ResolvedModel.library_id` and `library_uuid` are `link_id` and `link_uuid`.
`mosaic libraries list|add|remove` is `mosaic links list|add|remove`, and
`mosaic links list --json` emits `{"links": [...]}`. The `model_source` key that a
tracks variant sidecar records keeps its name and its `<id>@<uuid>` value.

`mosaic links add` takes a repeatable `--provides <kind>`, every kind by default, and
refuses a kind that is not one of the six. `mosaic links list` prints a `provides`
column, and its JSON entries carry `provides`. `Dataset.add_link` also refuses a link to
a dataset that records this dataset's `uuid`, and a second link to a `uuid` that a link
already records. `Dataset.resolve_link_path(link)` returns a link's path as an absolute
one, for a caller such as mosaic-api that declares a source's links on a new dataset.

`Dataset.lookup_order(kind=None)` returns the dataset itself, then each reachable linked
dataset in declaration order, as `LinkedDataset` entries whose `link` is `None` for the
dataset itself and whose `link_id` is `""` for it. With a kind, a link that does not
provide that kind is left out before it is opened. A dataset opened through a link
answers its own `lookup_order` with itself alone (`Dataset.opened_as_link`), so links
are followed one level deep. Any `OSError` on opening a link, such as `EIO` from a dead
mount, now reads as unreachable, where only `FileNotFoundError` did before.
`Dataset.unreachable_links(kind=None)` returns the links the last `lookup_order` of that
kind skipped. The warning for an unreachable link names the kinds it provides, and is
printed once while the link stays unreachable.

`Dataset.adopt_raw_rows(source, *, entries=None)` writes a new dataset's `media_raw`,
`tracks_raw` and `labels_raw` index rows to name `source`'s raw files, with each root's
`sequences.csv` holding `source`'s recorded compositions and the dataset-level
`sequences.csv` holding `source`'s labels, and returns the rows written per index.
`entries` names the `(group, sequence)` keys to adopt, every row by default. The adopted
`analysis_derivative_path` and `playback_derivative_path` cells name `source`'s
derivatives, and each row of `source`'s `media/index.csv` that such a cell names is
written into this dataset's, so a copy reads the derivatives in place. Label series
indexes are not written. It refuses with `ValueError`, writing nothing, when no link of
the dataset records `source`'s `uuid` (declare the link first), when `source` has the
dataset's `uuid`, when either dataset's media root is not `media_raw`, and when one of
the indexes it writes already has a row. Under a relative link a cell is stored relative
to the dataset when its file lies inside the directory that the link's `..` steps lead
to and neither the link's path nor the file's passes through a symlink, and absolute
otherwise. Under an absolute link every cell is absolute. A source reached through a
symlink is now stored absolute.

The `transcode` op reuses a derivative that a row's link cell names in another dataset
when the file name equals the one the recipe would write, which is the case for the
cells `Dataset.adopt_raw_rows` adopts, relative or absolute. It then encodes nothing and
writes no link cell and no derivative row. A derivative the source later removes is
encoded into the dataset's own `media/transcode` directory, and the adopted derivative
rows stay.

`tracks_rows(ds)` (`mosaic.core.pipeline.tracks_index`) returns the tracks index of a
dataset merged with those of the datasets it links for `tracks`, keyed on
`(run_id, group, sequence)`, with a `link_id` column that is `""` for an own row. An own
row shadows a linked row of the same variant and entry. The `abs_path`,
`source_abs_path` and `appearance_abs_path` of a linked row are absolute and name the
linked dataset's files. `located_tracks_table(ds, variant, entry)` returns the table
that the merged row of an entry names, and `tracks_variant_location(ds, variant)` the
`tracks/<variant>/` directory of the first dataset that holds it. `list_groups`,
`list_entries`, `get_sequence_metadata` (which gains the `link_id` column),
`query_sequences`, label placement, media routing, frame extents, track compositions and
`tracks_made_with` read the merged rows. A track conversion reports an entry whose
current table a linked dataset holds as `current`, and writes no row or table for it.

The dataset summary, the entry universe of an inventory, `yield_sequences`, the input
sizes of a plan, the raw report, the frame extraction selection, the pose training prep,
the visualization loaders, `mosaic splits`, the MCP `list_sequences` tool, the chained
tracks ops (`resample-tracks`, `assign-identities`), `convert-tracks` plans, the step
preflight, the plan reads, previews and the provenance walk read the merged tracks rows,
so a dataset that links a tracks dataset sees its entries and tables. An op that chains
from a linked variant writes its own variant into the dataset's own `tracks` root.
`PROVENANCE_COLUMNS` gains `link_id`, `""` for an artifact of the dataset. `delete_set`
declines each reached artifact that names a link, with a reason naming the link, and
deletes only the dataset's own, so it writes nothing under a linked dataset.

`DatasetSummary.libraries`, the `libraries` key of `mosaic describe --json` and of the
`describe_dataset` tool's output, is `links`.

`RefusalReason` gains `link_unreachable`, the one addition to the set. It is raised as
`LinkUnreachableError` (`mosaic.core.dataset`), a `Refusal` whose `detail` lists each
unreachable link as `{"id": ..., "provides": [...]}`. `job_context` records the attempt
`failed` with that reason in `error_json`, and a retry once the link opens is the
answer. The training ops (`train-pose`, `train-points`, `train-localizer`,
`train-litpose`, `train-sleap`) reuse a run that the dataset or a dataset it links for
`models` finished, through `linked_training_complete`
(`mosaic.tracking.ops.trained_models`), so a copy whose own index records an unfinished
training of a run that its source finished returns the source's run without training.
When no reachable dataset finished the run and a models link is offline, the op raises
`LinkUnreachableError` instead of training. An own finished run is reused while a link
is offline. `prepare-training-data` and `convert-points` run ids as a training op's data
argument resolve through the same links, and the stored path is resolved against the
dataset that wrote it.

`promote_correction` blocks only on the dataset's own derived artifacts, so artifacts a
link holds do not block a promotion. `Dataset.reconcile` reads only the indexes that
have a reconcilable opener when it looks for paths from another machine, so a copy whose
absolute link is offline no longer skips the pruning or prints the rewrite advice
because of the raw rows it adopted. It names each unreachable link on stderr.

A dataset reads feature runs through the links that provide `features`.
`feature_rows(ds, storage, run_id=None)` (`mosaic.core.pipeline.index`) returns the
feature index of a storage merged with those of the linked datasets, keyed on
`(run_id, group, sequence)` with a `link_id` column. An own row shadows a linked row,
and the `abs_path` of a linked row is absolute. `feature_run_roots(ds, storage, run_id)`
lists each existing run root in lookup order,
`feature_run_file(ds, storage, run_id, name)` returns the first run-level file that a
root contains, and `readable_feature_storages(ds)` lists the storages of the dataset and
its links. `run_coverage(ds, storage, run_id, target)`
(`mosaic.core.pipeline.inventory.scan`) measures a run across those roots. A run that
the dataset and a link each hold in part reads as complete, and a copy serves the
entries of a linked run from its outputs, counted as written and done. A run's fit
state, reports and params are read from the first run root that contains them.

The `read_params` keyword of `upstream_runs`, `TracksVariantWalk` and
`run_tracks_variants` (`mosaic.core.pipeline.inventory.params`) takes a params reader.
`linked_run_params(ds)` finds each node's `params.json` in a linked dataset, and a
caller over bare roots keeps its read of the roots. `delete_set` declines a feature run
or row that a link holds, with a reason naming the link, and deletes only the dataset's
own.

`SeriesRevision` gains `origin_uuid`, the `uuid` of the dataset that saved the revision.
A label series reference without an origin resolves through the dataset's links, and a
copy's first save is numbered after the latest revision that a link holds. A model's
consumed revisions are found in the holder's series rows and then in the reader's merged
rows.

A dataset reads frame runs through the links that provide `frames`.
`frame_rows(ds, method=None)` and `frame_run_file(ds, method, run_id, name)`
(`mosaic.tracking.frame_extraction.frame_runs`) return the merged index and the first
run file that a root contains, for a caller such as mosaic-api. The `abs_path` and a
single-path `video_abs_path` of a linked frames row are absolute, and a JSON array cell
is kept as stored. `video_frames_of` gives an image path that resolves outside the image
root's directory tree, absolute or through `..`, to the dataset whose manifest is
nearest around it, found by `Dataset.open_enclosing(paths)` and
`enclosing_dataset(path)` (`mosaic.core.dataset_discovery`). That owner is opened with
`ensure_roots=False`, and its `uuid` is not checked as a link's is.

The inventory lists the runs, variants, frame runs, label series and models of a
dataset's links, measured over the dataset's target. `ArtifactRecord` gains `link_id`,
the link of the record's `run_root` when the dataset has no run directory for it and
`""` otherwise, and `linked_only`, the present entries that only a link has. Neither is
on the inventory wire. Neither a cleanup nor a retirement is offered a linked run.

`Op.per_entry` declares that one entry's output depends on that entry alone. A plan
leaves the entries that only a link covers out of such a step's scope. A copy that adds
a sequence then tracks or extracts frames for that sequence alone. The four trackers,
`infer-pose`, `infer-points`, `infer-localizer` and `extract-frames` declare it. An op
that reads its whole scope to write any entry, such as `assign-identities`, does not.

`plan_pipeline` reports a plan problem at `where` `link_unreachable` for a step whose
kind an offline link provides. A submission with that problem is refused. A step that a
running request plans again at its start refuses itself alone, recording
`recipe_refused`, and the other steps run.

A dataset reads converted labels through the links that provide `labels`.
`labels_rows(ds, label_kind)` (`mosaic.core.pipeline.labels_index`) returns the labels
index of a kind merged with those of the linked datasets, keyed on
`(run_id, group, sequence)` with a `link_id` column, and the cells of
`LABELS_ROWS_PATH_COLUMNS` (`abs_path` and `source_abs_path`) of a linked row are
absolute. `readable_label_kinds(ds)` lists the label kinds of the dataset and its links.
`select_label_variant_rows` takes each entry's variant from the nearest dataset that
holds a row of the entry, so labels a dataset converts for an entry win over a link's,
and two variants of an entry within one dataset still raise. Ground-truth playback, a
clip reorder's labels check, the summary, previews, provenance, `Dataset.load_labels`,
`load_id_labels` and `get_label_map`, and a classifier's labels read a link's converted
labels, and a conversion step whose variant a link holds plans complete. No run id or
output byte of a dataset without links moves. Playback of an entry with two converted
variants now raises, as the other label readers do.

### A feature that needs its scope computes in threads when processes are asked

`run_feature` with `parallel_mode="process"` computes a feature that defines
`set_scope` in threads. Before, it started process workers that rebuilt the
feature without its scope, so `InteractionCropPipeline` picked a tracks table
for itself and refused an entry that has two tracks variants. The run's
`resources` events record `parallel_mode: thread` for such a step, as the
step's graph run already planned it, and the run prints that processes were
asked and threads were used. No run id or output moves.

### `run_feature` records the outputs it wrote on every exit

An exception that `run_feature` did not list, such as an `OSError` from a full
disk, a failure while loading an entry, `IndexLockTimeout` or `KeyboardInterrupt`,
ended the run without writing the index rows pending for the outputs already on
disk. Up to two seconds of rows were missing from the index, and the run-log
recorded no `entries_written`. Every exit from the entry loop now writes those rows
and records `entries_written`, then raises the same exception. A failure of that
write is attached to the exception as a note and does not replace it. Which
exceptions end a run, the run-log events and the terminal statuses are unchanged.

### A cancelled process-mode run ends `cancelled`, not `failed`

A cancel that signals the process group of a run in process mode, as
mosaic-queue's local backend and the pipeline driver do, kills the workers as well
as setting the parent's cancel token. The run recorded `failed` with
`WorkerProcessDied`, and `read_run_cost` reported `stopped_for_memory`. A pool
that breaks while a cancel is requested now ends the run `cancelled`, through the
cancel path that flushes the rows of the outputs already written. The pool waits
up to two seconds for a cancel request that has not reached the parent yet before
it reports a worker's death. A pool that breaks with no cancel requested is
unchanged: `WorkerProcessDied`, `failed`, and `stopped_for_memory`.

`stopped_for_memory` is therefore false for a cancelled attempt, and a sizing
rule that read such an attempt as an out-of-memory stop sees an ordinary
cancel. The run-log events and the terminal statuses are unchanged. Workers still
take the default action on SIGTERM.

### A process worker ends with the process that started it

A process worker of `run_feature`, of an op that sets `parallelizable`, of
`run_trex_batch` and of `extract-frames` in process mode now exits when the process
that built its pool dies. A caller killed by SIGKILL (the out-of-memory killer, a
node under memory pressure, an expired grace period) ran no cleanup, and a worker
holds both ends of the executor's queue pipes, so it stayed alive after its task,
holding its memory, until something killed it. Each worker now runs a thread that
waits on the parent sentinel of `multiprocessing.parent_process()`, which the kernel
closes with the caller, under every start method. The guard reads no clock, so a
step of the system clock cannot end a worker. A worker ended while it writes through
`write_parquet_atomic` or `atomic_write` leaves a temporary file that no reader takes
as output. `extract-frames` writes its frames in place, so a worker ended mid-sequence
leaves a partial directory. Workers still receive SIGTERM and SIGINT as before, and no
run id, output or run-log event changes.

### `resample-tracks` keeps a hole that a converter wrote as missing rows

`resample-tracks` is version `0.3`. Its variants are named
`resample-tracks.0.3-<digest>`, and a variant resampled under `0.2` is not
reused. Only a table with a frame that has no row changes. The zebrafish
converter writes a missing frame as an absent row, and `0.2` interpolated across
it. A hole of 20 frames at 100 Hz left no hole at 50 Hz, and a resampled
dataset's missing frames fell from about 3% to 0.01%.

A target sample between two rows on frames more than one step of the table's
frame axis apart is now NaN in every measured column, as it is beside a row of
NaN. A target at a measured row takes that row. A table decimated by `k` has a
step of `k` and no hole. A gap in `time` between rows on adjacent frames is
placed by its time.

A column taken from the nearest row, such as a tracklet id or a label, is
missing inside such a hole when its dtype can hold a missing value, such as
`Int64` or `string`. A plain `int64` or `bool` column keeps the nearest row's
value. The `prefilter` no longer rejects the first sample after a hole as a fast
step. No other op or feature run id moves.

### `load_run_matrix` returns `time` in its index

`RunMatrix.index` holds a run's `time` column, after `frame`, when the run writes one.
It was in neither the index nor the values, so a caller recomputed it from the frame and
a rate. A run that writes no `time` has none in its index, and `time` is still not a
value that `columns=` can select. The refusals of a `columns=` that matches no numeric
column, and of a table with no numeric payload column, now name the text columns that
are not values. A caller that selects `index` columns by position or compares the frame
with a fixed list of names sees one more column.

### A definition's track-space refusal names its fix

The refusal that a planar step meets over world-frame tracks (`schema_family_mismatch`)
now adds, for a `def:` feature, that the class declares `track_spaces` and the
definition is defined again. The per-sequence feature template declares
`track_spaces = frozenset({"image_px", "plane_cm"})`, says what an undeclared feature
computes in and when to widen the set. A plan already refuses such a definition before
it runs, and `define` reads no tracks, so it cannot. No run id moves.

### The per-sequence feature template reads another feature's output

`feature_template__per_sequence.py` declares `Inputs[TrackInput | Result]` where it
declared `TrackInputs`, so a definition copied from it can read another feature's
output. A recipe refuses a `TrackInputs` class after a feature that writes no `X` and
`Y`, such as `keypoint-kinematics`. No run id moves, and a definition that already
declares its inputs keeps its digest.

### A sequence-tag bool is read in any case

`mosaic sequence-tags import` and a `--tag NAME=VALUE` selection read a `bool` tag as
`true` or `false` in any case, so the `True` and `False` that pandas writes are
accepted, and a column of them is inferred as `bool`. Before, a column of `True` and
`False` was inferred as `categorical`, and a declared `bool` refused the cell. The
refusal now reads "is not true or false, in any case". A `where` value of a summary
(`--where blind=True`, or a string in the MCP tool's `where`) reads `true` and `false`
in any case too, and still matches a text column that holds `True`. No run id or stored
value moves.

## 0.25.0: the synthetic and window track converters, and retiring recipes without a submission

No run id or output byte of an existing format moves. Six track formats are new, each a
`--src-format` of `convert-tracks`: `synthetic` (`mosaic_v1`, pixels, 2D) and
`synthetic_3d` (`mosaic_world_v1`, meters, 3D), which simulate a sequence, and
`window_mosaic_v1`, `window_trex_v2`, `window_mosaic_cm_v1` and
`window_mosaic_world_v1`, which cut a span of frames out of another dataset's tracks of
that schema. Their variants are named `convert-<format>.0.1-<digest>`.

A synthetic file has `format = "mosaic-synthetic/1"` and declares every generator
parameter. Its checksum then identifies the sequence. The one converter parameter,
`relabel_after_gap` (default `false`), is the id policy: an individual that returns
after a missing frame takes the next unused id. A variant converted with `false` records
that ids follow animals (`carries_tracklets` true), and one converted with `true`
records that they do not.

A window file has `format = "mosaic-window/1"` and names a source dataset, its tracks
variant and the windows. Its converter parameter `carries_tracklets` (default unset) is
what the written tracks record, and a window whose source records another answer is
refused. A window keeps its source's frame numbers and times. A source converted again
under the same variant leaves its windows as they were until
`convert-tracks --overwrite` rewrites them.

The op kind `retire-recipes` is new, in a new `pipeline` domain. It removes the runs
that saved recipes' requests wrote, without a submission, and `mosaic pipeline retire`
runs it. Its run ids are `retire-recipes.0.1-<digest>`, and its run-log has the kind
`retire-recipes`. It writes the same removal records a cleanup does, for each run it
removes or keeps, and no recipe can run it. A run that an approved retirement or cleanup
lists, and that has left the candidates since the plan, such as a run that an attempt
outside every request now names, is kept with the new reason `no_longer_candidate`,
which a cleanup reports as well. Before, it was reported `absent`. No existing run id or
file moves. Among the new public names are `plan_retirement`, `run_retirement`,
`RetirementKeeper`, `RetirementSpec`, `RetirementPlanWire`, `retirement_wire`,
`retirement_status_wire` and `fitting_steps`.

A sequence that fails to convert no longer loses the rest of its file. For a file that
holds several sequences, such as a CalMS21 `.npy` or `.json`, `convert-tracks` converts
every sequence it can and reports each sequence that failed as its own failed entry, by
the entry's key, where it used to report the whole file once and skip the sequences after
the bad one. The run still reports `partial`, or fails when no sequence converts, and
`Dataset.convert_one_track` raises the first failed sequence's error after it has written
the others. A file that cannot be read at all is still one failed file.

## 0.24.0: saved selections, selecting by sequence tag, the raw report, shared source folders, `mosaic pipeline settle` and `mosaic --version`

No run id or output byte moves. A feature run, an op run and a plan's fingerprint are
what they were. The dataset summary gains `selections` and `raw_report`. Every item
below adds a key, a caution, a command or a check, except two: a file that a group
pattern misses is no longer indexed, and a rescan drops its raw rows (see "A file the
group pattern misses is not indexed"); and an older reader refuses a request file that
holds `selections`.

No identity golden changes either. A request selected by tag records
its entries and the revision of the tags it read as `tag_revision`. Its run ids equal
those of the same entries named one by one, and a recipe does not contain a tag selection.

### Saved selections keep an entry set from growing

An unscoped plan or read covers the entries the dataset holds when it runs, so adding
entries changed what an earlier recipe or script computed. A saved selection is a frozen
entry set, the file `.mosaic/selections/<name>.json` (`mosaic.core.selections`:
`save_selection`, `read_selection`, `list_selections`, `delete_selection` and
`selection_scope`, which returns the `Scope` of its entries). The file holds `format`
(`mosaic-selection/1`), `name`, `created_at`, `note`, the sorted `entries` and a
`digest` of them. A save refuses a name that exists, ignoring case, an empty list, and
an entry the dataset does not hold, and writes under a lock on `selections/.guard`. A
name is not empty, does not start with `.`, holds no whitespace, `:` or `@`, and is at
most 128 bytes. Replacing a selection is a delete and a save.

`mosaic selection save|list|show|delete` is the command set (`list` and `show` open the
dataset read-only and write nothing, and `save` and `delete` refuse a dataset that a
service manages). `save` takes one of `--from-scope`, `--entries-file`, `--entry` and
`--group`, and `--note`. A selection resolves in the adapters, to a `Scope` of entries
before anything else reads it, so a recipe run through one has the run ids, plan and
fingerprint of the same entries typed out. The CLI forms are the token `@name` and the
JSON object `{"selection": "name"}`, each alone:

- `@name` is read by `--entries` of `mosaic run` and `mosaic prerequisites`, and by
  `--entry` of `mosaic summarize`, `mosaic inventory` and `mosaic pipeline
  plan|verify|run|submit`.
- `{"selection": "name"}` is read by `--scope` of `mosaic run` and `mosaic
  prerequisites`, and by `--step-scope` of `mosaic pipeline
  plan|verify|run|submit|score`.
- `mosaic track` and `mosaic preview` do not read a selection, and `@name` still names a
  sequence of the empty group there. Elsewhere that sequence is written `:@name`. A
  token `@name` was already such a sequence, so a script that passed one to a command
  above now names a selection, or is refused when none has that name.
- The MCP `entries` and `step_entries` of `plan_recipe`, `submit_pipeline`,
  `get_inventory` and `manage_dataset`, and `selection` of `preview_output` in `summary`
  mode, take the selection. A missing selection is refused with `selection_not_found`,
  naming the selections the dataset holds. `manage_dataset` gains the action
  `save_selection` (`selection_name`, `entries`, `note`), which asks for no confirmation
  and is refused on a managed dataset unless the server allows managed writes. The
  server never deletes one.
- `DatasetSummary.selections` lists each selection's name, entry count, date and note,
  in `mosaic describe` and `describe_dataset`, which fold a file that cannot be read
  into `inventory_errors`. `mosaic selection list` lists such a file with the way to
  delete it.

**`Request.selections` and an older mosaic.** A request records the selection each scope
came from in the new key `selections` (`""` for the request's scope, a step id for a
step scope), beside the resolved entries that `scope` and `step_scopes` keep.
`save_request` writes the key only when a selection was used, so a request made without
one is the file an older mosaic reads. **An older mosaic refuses a request file that
holds `selections`**, because the request model forbids an unknown key, as it refuses a
request that records a cleanup. Do not hand such a request to a mosaic that predates
this release. The plan's fingerprint leaves the names out. A selection replaced between
a plan and its submission changes the asked entries, and `expect_plan` then raises
`PlanChanged`.

### An unscoped plan or read cautions when entries were added since the run

A plan with no narrowing cautions when a feature step reads a finished run that covers
fewer entries than the plan now does, or, for a step that depends on its scope, would
make a run over more entries than another finished run of its storage covers. The
caution names up to five such steps with the run, the entries it covers and the entries
added since, and says to pass a saved selection as the scope. `Plan.growth`
(`GrowthNote`) carries it, outside the wire, the fingerprint and plan equality. A read
with no scope of a run that was recorded for every entry cautions when the run covers
fewer entries than the dataset (or than the tracks variant it was pinned to) holds.
`RunMatrix.cautions` and `RunSummary.cautions` carry it, `RunSummaryWire.cautions`
returns it, `mosaic summarize` prints it on stderr, and the MCP `preview_output` returns
it in `summary` mode. A run's covered entries are what it was asked for united with its
index rows, because the inventory's target of a run recorded for every entry is the
whole dataset. A read of a run asked for a narrower set does not caution. A caution
refuses nothing.

### The whole-dataset caution counts what the converters add

After a rescan that added raw files, a plan whose recipe starts with `convert-tracks`
said it covered all the entries of the dataset, and left out the ones the converter
adds. It now says "the plan covers the 152 converted entries of the dataset and the 21
entries that step 'convert' adds", adds "from 3 raw files without a sequence name" for
files that name no sequence, names each step when two convert, and counts an entry two
steps add once. `Plan.conversion_adds` (`ConversionAdds`) holds the counts, outside the
wire, the fingerprint and plan equality.

### `convert-tracks` reports what it wrote apart from what was current

`entries_written` of a step stays its coverage, cache hits included, and
`ConversionOutcome.converted` keeps its meaning: the entries written or found current.
`ConversionOutcome.current` adds the entries found current that no variant wrote a table
for, so `converted - current` is the count written. `mosaic convert-tracks --json` gains
the keys `written` and `current` beside `converted`, and its text reads "Converted 9600
sequence(s): 1200 written, 8400 current". A `convert-tracks` step that wrote nothing,
over a source that held files and lost none, records a cache hit. Converting a second
day into a dataset that holds the first leaves the first day's tables as they were, in
bytes and modification times.

### Two sources may share a folder, and a restricted prune beside one is refused

A tracks or labels directory source (without a label `series`) claims the files its own
filter accepts, and no longer the whole folder: one per-file rule (`source_file_filter`)
decides what the walk indexes, what the declaration check compares and what a scan
claims, and `tracks_raw/index.csv` is byte for byte what it was. Two such sources whose
paths are equal or nested are refused at declaration only for files that both accept
(`SourcesShareFiles`, naming the count and up to five), when the shared folder exists. A
scan walks the pairs that include a source it scans, also under `--only`, and refuses a
file two sources take before it writes an index. A rescan of one source keeps the
other's rows, a rescan after narrowing patterns drops the rows of files the source no
longer takes, and `mosaic sources remove --drop-rows` drops only the removed source's
rows. A media source, a label series source, a files source and a shared folder that
does not exist keep the refusal by path. `mosaic scan --only <source> --prune-unsourced`
is refused when a source it leaves out shares a folder with one it scans, because the
pruning would drop that source's rows as unclaimed.

### A file the group pattern misses is not indexed

A tracks or labels scan with `group_pattern` or `group_path_pattern` indexed a file the
pattern missed with an empty group. It now indexes none, and reports one finding per
source, `group_pattern_missed`, with the number of files in `count` and up to five paths
in `sample` (`ScanFinding.count`, `ScanFinding.sample`). The findings
`group_pattern_unmatched` and `group_path_pattern_unmatched`, which fire when the
pattern matches no file, keep their names and now end "so no file is indexed" where they
ended "so each entry has an empty group", and are the only finding of such a source. A
rescan drops the raw rows that an earlier scan indexed with an empty group, and leaves
their converted tables. A source with `group_from` misses nothing.

### `mosaic describe --raw` reports on the raw data

`DatasetSummary.raw_report` (`RawReport`, null without `--raw`) is filled by `mosaic
describe --raw [--json]` and by `describe_dataset` with `raw: true`. It lists duplicate
raw files by checksum with their sources, raw files without a checksum, the files each
group pattern misses, tracks tables whose frame count disagrees with their media, tracks
tables with an outlying frame span, entries read with uneven time steps, and declared
sources with no path. Each list holds at most 10 items beside the count of the whole. It
reads the raw indexes, the tracks index and the run-logs, and lists each source's folder
by file name. It opens no tracks table and no raw file, writes nothing and creates
nothing, and `mosaic describe --raw` opens the dataset read-only.

### Planning over cached steps and a feature's per-entry cost are lower

A plan of 60 cached steps over 173 entries took 11.3 s (25.9 s when every step reads the
tracks) and takes 3.3 s (4.4 s). A plan reads each index once, and a scan divides a
feature's index by run once instead of passing over it for each run, so the time follows
the runs the dataset holds and no longer the steps of the recipe. A feature that
declares every column it reads loads only those from a tracks table, and the pair
filter's neighbor lookup is built without a loop over rows. Per entry of a 300k-row,
32-column table, on the bench machine, `speed-angvel` runs in 0.32 s where it took 0.46
s, and `temporal-stack` with a `pair_filter` in 0.69 s where it took 1.11 s. The
aggregates spend their time in the computation and are unchanged. The outputs are byte
for byte the same, and every run id is equal.

### Selecting entries by sequence tag

A tag selection is `NAME=VALUE` pairs. The values of one tag are alternatives, different
tags must all match, `NAME` alone names a `label` tag, and a value is read by its tag's
type. The selection reads the latest revision of the tags. It is refused when it names an
undefined tag or when it matches zero entries. The request does not record the tag values.
A tag imported later changes neither the request nor its runs.

- `--tag NAME=VALUE`, repeatable, on `mosaic pipeline plan`, `verify`, `run` and
  `submit` and on `mosaic summarize`. It excludes `--entry`, and beside `--group` it
  keeps the selected entries of those groups.
- `{"sequence_tags": {"genotype": ["wt"], "treated": []}}` in `--scope` and
  `--step-scope`, alone in its object. `mosaic run` and `mosaic prerequisites` take it in
  `--scope`, and `mosaic pipeline plan`, `verify`, `run`, `submit` and `score` take it in
  `--step-scope`.
- In the MCP server, `sequence_tags` is a key of the scope selector, alone in the
  selector, that `plan_recipe` and `submit_pipeline` take for `entries` and
  `step_entries`, and `get_inventory` for `entries`. `preview_output` in `summary` mode
  takes `sequence_tags` with `tag_revision`, and `manage_dataset` `set_arenas` takes
  `sequence_tags` in place of `recording`.

`plan_pipeline` and `plan_with_cleanup` take `tag_revision`, a `LabelRevisionRef`, and
plan every tag-reading step from that revision in place of the request's.

### A summary groups and filters by tag and records the revision it read

A `by` or `where` key that names a sequence tag and is not a column of the run groups or
filters the entries by the tag's value. The strain or sex needs no `keep_columns` or
`sequence-tag-columns` step. A column of the run takes precedence over a tag of its name,
and a key that is neither is refused with the columns and the tags listed. An entry
without a value of the tag leaves its rows out, counted in `rows_without_key`. An
individual tag is refused as a key.

`mosaic summarize --tag-revision N` reads revision N for the selection and the tag keys.
`RunSummary` and `RunSummaryWire` gain `tag_keys`, the keys read from the tags in the
order named, and `tag_revision`, the `revision` and `digest` read by the tag keys or by
the tag selection that chose the entries. `tag_revision` is null when neither read the
tags. `summarize_run` and `summarize_ref` gain `tag_revision` and `tag_table`, the table
that a tag selection chose the scope from. `run_key_columns` in
`mosaic.core.pipeline.run_matrix` returns the names that a key may take from the run.

### One arena layout for many recordings

`mosaic arenas set --tag NAME=VALUE`, in place of `--recording`, declares the layout
under one key for each recording that an entry with the tag belongs to. `--tag` repeats,
and `--camera` sets the camera of every recording. A divided recording that the tags
select only in part is refused, naming the recording and the values its sequences have.
Every recording is checked before any layout is written, and a recording keeps its
layout when the tags are edited later.

`write_arena_layout` in `mosaic.core.pipeline.arena_index` is replaced by
`write_arena_layouts`. It takes a sequence of keys, takes the index lock once and writes
every file and index row, or none when a key is refused. `Dataset.set_arena_layout` is
unchanged, and `Dataset.set_arena_layouts` declares one layout under several keys.

### `mosaic pipeline settle`

`mosaic pipeline settle --manifest <path> --request <rid> --step <id> [--owner <owner>] --json`
measures a step as `mosaic pipeline input-size` does and records it when it has nothing
to compute. A complete step, or one that the request binds to a run, gets a run-log
under the step's execution id, as an ordinary attempt that finds the work done writes
it. Its children pin that run, and the request's rollup and status read the step as
finished. The verb does not compute. It writes nothing unless it settles, and it takes
neither `--execution-id` nor `--overwrite`. Do not call it for a step that runs with
`--overwrite`.

The `--json` report is the `input-size` report, unchanged, plus a `settle` object with
`outcome` (`settled`, `declined` or `not_attempted`), `reason`, `refusal`,
`execution_id`, `state` (`cached` or `bound` for `settled`, else null) and `run_id` (the
run the record names for `settled`, else null). `reason` is `would_compute`, `refused`
or `attempt_recorded` for `declined`, and `entries_to_compute`, `inputs_not_ready` or
`op_step` for `not_attempted`. `refusal` is the refusal reason of a `refused` decline,
else `""`. The exit code is 0 whenever the report is printed, 65 when the size read
refuses the step, 1 for an unknown request or step or any other error, 2 for a usage
error and 130 when a signal cancels the verb. No path, index or run id moves, and
`runlog.TERMINAL_STATUSES` and the refusal reasons are unchanged.

### `mosaic --version`

`mosaic --version` prints the installed release and exits 0. A scheduler reads it to
learn whether the installed mosaic has `mosaic pipeline settle`.

## 0.23.0: run resource costs, sequence tags and time-binned aggregates: runs record what their cost scales with and a probe measures threads and processes, sequence tags are a label series that a run records, the aggregates bin by time and choose their comparison, `event-response` writes `recovery_time_s`, the catalog searches keywords and track spaces, a parallel knob needs no `--workers`, a coverage refusal names every step to narrow, and an index lock on a caching CIFS mount warns

### The tag table is a label series

A dataset's sequence tags are the `tags` label series, with one key, `dataset`. A
revision is the whole tag table, a `tags.mosaic.json` file under
`labels_raw/tags/dataset/rev<N>/`, written once and never edited. Its file format is
deterministic: one table gives one payload whatever the order of its inputs. Each
revision has a row in the series index with the manifest uuid of the dataset that saved
it, its `origin` (a project of the API, or the CSV import below) and the number of
sequences it lists. A revision edited after it was indexed is refused. No existing path,
index or run id moves.

### A run records the tag table it read, and its identifier covers the tags it names

A feature that reads the tag table declares what it reads. Its run id gains the term
`_label_revisions`, the sorted `[origin_uuid, key, digest]` of each label series
revision the run read. The digest covers the tags the feature names over every sequence
of the table, so an edit of another tag leaves the identifier unchanged, and an edit of
a tag it names, or a table that lists another sequence, moves it. The term is absent
when no revision was read, so every existing run keeps its identifier, and no line of
the identity goldens moves. `params.json` records each revision in its `_resolved` list
as an entry `series[tags]` with its `series`, `key`, `origin_uuid`, `revision`, `digest`
and `payload_digest`. The revision number and the payload digest are recorded and not
hashed.

`resolve_series_refs` (`mosaic.core.pipeline.label_series_index`) resolves references to
revisions of any label series, and `LabelRevisionRef`
(`mosaic.core.pipeline.label_series`) is a reference: a `key`, an `origin_uuid` for the
case that several datasets index the key, and a `revision`. Keypoint sets resolve
through them now. A reference that matches the revisions of several datasets and names
none raises `SeveralOrigins`, a `KeyError` that carries the series, the key and the
origins.

### One request, one tag table

`Request.tag_revision` records the revision that a submission planned with, and is
written only when it is set, so a request file without tags is unchanged. Planning and
`mosaic run --graph-request` read that revision, so an import between the plan and a
step does not give one request two tables. `plan_pipeline` takes `series_payloads`, a
mapping from `(series, key)` to the bytes of a revision that is not written yet, of
which only `("tags", "dataset")` is read, to plan against a table the caller has built.
Several indexed datasets' revisions without an `origin_uuid` in `tag_revision` are
reported as a problem of each reading step, and nothing is raised.

`mosaic pipeline verify` has no request, so it plans the recipe against the latest
revision. After an import that changed a tag a step names, the step of a finished
request reads as having no complete run until the recipe is submitted again.

A keypoint set revision whose file was edited in place is now refused when a pipeline is
planned. Until now only the scan refused it, and a plan carried on with the identifier
of the state the revision used to hold.

### `sequence-tag-columns` 0.1

The feature attaches the sequence tags that `fields` names to every row of its input,
the same value on every row of a sequence. It reads tracks with or without tracklets. A
tag's type decides its column: `label` is a boolean that is false where unassigned,
`bool` is `boolean`, `int` is `Int64`, `float` is `float64`, and `text` and
`categorical` are text. `field_renames` names the output column of a tag. The plan
refuses a field that no tag of the table is, a field or a rename that gives a column the
name of one the step writes (`group`, `sequence`, `id`, `frame`, `time`), and two fields
that would write one column. The feature joins the `tag` category beside
`id-tag-columns`.

### `mosaic sequence-tags`

`mosaic sequence-tags import <csv> -m dataset.yaml` writes a CSV of sequence tags as the
next revision of the tag table, with `origin`
`{"system": "mosaic-csv", "file": <name>, "sha256": <digest>}`.
`--key NAME=entry|sequence|recording` names the column that holds the entries,
`--type NAME=TYPE` declares a type (a new tag's type is otherwise inferred), `--replace`
removes the tags the CSV does not name, `--dry-run` writes nothing and takes no lock,
and `--json` prints the report. A tag the CSV names takes its values on every entry, and
an import that changes nothing writes no revision. `mosaic sequence-tags list` shows
each tag with its type, values and entry counts, and writes nothing.

The import is refused on a dataset the API manages, when the latest revision came from
an API project, when it was saved by another dataset (as in a copy with a new uuid), and
when several datasets' revisions are indexed. It is refused too when another revision
appeared between its read and its write.

A row that names no entry is a `ScanFinding` with `kind` `labels`, `problem`
`row_unmatched` and, in the new field `ScanFinding.line`, the CSV line (the header is
line 1). The CLI prints it as `mosaic scan` prints findings, and the matched rows are
written.

The MCP tool `manage_dataset` gains the actions `import_sequence_tags` (`path`, `key`,
`types`, `replace`, `dry_run`) and `list_sequence_tags`, and the confirmation condition
`replace_sequence_tags`. A refusal of the library answers `conflict` with the reason
`sequence_tags_refused`, `sequence_tags_moved` or `sequence_tags_unavailable`, or
`invalid` with `sequence_tags_invalid` for a CSV or a key that cannot be read.

### An index lock on a caching CIFS mount warns

`index_lock` warns with `CachingMountWarning`, once per mount, when a dataset is on a
Linux CIFS mount without `actimeo=0,closetimeo=0`. The lock excludes writers on other
machines there, but a client that caches reads an index another machine replaced as the
old version and drops that machine's rows, or fails the open with `EINVAL`. Nothing on
disk moves.

### The aggregates bin by time and choose their comparison, and a missing value stays missing under a threshold

`sequence-aggregate` and `individual-aggregate` take `bin_s`, the length in seconds of
time bins. Each row goes to the bin `floor(time / bin_s)`, anchored at time 0 of the
recording's axis, so the bins of two entries, or of two divisions of one recording, share
their edges. The output gains `bin_start` and `bin_end` in seconds after the other keys,
one row per entry (or individual) and bin, and a bin that no row starts in is not written.
`duration` and `share` split a row's seconds among the bins its interval covers, crediting
each bin with its overlap, and drop the seconds that fall in a bin where the group has no
row starting. The other aggregations read each row in the bin it starts in. An entry whose
`filter_expr` keeps no row still writes its blank row, with `bin_start` and `bin_end` NaN.
`bin_s` needs a `time` column, is refused by `frame-aggregate`, and leaves the run
identity as it was when unset.

`frame-aggregate`, `sequence-aggregate` and `individual-aggregate` take `threshold_op`,
one of `>` (the default), `>=`, `<` and `<=`, the comparison of each value with
`threshold`. It is refused unless `threshold` is set, apart from the default.

With `threshold` set, a missing value now stays missing after the comparison whatever the
column's dtype. A NaN in a float column used to become 0, so `mean` and `count` read it as
below the threshold, while a null in a nullable integer or boolean column stayed missing.
Both are missing now: `mean` skips it, `count` does not count it and `duration` does not
count its seconds. The output of a thresholded run changes on an input with missing
values.

A set `threshold` adds the key `threshold_missing` to the run identity, so every
thresholded run of the three features has a new run id and a plan computes its step
again. At `>`, `threshold_op` leaves the run identity as it was, and a run without a
`threshold` keeps its run id. No feature's `version` moves.

### `event-response` writes `recovery_time_s`

`event-response` writes `recovery_time_s`, the survival time that goes with `recovered`:
the latency when it recovered, the time the response was observed without recovering
when it did not (`response_s`, or the last row with a value less the onset when the
table ends inside the window), and NaN when `recovered` is null. `recovery_latency_s`
and `recovered` are unchanged. The aggregations skip a missing value, so a latency that
should count at its window's length is filled in the feature that writes it, and the
`aggs` description says so. `event-response` moves from `0.1` to `0.2`, so its run ids
change and a plan computes its steps again. No other run id moves.

### The catalog lists keywords and track spaces, and searches by them

A feature or an op may declare `keywords`, a class attribute holding lowercase
phrases a person may search for that its name and summary lack. `CatalogEntry` and
`CatalogIndexEntry` (`mosaic.core.pipeline.graph.wire`) gain `keywords`, `()` when
none are declared and for `tracks` and a feature definition. The catalog search reads
the keywords as summary words, so a query matches a step type by its name, summary,
keywords or category. The nn-delta features, for example, answer a query for a social
force map.

`CatalogIndexEntry` and `StepTypeDetail` gain `track_spaces`, the sorted track spaces
a feature computes in, which are `image_px` and `plane_cm` for a feature that
declares none. It is `()` for an op and for `tracks`, which compute in no space.

`describe_step_types` takes `track_space` and keeps the feature step types that compute
in that space, together with the ops. `mosaic features list` takes `--track-space`,
refuses a value that is not a track space, and lists each feature's spaces in a
`spaces` column. Under `--json` each row gains `keywords` and `track_spaces`.

`describe_step_types` returns `hint` when a search matches no step type. It names
`manage_dataset` with `define_feature` when the server allows feature definitions, and
otherwise says to propose `mosaic features define` to the user. `hint` is `null`
otherwise.

Keywords and track spaces are catalog metadata. They enter no run id, version or op
identity, and no golden moved.

### A parallel knob takes one worker per physical core without `--workers`

`mosaic run --feature`, `mosaic run --graph-request`, `mosaic pipeline run` and
`mosaic pipeline score` take `--parallel-mode`, `--min-free-memory-fraction` or
`--admission-margin` without `--workers` and run one worker per physical core, serial
on a machine with one. Before, each of them was refused without `--workers` above 1.
`--workers 1` with one of them is still refused. An invalid `--admission-margin` is
refused on every machine, including one with one core. `--kind` refuses all four flags,
`--workers` at any count, including 1, which `mosaic run --kind` used to accept. A run
with none of the four still computes entries in turn.

### A step-scope coverage refusal names every step to narrow and the scope to paste

When a step with a step scope is read by steps planned over entries outside it,
`plan_recipe`, `submit_pipeline` and `mosaic pipeline plan` refuse as before, at the
same steps with the same `where`. Each refusal now names every step that reads entries
outside the narrowed one, not only the step it is raised at, and says which of them are
scope-dependent, whose run id changes when narrowed. One refusal holds the `step_entries`
value for the MCP tools and the `--step-scope` tokens for the CLI that narrow every
reader, and the others point to it. A reader that already has a scope gets the
intersection of that scope and the parent's. The values are left out when a scope names
entries, an intersection selects nothing, or they take more than
`MAX_SCOPE_SUGGESTION_CHARS` (1,500) characters. The set of problems and the steps they
come at do not change.

### Runs record what their cost scales with, and a probe measures both modes

**The tracks index records the animals present per frame.** `tracks/index.csv` gains two
text columns, `pair_frames` and `ids_per_frame`. `pair_frames` is the sum over the frames
of the extent of `n * (n - 1)`, with `n` the distinct non-null ids at that frame, which is
the count of ordered pairs a pair feature works over. `ids_per_frame` is the distinct
`(frame, id)` pairs over the length of the extent, written to 4 decimal places. A frame
with no row with an id counts 0, and a row with a null `id` counts in neither. A table
with no `id` column writes `none` in both, meaning measured and without ids. A blank cell
is unknown, and a file written before the columns reads as blank. The writer fills both
cells with the extent. `mosaic measure-tracks` gains a pass, the second of its five, over
the rows whose `pair_frames` cell is blank (`backfill_pair_frames`,
`Dataset.measure_pair_frames`), which leaves a `none` row alone, and its payload gains
`pair_frames_measured`. No run id, version or output moves.

**`mosaic pipeline input-size` reports the covariates of each entry.** An `EntryRowsWire`
gains `ids_per_frame` (float or null), `pair_frames` (integer or null),
`pair_frames_bound` (boolean), `frames` (integer or null), `keypoints` (integer or null)
and `fps` (float or null), read from the tracks index once for the step over the variants
the step reads, and from `Dataset.measured_entry_fps`. `frames` is
`frame_max - frame_min + 1`: mosaic records no frame unit, so no axis is converted by the
rate. A blank `pair_frames` reads its lower bound from the entry's rows and frames, with
`pair_frames_bound` true, and a blank `ids_per_frame` then reads as those rows over those
frames, flagged by the same `pair_frames_bound`. `rows` stays as it was. An entry that has
no row in the index, or two variants to choose between, reads every covariate null.
`StepInputSizeWire` gains `feature_version` (string or null), `emits` (`individual`,
`pair`, `unidentified`, `as-input` or null, the level the feature class declares),
`params_digest` (the params term of the run id, 10 hex characters, or null) and
`params_default` (whether the params equal the feature's defaults, or null). All four are
null for an op step, and are reported also for a step whose inputs are not ready. The
covariates are one set of names in `EntryCovariates` (`mosaic.core.pipeline.input_size`),
with `tracks_covariates` reading them for a set of entries and `step_tracks_variants`
naming the variants a step reads.

**A run-log records the covariates, the machine and the load by entries in flight.** The
`entry_end` event gains `mode` (`thread` or `process`) and the covariates `ids_per_frame`,
`pair_frames`, `pair_frames_bound`, `frames`, `keypoints` and `fps`, each omitted where
unknown, `pair_frames_bound` written only when true. The covariates are read before the
first entry loads, so the read is in no entry's flight. The `resources` event gains
`peak_in_flight_pair_frames` (0 without a peak sample),
`peak_in_flight_pair_frames_bound`, `params_digest` and `emits` (`""` where unwritten),
`params_default`, and `in_flight_levels`, a list of
`{in_flight, seconds, rows, cpu_seconds}` ascending by `in_flight`, of the event's own
`parallel_mode`, with level 0 left out. A level spreads each written entry's rows evenly
over its flight, from the start of its load to its output written, so an entry whose
output was not written adds neither rows nor time. The `started` event gains `machine`,
written by a job's own process: `cpu_model`, `logical_cpus`, `threads_per_core` (integer
or null), `memory_bytes` and `machine_class`. `machine_class` is the value of the new
environment variable `MOSAIC_MACHINE_CLASS`, `""` when unset, for an operator to name the
kind of machine a job ran on. A step whose result another process wrote records none. A
reader that does not know these keys ignores them.

**`RunCost` reads them, and `ThreadScaling` is gone.** `mosaic.run_cost.RunCost` gains
`skipped_lines` (the lines of the log that did not parse, which `read_run_log` returns
with the records beside `read_run_records`), `entries` (one `EntryCost` per measured
`entry_end`: `key`, `mode`, `ended_at`, `wall_seconds`, `apply_seconds`, `cpu_seconds`,
`input_rows`, `in_flight`, `peak_grown_bytes` and the six covariates, a figure the event
lacks reading `None`), `levels` (one `LevelCost` per mode and count in flight: `mode`,
`in_flight`, `seconds`, `rows`, `cpu_seconds` and `rebuilt`), `peak_points` (one
`PeakPoint` per mode: `mode`, `grown_bytes`, `entries`, `rows`, `pair_frames` and
`pair_frames_bound`), `params_digest`, `params_default`, `emits` and `machine` (a
`MachineFacts`). A log that wrote no levels has them rebuilt from its `entry_end` events
by the same rule, with `rebuilt` true. A `parallel_mode` of `""` or an absent one reads
`thread`. `RunCost.thread_scaling` and the `ThreadScaling` class are removed: the speedup
of a second thread is `LevelCost.rows / seconds` at level 2 over level 1, in the mode
measured. Nothing here changes how the admission gate predicts.

**A probe takes up to 5 entries.** `MAX_PROBE_ENTRIES` is 5 (it was 3), and
`PROBE_THREAD_ENTRIES` is 3. `mosaic run --probe N` and `ProbeSubset` take 1 to 5. A probe
of 5 over a feature that can run in processes computes its 3 largest entries in threads as
before, the first alone and then two behind the gate, and then its 2 smallest as a pair of
worker processes admitted at once without the gate, in the same attempt. The attempt
writes a `resources` event for each phase, so the thread levels and peak and the process
ones read apart in `RunCost.levels` and `peak_points`. The second worker of the pair loads
just after the first, so the process phase also reports a short level 1 beside level 2.
Each phase's event carries its own `apply_wall_seconds`, so `RunCost.rows_per_second` is
the process pair's rows over the pair's own apply time, and the attempt's `peak_rss_bytes`
does not fall in a later phase. A probe of 4 or fewer runs threads only, and a feature
that cannot run in processes computes at most 3 entries whatever it asks. On a host of
one processor both phases run one entry at a time in threads and read as one phase. The
`probe` event lists the entries largest first. A probe's settings still enter no recipe,
request or run id.

### Smaller changes

- `plan_recipe`'s description says that its `recipe_digest` names the recipe only once
  the dataset has saved it, which an inline `submit_pipeline` or a `patch_recipe` call
  with no `ops` does. Planning saves nothing, and its output schema is unchanged.
- `mosaic scan` writes `scanning <kind>: sources <ids>` to stderr as each kind starts.
- The `vame` step type's parameter descriptions are shorter, to keep its detail under
  `MAX_STEP_TYPE_DETAIL_CHARS` once it lists its track spaces.

No run id, version, storage name or file on disk moves.

## 0.22.0: features defined in a dataset, the admission gate counts the memory the kernel cannot reclaim, runs record their cost and a step can be probed, ROI occupancy, run summaries, features read `time`, and planning and conversion scale to thousands of entries

### Feature definitions in the dataset

A dataset can contain a feature as source. A definition is one Python file under the
dataset's `feature_definitions` directory, named by the slug `def:<name>` or
`def:<name>@<digest>`, where `<name>` is lowercase kebab-case of at most 64 characters
and `<digest>` is 12 to 64 lowercase hex characters of the source's SHA-256. A `def:`
feature stores under `features/def.<name>__from__tracks/<run_id>/`, because `:` is not
allowed in a path component on Windows and `scp` reads it as a host separator, and
`feature_slug_of` maps `def.<name>` back to `def:<name>`. No built-in name contains `:`,
`.` or `@` or starts with `def`. No existing storage name, run id or golden line moves.

`feature_definitions` is a manifest root with the default path `feature_definitions`.
`mosaic init` writes it into a new manifest, and a manifest written before it gains it
in memory, with its file unchanged. Definitions are unavailable to a `Dataset` built in
code with roots that omit it. The first open that is not read-only creates the empty
directory, and a read-only open creates nothing. A scan of a source declared at the
dataset root skips `feature_definitions/` by path component, and `reindex` leaves it
untouched. Under it, `<name>/` contains each version as `<YYYY-MM-DD>_<sha256>.py`, the
source as given, beside `<YYYY-MM-DD>_<sha256>.json`, its sidecar, where the date is the
UTC date of the source's first definition under that name. The text file `current`
contains the stem of the version that `def:<name>` names. A file is not edited after it
is written, and a definition is removed only by hand.

`define_feature(ds, name, source)` (`mosaic.core.pipeline.definitions.define`) checks a
source in a child interpreter against the feature protocol, the identity of a run and
the params rules, and stores it as a version of `name`. It returns a `DefinitionRecord`
(`name`, `digest`, `defined_on`, `reused`, `previous_digest`). Defining identical source
again writes nothing and returns `reused`, and defining an earlier source makes its
version current again. The source is UTF-8 of at most 1 MiB, its import changes no
registry (features, ops, converters, track schemas) and its check ends within 300
seconds. A refusal is `definition_name_invalid` for a name outside the grammar,
`definition_name_taken` for a built-in feature's name, or `definition_invalid`, which
lists every finding as `{check, field, message}` in `detail.findings`.
`declare_source(source, name)` (`definitions.declare`) gives a source's sidecar without
storing it.

`mosaic features define <name> <file.py> --manifest <dataset.yaml> [--json]` calls
`define_feature` and prints the record under `--json`, and otherwise a sentence with the
name, the first 12 characters of the digest and the date. A refusal exits 1 with every
finding on standard error, and under `--json` with the error envelope. `mosaic features
list --manifest <dataset.yaml>` lists the dataset's definitions beside the built-in
features as `def:<name>`, with the columns `digest` and `defined` added when one is
listed, and `definition` (`{name, digest, defined_on}`, `null` for a built-in) under
`--json`. `mosaic features describe def:<name> --manifest <dataset.yaml>` describes the
current version, and `mosaic pipeline validate --manifest <dataset.yaml>` accepts a
`def:` step. Without `--manifest` a `def:` slug is unknown. `mosaic run --feature
def:<name>[@<digest>]`, `mosaic pipeline plan`, `pipeline run` and `pipeline submit`
take `def:` slugs, with no flag, since the CLI's user already runs code as themselves.

`EmitsLevel`, `RelatesLevel` and `RELATES_LEVELS` are declared in
`mosaic.core.pipeline.feature_levels`, which imports only the standard library, and are
no longer importable from `mosaic.core.pipeline.types` or
`mosaic.core.pipeline.types.feature`. Likewise `TrackSpace` and `TRACK_SPACES` are
declared in `mosaic.core.spaces` and are no longer importable from `mosaic.core.schema`.

A `def:` slug names a definition only inside a definition scope.
`definition_scope(ds_or_base, *, load, pins=None, sidecars=None, allowed=True)`
(`mosaic.core.pipeline.definitions.scope`) is a context manager for a dataset, its
directory or no dataset. It records `load` (whether the block may import a definition's
source), `pins` (name to full digest), `sidecars` (full digest to sidecar) and
`allowed`. The scope is a context variable, and a thread starts without one. Outside a
scope `feature_class_for_slug("def:<name>")` is `None`. Under a `load=False` scope it is
a class declared from the sidecar. That class does not import the source, and its
`load_state`, `fit`, `save_state` and `apply` raise `definition_not_loaded`. Under a
`load=True` scope it is the loaded class. `build_feature` compares the loaded class with
the declared one and refuses with `definition_mismatch`, naming each differing term,
when their params, inputs, `version`, `scope_dependent`, `consumed_roots`, `fits`,
`parallelizable` or `emits` differ. A bare `def:<name>` resolves to the scope's pin for
the name, else to `current`. A scope with `allowed=False` refuses every `def:` slug with
`feature_definitions_not_allowed`, and a scope entered under it stays disabled.

Under a scope, `declaration_catalog()` and `editor_catalog()` return the built-in
catalog, built once per process as `builtin_declaration_catalog()` and
`builtin_editor_catalog()`, joined with a `def:<name>` entry for each definition,
derived from its sidecar and sorted by name. Without a scope, and under a disabled one,
they are the built-in catalogs. `CatalogEntry`, `CatalogIndexEntry` and `StepTypeDetail`
gain `definition`, `{name, digest, defined_on}` for a definition and `null` for every
built-in step type. A definition whose files cannot be read does not break the other
reads: the editor catalog lists it by name with the reason in `unavailable`
(`DefinitionWire.digest` and `defined_on` are `null`), the declaration catalog leaves it
out, and a lookup of its slug raises its error. `check_recipe` reports a `def:` step as
a problem at `feature` outside a scope of its dataset, and a disabled scope says so in
that problem. A prerequisite whose `extra` the installed distribution does not declare
is refused at definition, and a stored sidecar that names one still reads.

A definition's run id gains the term `_definition`, the SHA-256 of its source, which
`compute_run_id` adds when the feature's class declares `__mosaic_definition__` and
omits otherwise. A built-in's payload is unchanged. No built-in run id and no line of
`feature_run_id_golden.json` moves, and `definition_run_id_golden.json` pins the
definitions' ids. An edit of the source gives new run ids at the same `version`, and the
loaded class and the class declared from its sidecar give one id. `params.json` of a
definition's run records `_definition` as `{"name", "digest"}`, and
`RunParams.definition` (`DefinitionRef | None`, alias `_definition`) reads it, `None`
for a built-in.

A recipe may name a definition. `plan_pipeline`, `submit_request` and the live
`Pipeline` plan under a `load=False` scope without importing a definition. A `def:` step
is hashed from the class declared from its sidecar. A planned `def:` step's
`StepSpec.feature` is `def:<name>@<sha256>`, the full digest of the version it resolved
to. A `def:<name>@<prefix>` that more than one version starts with raises
`DefinitionDigestAmbiguous`. `Request` gains `definitions`, name to full digest, for
each bare `def:<name>` step, and `step_versions` records the sidecar `version` each
`def:` step was planned at, which lets one recipe run two versions of a definition. The
request file leaves `definitions` out when it is empty, which keeps the bytes of a
request of built-ins as they were. A definition made current after a plan was reviewed
changes the run id of each bare `def:<name>` step, so `submit_pipeline` with that plan's
fingerprint returns `conflict`, and the caller plans again.

Only the process that builds a `def:` feature to run it imports its source. It imports
that one definition, at the version its request pinned. `execute_step`, which runs in a
detached driver's step subprocess and in a queue worker's graph-step job, plans under
the request's `definitions` as pins. A version made current after submit therefore
changes none of the request's steps, and another definition's `definition_mismatch`
cannot fail the step. `run_pipeline` imports each `def:` step's definition in the
calling process when the step runs. `mosaic run --feature def:<name>[@<digest>]` imports
that definition to build the feature, and a run of the feature imports nothing more.
`verify_plan` imports the pinned version of each `def:` step it refits. A process worker
of `run_feature` opens the manifest read-only, registers the dataset's
`feature_definitions` directory with the definition finder and imports the module by its
stable name `mosaic_definitions.<name>__<sha256>`. An object pickled by `save_state`
from the definition's module then unpickles in a later process. `run_feature` itself
does not import a definition. It reads a `def.` producer of its inputs from the sidecar
of the version that the producer's run recorded.

Every other reader reads sidecars under a `load=False` scope: `run_request`,
`step_input_size` (which pins the request's `definitions`), `mosaic pipeline plan` and
`status`, `reconcile`, `cleanup`, the catalogs and the CLI's `features` verbs.
`Dataset.reconcile` rebuilds a `def.<name>` run's feature from the sidecar of the digest
its `params.json` records, and a run of a version that is no longer `current` reports
`ok`. A run whose version files were removed by hand is reported unresolvable and
stepped past. A cleanup judges a `def.<name>` storage as any other: a run of unknown
params reads every run when any version of the definition declares a `str` or `Result`
params field, and a run of a version other than `current` is superseded under the rules
every run follows. `run_cleanup` takes the digests its request pinned. `verify_plan`
refits a `def:` step as it refits a built-in and reports `ok` or `differs`.

Under a disabled scope, `plan_pipeline`, `submit_request` and `run_pipeline` (and so
`mosaic pipeline plan`, `pipeline run` and `pipeline submit`) raise
`FeatureDefinitionsNotAllowed` for a recipe naming a `def:` step, before it is
validated. The error envelope is `kind: "unavailable"`, `reason:
"feature_definitions_not_allowed"`, `detail: {"slug": ...}`. `check_recipe`,
`validation_report` and `mosaic pipeline validate` report the step as a problem instead.

The MCP server runs feature definitions only when its operator allows them:
`ServerConfig.allow_feature_definitions` (default `false`) and `mosaic agent serve
--allow-feature-definitions`. Each of `describe_step_types`, `validate_recipe`,
`suggest_steps`, `patch_recipe`, `plan_recipe`, `submit_pipeline` and `manage_dataset`
runs in the definition scope of the dataset it names, without importing a definition.
With the flag off the catalogs list no `def:` step type, and a recipe naming one,
whether sent whole, read from a file or named by digest or saved name, is refused with
`kind: "unavailable"`, `reason: "feature_definitions_not_allowed"` and `detail: {"tool",
"slug"}`. With it on, each call lists and plans the definitions of the dataset it names
only. `describe_step_types` takes an optional `dataset`, whose definitions it lists
beside the built-ins, and `validate_recipe` and `suggest_steps` need `dataset` for a
recipe sent whole that names a `def:` step. `manage_dataset` gains the action
`define_feature`, which reads `dataset`, `name` and the new field `source` (the
definition file's text) and returns the `DefinitionRecord` in the new
`DatasetChange.definition` (`null` for every other action). It does not ask for
confirmation, is refused without the flag (`detail: {"tool"}`) and on a managed dataset
unless the server allows managed writes, and returns `definition_invalid` with
`detail.findings` for a refused source. The report resource reads a `def.<name>` run's
report when the flag is on and refuses it with `feature_definitions_not_allowed` when it
is off, and the `mosaic://catalog` resources list built-ins only.

### The admission gate counts the memory the kernel cannot reclaim

A memory limit kills a job for the memory the kernel cannot reclaim, which resident
memory does not measure. The admission gate (`--admission-margin`), its per-row estimate
and its budget now use that figure where it can be measured. Under a cgroup limit it is
the cgroup's `anon + shmem`, plus kernel memory under cgroup v2, from `memory.stat`
(`MemoryLimit.nonreclaimable_bytes`, 0 on a `host` source). Without a limit it is the
sum over the process tree of `RssAnon + RssShmem` from `/proc`. Without `/proc`, as on
macOS, the run gates on the tree's resident memory as before. A run fixes one measure at
its base sample and never mixes the two. `EntryOverMemoryLimit` and `peak_bytes_per_row`
are in that measure. Page cache and GPU memory are in neither. The tree's figure is
sampled every 0.5 seconds and at the run's events, so a shorter spike can be missed. A
process worker samples its own `RssAnon + RssShmem` at the same interval while it
applies an entry, which feeds the per-row estimate and the entry's `peak_grown_bytes`,
and it leaves out its own kernel memory. `peak_rss_bytes` is still the tree's resident
memory.

Wire additions of the run-log, all optional to a reader and 0 when absent: the
`resources` event gains `nonreclaimable_bytes`, `peak_nonreclaimable_bytes`,
`base_nonreclaimable_bytes`, `worker_base_nonreclaimable_bytes`, `peak_grown_bytes`,
`peak_in_flight_entries` and `peak_in_flight_rows`. `peak_grown_bytes` is what the
sample with the largest figure and an entry in flight held over the run's base and its
workers' bases, with the entries and input rows in flight at that sample. An entry's
`entry_end` adds `peak_grown_bytes` when the entry ran alone in thread mode or in a
process worker that read its figures, and leaves it out otherwise. `RunCost` gains
`peak_nonreclaimable_bytes`, `base_nonreclaimable_bytes` and
`worker_base_nonreclaimable_bytes`, `None` when unmeasured. `runlog.TERMINAL_STATUSES`
and every run id, version, golden and output are unchanged.

### A run-log with a zero-filled gap still reads the record after it

On a network share (a CIFS share was seen) a run-log can get a block of NUL bytes in
mid-file, glued to the front of the next record. The reader dropped that record, so a
run whose `finished` line sat behind the gap was reported as unfinished. It now removes
the NUL bytes of a line before it parses it, and `mosaic.runlog.run_log_lines` is the
one public split of run-log text into those lines. The run-log resource of the MCP
server (`runs/{eid}/log`) drops the NUL bytes and the lines they leave empty before it
takes the tail. A record still never contains a raw NUL, because the writer escapes it.
No run id and no log format moves.

### `pair-series-correlation` correlates a column between two individuals

`pair-series-correlation` (version 0.1) is a new feature, so the registry grows from 68
to 69. It writes two rows per pair of individuals of one arena (`emits` `pair`,
`relates` `arena-aware`): `group`, `sequence`, `id1`, `id2`, `perspective`, `arena` when
the input has it, `correlation`, `n_samples`, `peak_correlation` and `peak_lag_s`.
`value_column` (default `ANGLE`) is correlated over the frames on which both individuals
have a finite value. `method` is `pearson` or `circular`, the Fisher-Lee correlation of
two angles in radians. A pair with fewer than `min_samples` (10) frames, a series that
does not vary, or angles that all agree has a NaN correlation. With `max_lag_s` set,
`peak_correlation` is the largest correlation over the lags of whole frame steps within
it, and `peak_lag_s` is that lag in seconds, positive when `id2` follows `id1`; both are
NaN without it. `correlation`, `n_samples` and `peak_correlation` are symmetric, and
`peak_lag_s` changes sign on perspective 1. An entry with no pair has no rows. The lags
read the rate that `time` measures, so a table with uneven steps logs the irregular-time
warning that names `resample-tracks`. No existing run id moves.

`mosaic.core.timebase` gains the public `row_frames`, the frame of each row of a table:
its `frame` column, or the rank of its `time` where it has none.

### Export-store copies under ffmpeg 8.1 and later

`export-store` refused every store whose chunks it copies under ffmpeg 8.1 and later,
which includes the ffmpeg 9 that a fresh conda-forge install gets. The copy measured a
rate other than the store's (15.36 fps for a 30 fps store) and was not written. From
8.1, ffmpeg's `setts` filter rescales the timestamps it computes into the time base it
is given, and the copy had already computed them in that time base. The copy now sets
`setts`'s `prescale` where the installed ffmpeg has it, and every version stamps the
exported frames alike. No run id, export name or recipe hash moves.

### Time-weighted duration and share aggregations

`sequence-aggregate` and `individual-aggregate` take two more values of `aggs`.
`duration` sums the seconds that each row stands for, over the rows where a column has a
value, or over those above `threshold`. `share` gives the fraction of the seconds that a
column holds each of its values, one `<column>_share_<value>` column per value. Both
weigh a row by its `time`, so an input that dropped frames is measured by the seconds it
covers. `categories` fixes the share columns, so that entries with different values write
the same columns, which `mosaic summarize` needs across entries. `frame-aggregate`
accepts neither.

`sequence-aggregate` goes from 0.3 to 0.4 and `individual-aggregate` from 0.2 to 0.3.
Every run id of either feature moves, while its params hash stays: the new values of
`aggs` leave every dump as it was, and an unset `categories` leaves the dump. A plan
finds the earlier runs superseded and computes the steps again. `frame-aggregate` and
`label-statistics` keep every run id and output.

`mosaic.core.timebase` gains the public `row_seconds`, the seconds each row stands for
per series, and `frame_step`. In the column contract, `ParamColumn` takes `families` and
`members`, `NamedColumns` takes `possible_prefixes`, and `ParamIs` reads a list field.
Every verdict on a scalar field and every `ParamColumn` without `families` is unchanged.

### Runs record their cost, and a step can be probed

Inside a pod or a SLURM job, `psutil` reports the node's memory, so
`--min-free-memory-fraction` protected nothing. `run_feature`'s floor, the check before
`load_run_matrix` fills its array, the fit headroom of the feature library and the
plan's memory figure now read the limit that applies: the smallest cgroup `memory.max`
(version 2) or `memory.limit_in_bytes` (version 1) from the process's cgroup up to the
root, less the inactive file cache. A limit at or above the host's memory, macOS and a
host without cgroup files read as the host's memory, as before. `MemoryFloorReached`
names the container or the host.

`ParallelWire.memory_total_bytes` and `memory_available_bytes`, which `plan_recipe`
returns to mosaic-api and the MCP, now hold that limit and what is left under it. In a
container this is a change of meaning, and on a host the figures are the same. The
run-log's `min_available_bytes` and `total_memory_bytes` keep their host meaning. No run
id, version, golden or output moves.

Every feature run now records its cost on its run-log. Each computed entry's `entry_end`
carries `wall_seconds`, `apply_seconds`, `input_rows`, `in_flight` and `cpu_seconds`, and
the `resources` event carries the run's CPU and wall time, the memory limit and its
source, the run's base memory, the fit's time, peak and input, and a per-row memory
estimate. Measuring begins before the fit, so `resources` is written every 2 s during a
fit as during apply. `run_feature(measure_worker_base=True)` measures one process
worker's own memory after the last entry. `process_apply_worker` returns the output, the
uneven-time notices and the worker's memory, whose base leaves out the table it was handed,
and `effective_parallel` takes `process_capable` in place of `needs_scope`. `EntryPool`
measures with a `MemoryWatch` the caller passes, reports a `ResourceReport` to
`on_resources` where it reported keyword fields, and takes `on_dispatch`, `on_computed` and
`floor_at_submit` beside the public `drain_one` and `wait_for_memory`, which `run_feature`
uses to hold an entry back before its table loads.

`--admission-margin F` on `mosaic run`, `mosaic pipeline run` and
`mosaic pipeline score` (`ParallelSettings.admission_margin`,
`run_feature(admission_margin=...)`) turns on an admission gate for a run with several
workers: the first entry runs alone, entries start largest first, and an entry starts
beside others only when its predicted peak, times the margin, fits the memory available
under the limit plus the run's own, less the floor. An entry predicted over the limit
less the floor even alone raises `EntryOverMemoryLimit`, and the entries written are
kept. The gate is off by default. For every run with several workers the memory floor
now waits before an entry's table is loaded rather than after.
In process mode `EntryOverMemoryLimit` also offers thread mode, since its prediction
counts the live workers' own memory.

`mosaic.run_cost.read_run_cost(run_dir, execution_id)` reads what an attempt cost from
its run-log as a `RunCost`: the memory limit and peaks, the fit, one worker's CPU, the
seconds and memory per input row, how two threads compare with one, and how the attempt
ended. It imports the standard library only, as `mosaic.runlog` does.
`mosaic.runlog.read_run_records`, `fold_run_records` and `last_attempt_records` are the
log's parse, fold and the records after its last `started`, which `read_run` and the
entry-error readers use, and `record_count`, `record_seconds`, `record_text` and
`record_flag` read one field of a record, empty when it is absent or of another type.

`mosaic pipeline input-size --manifest M --request R --step S [--json]` reports how much
one step of a submission reads before it runs: its entries and the footer rows of their
input files, the entries a plain attempt would compute, and every one of those entries
with its rows, largest first. It plans the step as the step plans itself, writes nothing
and takes no lock. A step that cannot be measured yet (an op, or a step below one that
has not written what it reads) reports `inputs_ready` false and why, and `run_id` is
null where the plan cannot name the run yet. `step_input_size` returns the same
`StepInputSizeWire`: `request_id`, `step`, `kind`, `inputs_ready`, `reason`,
`scope_dependent`, `fits`, `entries`, `entries_to_compute`, `rows`, `rows_to_compute`,
`largest_entry_rows`, `columns_max`, `entries_to_compute_by_rows` and `run_id`. Each item
of `entries_to_compute_by_rows` is an `EntryRowsWire` with `group`, `sequence`, `rows` and
`token`, the `group:sequence` form `--step-entries` takes.

**A step can be probed, or run over some of its entries.** `mosaic run --graph-request R
--step S --probe N --execution-id ID` computes the N largest entries (1 to 3) of one
step, the first alone and then two at once in threads behind the admission gate (three
give one entry alone and one pair), and measures one worker's own memory when the feature
can run in processes. `--step-entries group:sequence` (repeatable) computes the entries
named, with the caller's workers. Each needs `--graph-request` and an `--execution-id` of
its own, and the two exclude each other. An id equal to the step's own, which is the
step's status, is a usage error and writes nothing. `--probe` refuses `--workers`,
`--parallel-mode`, `--min-free-memory-fraction`, `--admission-margin` and `--overwrite`,
and `--entries` and `--scope` beside `--graph-request` stay refused, the message now
naming `--step-entries`. The JSON payload gains `subset` (`""`, `probe` or `named`) and
`entries_asked`. `execute_step(subset=...)` takes a `ProbeSubset` or a `NamedSubset`
(`mosaic.core.pipeline.graph.subset`) and returns `StepOutcome.subset` and
`StepOutcome.entries_asked`. The subset, the margin and the flags enter no recipe,
request, run id or `params.json`. The step's own attempt afterwards computes the rest and
serves the subset's entries from the cache, and the request's status reads only that
attempt, so a finished probe never reads as a finished step. A probe's failures count
toward backoff and quarantine like any attempt's, and a probe leaves out an entry inside
its backoff.

A step that will not run a subset is refused with the new reason `subset_refused` (exit
65, status `failed`, `RefusalReason` and `StepRefused`), and `detail["cause"]` is
`scope_dependent` (the step's run id is its set of entries, so a subset would be
another run), `op_step`, `stand_in` (the request binds or pins the step) or
`outside_target` (a named entry the step does not hold). It is refused before a bound or
cached answer is recorded, so the log of a refusal holds no `probe` event.
`RunCost.refusal_reason` and `refusal_cause` tell it apart.

Wire additions of the run-log: a new `probe` event, written right after `started`, with
`request_id`, `step`, `entries` and `kind` (`probe` or `named`); a reader that does not
know it ignores it. `RunLogSnapshot.probe` and `RunStatusWire.probe` are true for an
attempt whose last `probe` event has kind `probe`, and false for a log without one,
which every old log is. `run_status_wire` and `list_runs` show such an attempt with its
step's storage as `target`. `JsonlRunLog.resources` takes a `ResourceReport` in place of
keyword fields, and an entry's end takes an `EntryMeasure`.
The `resources` event's keys, all optional to a reader and empty when absent, are
`workers`, `parallel_mode`, `peak_rss_bytes`, `min_available_bytes`, `total_memory_bytes`,
`feature`, `feature_version`, `process_capable`, `cpu_seconds`, `wall_seconds`,
`memory_limit_bytes`, `memory_limit_source` (`cgroup_v2`, `cgroup_v1` or `host`),
`limit_peak_bytes`, `base_rss_bytes`, `fit_seconds`, `fit_peak_rss_bytes`,
`peak_bytes_per_row`, `admission_margin`, `admission_waits`, `fit_entries`,
`fit_input_rows`, `worker_base_rss_bytes` and `apply_wall_seconds`. An entry's `entry_end`
adds `wall_seconds`, `apply_seconds`, `input_rows`, `in_flight` and `cpu_seconds`.
`runlog.TERMINAL_STATUSES` and every run id, version, golden and output are unchanged.

### ROI occupancy and arena geometry

The `pydantic` requirement rises from `>=2.12` to `>=2.12.3`. `Field(exclude_if=...)`,
checked at 2.12.3, lets an arena's boundary and regions of interest leave a dump while
unset, so that a layout without them keeps its digest and its file bytes.
`mosaic.core.regions` declares the shapes (`circle`, `ring`, `rect` and `polygon`) and
the named `Roi` that those regions are made of.

An arena may carry a `boundary` (a circle or a polygon, with its `kind` written) and a
list of named `rois`, and `ArenaLayout.single(boundary, ...)` builds a one-arena layout
around a boundary. An arena's boundary must lie inside its region once clipped to the
frame, and its ROI names are unique. A layout without either keeps its digest, its
file bytes and every `assign-arenas` run id: `exclude_if` leaves both fields out of a
dump while they are unset. A layout with either gets a new digest and a new file, and a
toolkit older than this change refuses that file. `ArenaLayout.assignment_digest()` is
the digest without them, and `ArenaLayoutSummary.assignment_digest` carries it in
`describe_dataset`, `mosaic describe --json` and `mosaic arenas show --json`.
`manage_dataset`'s `arena_layout` is a JSON object in the wire schema, so the tool's
input schema no longer lists the layout's fields. The server validates it as an
`ArenaLayout` and answers `invalid_arenas` with a `detail.errors` list of `field` and
`message` pairs.

`mosaic arenas set` takes `--circle CX,CY,R`, which declares one circular arena through
`ArenaLayout.single` (`--capacity` applies to it) and is exclusive with `--layout` and
`--xs`/`--ys`, and `--rois FILE`, a JSON list of `Roi` that every arena of a grid or
circle carries and that `--layout` refuses. `ArenaLayout.grid` takes the same list as
`rois`, and a grid without it keeps its digest. A validation error fails with the
validator's message. `mosaic arenas show` prints each arena's boundary kind and ROI
names, and `--json` the whole layout.

`assign-arenas` reads the assignment digest, so no existing run id, variant id or
composition moves, and adding a boundary or ROIs to a layout recomputes nothing. A
layout file that is missing, unparsable or edited against the digest in its index row
now fails only the entries that read it, and a bad file outside the scope no longer
refuses the op. An unreadable index or a key declared twice still refuses it.
`Dataset.arena_layout` no longer takes `declared`.

A feature can declare `arenas` in `consumed_roots`. Its index rows then record each
entry's layout digest as the `arenas` composition, so a changed layout recomputes its
recording's entries under the same run id, and an entry that gains a layout recomputes
once. A scope-dependent feature also hashes the digests into its run id. The inventory
(`drifted_entries`) and provenance (`reached_by(..., "arenas")`) compare the recorded
digest with the current one. An entry without a layout, or whose cameras find
different layouts, has no `arenas` composition. While the arenas index cannot be read,
no entry has one, so every run that recorded one reads as drifted, and one note on
stderr names the index. A feature that does not declare `arenas` reads neither index,
except an `arena-blind` one: its guard counts an entry's arenas from the `n_arenas` of
the index rows and opens no layout file, so a layout file that cannot be read no longer
refuses a run of such a feature. An index that cannot be read still does.

`roi-occupancy` (version 0.1) is a new feature, so the registry grows from 67 to 68. It
writes one row per input row (`emits` `individual`): the metadata columns, `arena` when
the input has it, `in_<roi>` (nullable boolean) and `dist_<roi>` (pixels, negative
inside) for each region of `rois` in order, `roi` (the first region in `priority` order
that holds the row, else `none`), and with `center_distance` `arena_center_dist` and
`arena_radius_norm`. A region is defined inline or named from the row's arena. A row
without a position has null `in_` values and `roi` and NaN distances. It declares the
`arenas` root only when its params read the layout, and computes in `image_px`: it
refuses an input made by `scale-to-cm` or `scale-to-bl`. `boundary="estimate"` fits each
arena's boundary to the positions of its rows instead of reading the layout: a circle
centered on the box of the `estimate_quantile` and `1 - estimate_quantile` quantiles of
`x_col` and `y_col`, with the mean of its half-width and half-height as radius, or that
box as a rect. The fit is written as columns constant within an arena: `boundary_cx`,
`boundary_cy` and `boundary_r`, or `boundary_x0`, `boundary_y0`, `boundary_x1` and
`boundary_y1`, and `boundary_rows`, the positions it read. An arena with no position
fails its entry. Stored and inline regions placed relative to the arena resolve against
the fit, and no layout is read unless a region is named from the arena. The fit pools
every frame of the arena, so `temporal_reach` is unknown under `estimate` and `0`
otherwise.

A feature reading a track-shaped `Result`, such as the output of `trajectory-smooth`, is
now shown the spaces of the tracks behind it, at plan and at run, through each
track-shaped run between them. A feature declaring fewer spaces is refused with
`schema_family_mismatch`: `roi-occupancy` over `trajectory-smooth` over `mosaic_cm_v1`
tracks is refused by `plan_pipeline` and by `run_feature` with one message. A derived
`Result`, such as the embeddings of `pose-egocentric`, shows its reader no space, and no
run id moves. The tables behind a run are its recorded tracks variants, then the
unlabeled tables for the entries none of them holds, so a part-migrated dataset is
checked too. `RunParams.consumed_tracks_variants()` names the variants on a run's tracks
edge, and `run_is_track_shaped` answers whether a stored run's output is track-shaped.

### Run summaries across entries

`load_run_matrix` raises classified errors, so `error_envelope` renders each refusal
with a kind (`not_found`, `conflict`, `invalid` or `unavailable`) and the feature and
run it concerns. The base types are unchanged: `RunNotFound` and `RunOutputsGone` are
`FileNotFoundError`, `RunIndexEmpty`, `RunIncomplete`, `RunColumnsConflict` and
`RunReadInvalid` are `ValueError`, `RunTooLarge` is `MemoryError`, and
`AmbiguousRunLeaf` is `AmbiguousTrackLeaf`, so a caller that catches the old type
catches what it caught before. The messages are the same. Every `ClassifiedError`
now survives the pickle a process worker sends its parent, which `PreviewInvalid` and
the other errors with their own `__init__` arguments did not.

`load_run_matrix` is two public steps, exported from `mosaic.core.pipeline`:
`plan_run_read` reads the index and the footers into a `RunRead`, and `read_run` checks
memory and reads the values. `load_run_matrix` calls both and keeps its signature.
`plan_run_read` takes `keys`, columns of any type read beside the identity and added to
`RunMatrix.index` after the identity columns. A numeric key is not a value, so
`columns=None` leaves it out. `RunRead.key_kinds` records each key's Arrow kind in every
entry, `null` for an Arrow null column. A key that no entry writes is `RunReadInvalid`
listing the columns, and a key that some entries lack is `RunColumnsConflict` naming
them. A key named twice is read once, and `group`, `sequence` or an identity column the
run writes, named as a key, is the index's own column and is not read again. The memory
check counts a key as an identity column, at 8 bytes a cell.

`frame-aggregate`, `sequence-aggregate` and `individual-aggregate` take `keep_columns`,
columns of the input that the output carries after its reduction keys (after `time` for
`frame-aggregate`), so a label such as Tracktor's `strain` reaches the summary rows. A
kept column must take one value over the rows reduced together after `filter_expr`, null
counting as a value, and the input must hold it. A group that disagrees, or a missing
column, raises from `apply`. The refusal of a disagreeing group names the column, its key
and up to five values, and that of a missing column names the column. The run records an
`entry_error` and lists the entry in `Result.failed_entries`.
The row `sequence-aggregate` writes for an entry whose `filter_expr` keeps no row holds
each kept column from the entry's rows before the filter, under the same one-value rule,
so the entry joins its group with a count of 0.
`group`, `sequence`, `frame`, `time`, `id`, `id1`, `id2`, `perspective`, `arena`, a name
in `columns` and `subgroup_col` are refused. An empty `keep_columns` is left out of the
run identity, so every existing run id stays, the versions stay, and the runs downstream
of an aggregate keep theirs.

Pipeline validation reads `keep_columns` as a column the aggregate needs and provides. A
plan refuses a kept column that the declared columns of a feature input cannot provide,
and cautions instead when `"tracks"` is among the inputs, since the tracks table's
columns are not declared. A label of the tracks table, such as Tracktor's `strain`,
reaches the aggregate of an individual-level feature through
`"inputs": [{"step": "speed"}, "tracks"]`. The tracks come second, so a payload column
that both hold is read from the feature, and the tracks' copy is `<column>__1`.

`summarize_run(ds, run, by=..., columns=..., where=...)`, exported from
`mosaic.core.pipeline` with `RunSummary`, counts and describes one run's rows by group:
per group `n_rows` and `n_entries`, and per group and column `n`, `n_missing`, `mean`,
`sd` (`ddof=1`), `sem` and `median` over the finite cells. A key is `group`,
`sequence`, an identity column the run writes or any other column, such as a kept label.
Groups are the key combinations that rows hold, sorted by the keys in order. A row with
a null key is counted in `rows_without_key`, an entry without rows in
`entries_without_rows`, both before `where`. A key takes one type across entries: an
entry's all-null column fits any type, integers stored as floating point in one entry
merge with another's integers, and text, booleans and numbers that mix are refused as
`SummaryConflict` (kind `conflict`), as is a mixed integer and floating key holding a
value of magnitude at least 2**53. A run with a `frame` or `time` column, a key of
another type, a `by` or `where` key that is also a value, a `by` key named as a summary
column, and a `where` key without values are refused as `SummaryInvalid` (kind
`invalid`). Both are `ValueError`, and the reader's refusals pass through. The reader's
errors and the summary's share one base, `RunError` in
`mosaic.core.pipeline.run_errors`, which carries `feature`, `run_id`, `entries` and
`columns`.

`summarize_run` takes `tests`, `kruskal`, `mannwhitney` or both, over the finite cells
of each column. `RunSummary.kruskal` has one row per column from `scipy.stats.kruskal`
across the groups with a value: `k`, `n`, `statistic` (H), `df` and `p`.
`RunSummary.mann_whitney` has one row per column and pair of groups from
`scipy.stats.mannwhitneyu(alternative="two-sided", method="auto")`, with `statistic`
the U of the first group, and `p_holm`, Holm's step-down adjustment over the pairs of
that column that have a `p`, whose count is `comparisons`. Columns are not adjusted
against each other. A row without a statistic names its `reason`: `too_few_groups`
with fewer than two groups holding values, `no_values` for a pair with a side without
values, and `no_variation` when every value the test reads is equal, in which case scipy
is not called. `mannwhitney` over more than `MAX_PAIRWISE_GROUPS` (12) groups is
refused as `SummaryInvalid` before any test runs.

`mosaic summarize REF` prints `summarize_run` for a feature run: the groups, the statistics
of each column and each test asked for. It takes `--by`, `--column`, `--test` (`kruskal`
or `mannwhitney`), `--where KEY=VALUE`, `--entry`, `--group`, `--allow-partial` and
`--manifest`, and opens the dataset read-only. Values of one `--where` key are
alternatives, and a value matches a key of any type that it reads as: `--where n_inds=1`
keeps the integer 1, and `--where code=1` keeps the text `"1"`. A tracks or labels variant
ref is refused as `invalid` naming `ref`. Notes on stderr give the rows without a key, the
entries without rows, the entries missing and an unfinished run. `--json` prints
`RunSummaryWire`, exported from `mosaic.core.pipeline`: `ref`, `by`, `columns`,
`n_entries`, `missing`, `finished`, `entries_without_rows`, `rows_without_key`,
`max_rows_per_entry`, and the `groups`, `statistics`, `kruskal` and `mann_whitney` items,
each key as an object (`key`, or `a` and `b` for a pair). An entry is a
`[group, sequence]` pair and every non-finite float is `null`.
`run_summary_wire(summary, ref)` builds it, and `PreviewOutput` in
`mosaic.core.pipeline.run_summary` is a root model over `ArtifactPreview` and
`RunSummaryWire` whose schema is their `anyOf` under `"type": "object"`.

The MCP tool `preview_output` takes `mode`: `entry`, the default, previews one entry as
before, and `summary` returns the `RunSummaryWire` of a feature run, as
`mosaic summarize --json` prints it, so the server stays at 16 tools. `summary` mode
takes `by`, `tests`, `where` (values by key, read as `mosaic summarize --where` reads
them: a string such as `"1"` also matches an integer key, and a JSON number or boolean
stays as it is), `groups` (the dataset groups to read) and `allow_partial`, reads
`columns` as `summarize_run` does, and ignores `max_columns`, `listed` and `limit`.
`group` and `sequence` are now optional: `entry` mode requires both and refuses the
summary arguments, and `summary` mode refuses both. A tracks or labels variant ref is
refused as `invalid` naming `ref`. The tool's output schema is `PreviewOutput`, the
`anyOf` of `ArtifactPreview` and `RunSummaryWire`, and an entry-mode result is
unchanged. A summary above the result budget is refused naming `where`, `columns` and
`by`, and points at the CLI and Python, which return it whole.
`ToolBackend.preview_output` returns `ArtifactPreview | RunSummaryWire`, and an
`ApiBackend` answers `summary` mode or refuses it with a classified error rather than
raising. `KeyValue` and `SummaryTest` are in `mosaic.core.pipeline.summary_arguments`,
and `summarize_ref(ds, ref, ...)` in `mosaic.core.pipeline.run_summary` reads a run by
its address and returns the wire model.

### `event-response` measures a value around each event

`event-response` (version 0.1) is a new feature, so the registry grows from 66 to 67. It
writes one row per individual and event (`emits` `individual`): `group`, `sequence`,
`id`, `arena` when the input has it, `event`, `onset_time`, `baseline_mean`,
`response_min`, `response_mean`, `recovery_latency_s`, `recovered`, `n_baseline` and
`n_response`. `value_column` (default `speed`) is measured over `baseline_s` (10) before
each onset and `response_s` (30) from it. The latency is the time from the onset to the
first value at or above `recover_fraction` (0.9) times the baseline after the response
window's minimum. It is NaN with `recovered` false when the value does not return, 0
when the minimum is at or above that level, and NaN with `recovered` null (a nullable
boolean) when the baseline or the response has no value. Onsets come from exactly one of
`onset_times`, the rising edge of `onset_column` (`onset_value` names the active value
of a text column such as Tracktor's `stimuli`), or the runs of `onset_classes` in a
`labels` kind. Windows and latency select rows by the `time` column in its own units and
read no frame rate or time step, so a table that dropped frames is measured by its
seconds. The first row of an individual is never an onset. The aggregates skip the nulls
of a nullable boolean or integer column and write its aggregates as floats, so
`individual-aggregate` over `recovered` runs. No existing run id moves.

The editor catalog's `needs_ground_truth` rule changes: a `GroundTruthLabelsSource`
field marks a step type as dependent only when it is required. `event-response` and
`probability-ensemble`, whose `labels` field also accepts `None`, are no longer marked,
so mosaic-app's picker offers them on a project without ground-truth labels. mosaic-api
reads the same flag. Every other entry's flag and every `ground_truth_fields` is
unchanged.

### A declined or unanswered `open_duplicate` names the open requests

When `submit_pipeline`'s confirmation is declined or unanswered and its conditions
include `open_duplicate`, the `confirmation_declined` or `confirmation_unanswered`
envelope names the open requests and their shared steps in its message and lists them in
`detail.duplicates` (`request_id`, `steps`, `steps_omitted`). Where `open_duplicate` is
the only condition, the message says to wait with `get_request_status` and
`wait_seconds` and submit again, and the same request is declined again while one
stays open. The `confirmation_required` finding lists them too. A decline of any other
condition is unchanged. `ConfirmationFinding` gains a defaulted `duplicates` field, and
the two envelope builders a defaulted `duplicates` argument.

### Features read `time` and a table that dropped frames keeps its timing

Every track schema carries `time`, and a feature now turns a step into seconds with it
instead of a constant frame rate. `core/timebase.py` is the one reading: the seconds
between rows, a rate measured as the frame span over the time span, and a warning
(logged as `[<feature>] the time column steps unevenly ...`, naming the largest gap
and `resample-tracks`) from a method that reads its rows as evenly spaced. A run
records each such warning per entry as a `time_irregular` run-log event, an ordinary
event that is neither a status nor terminal and that a reader which predates it
ignores. `entries_time_irregular` of the run-log snapshot counts them, and the run and
request status (`mosaic status`, the MCP status tools) carry the count and the first 20
(`time_irregular`, `time_irregular_has_more`). The log line stays.

- **Removed params, so a recipe that sets one fails validation by name:** `fps` of
  `speed-angvel`, `collective-motion-metrics`, `trajectory-smooth` and
  `social-motion-summary`, and `sampling` (`fps_default`) of
  `nn-delta-response`, `neighbor-delta-response`, `approach-avoidance`,
  `individual-wavelet` and `pair-wavelet`. `pair-position` and `pair-egocentric` keep
  `sampling.smooth_win` and lose `fps_default`. `keypoint-kinematics`,
  `pair-keypoints`, `label-statistics` and `temporal-stack` keep an explicit optional
  `fps` that overrides the measured rate and the warning.
- **`trajectory-smooth`'s `speed_threshold` is always per second,** and a step allows
  the move its seconds allow, so a 1.4 s gap allows a 1.4 s move. It was per frame
  when `fps` was unset.
- **A turn rate of the two delta-response features** divides by the seconds its window
  spans. `pair-position`, `pair-egocentric`, `pair-facing`, `orientation-rel`,
  `pair-interaction-filter`, `visual-network`, `pair-posedistance-pca`, `attention-target`,
  `pair-keypoints`, `pair-world`, `approach-avoidance`, `body-scale` and `hidra` write the
  `time` of each frame, which
  `pair-wavelet` and `temporal-stack` read their rate from. `temporal-stack` pools over
  `win_sec` seconds at the measured rate, so its pooled statistics declare no temporal
  reach unless `fps` is set.
- **`label-statistics`** gives a bout the sum of its rows' seconds, each row lasting
  the time to the individual's next row.
- **`resample-tracks` interpolates on `time`** and builds its grid from the time span.
  A `frame_rate` or `fps` column the source carries is rewritten at the target rate
  and never read, so a table stating two rates no longer fails. A target time within
  a thousandth of a step of a native sample, or within the resolution of a float32
  `time`, is that sample.
- **BORIS (`boris_aggregated_csv`, `boris_pandas_pickle`) and the custom template map
  an event second to the last frame of the entry's tracks whose `time` is at or before
  it,** which is `int(t * fps)` on an evenly timed table. The seconds are the entry's
  own, so a division's events count from its start and its tracks' recording clock is
  read back by the division's time offset. An event that starts before the first track
  time starts on the first frame, one that ends before it or starts after the last is
  dropped, and an entry without tracks keeps `int(t * fps)`. The label variant id of
  these converters names the tracks variant the labels were placed on, as a
  `tracks_variant` term beside the params: the `tracks_run_id` given, else the variant
  the entries the labels name resolve to, and `null` when the dataset has no tracks. A
  conversion refuses, by name, entries the labels name that resolve to different tracks
  variants without a `tracks_run_id`; an unrelated entry with several variants no longer
  refuses it. An entry that has no tracks in the variant is not converted at
  `int(t * fps)`: it is a failed entry (an `entry_error` run-log event, listed in
  `LabelConversionOutcome.failed_entries`, `partial` in `mosaic convert-labels`), and
  the step raises `AllEntriesFailed` when every entry is lost. A direct conversion
  (`mosaic convert-labels`) writes it once its tracks exist. A pipeline resubmit reads
  the labels step complete and does not retry it. Labels placed on the resampled tracks are therefore a label
  variant of their own, and a conversion against another tracks variant never keeps a
  file of a different frame axis. A label row made from tracks records the `tracks_raw`
  source root beside `labels_raw`, and the label payload of such an entry is on the
  tracks table's axis. `convert_all_labels`, `mosaic convert-labels --tracks-run-id` and
  the `convert-labels` step take `tracks_run_id`, the tracks variant to place labels on,
  and `Dataset.label_conversion_variant` takes it too. A `convert-labels` step runs
  after every step of its recipe that writes tracks, whatever its converter, and its
  identity is left unresolved in a plan that has several such steps and no
  `tracks_run_id`. The tracks of an entry whose label file is kept are not read.

Plugin versions: `speed-angvel` 0.3, `collective-motion-metrics` 0.3,
`trajectory-smooth` 0.3, `pair-position` 0.2, `pair-egocentric` 0.3,
`approach-avoidance` 0.5, `nn-delta-response` 0.4, `neighbor-delta-response` 0.2,
`social-motion-summary` 0.4, `individual-wavelet` 0.2, `pair-wavelet` 0.3,
`label-statistics` 0.2, `keypoint-kinematics` 0.2, `pair-keypoints` 0.3,
`temporal-stack` 0.6, `hidra` 0.3, `resample-tracks` 0.2, `pair-facing` 0.3,
`orientation-rel` 0.3, `pair-interaction-filter` 0.3, `visual-network` 0.2,
`pair-posedistance-pca` 0.4, `attention-target` 0.3, `pair-world` 0.2, `body-scale` 0.2,
`boris_aggregated_csv` 0.5, `boris_pandas_pickle` 0.5, the custom template 0.4 and
`modified_boris` 0.2. The feature run ids and the
`resample-tracks` and label variant identifiers of those move.

### An interrupted `convert-tracks` plans the files left

A `convert-tracks` step is measured against the raw rows of its `source_format`
instead of the tables the dataset already holds, so a conversion that stopped part way
reads pending: the plan reports its coverage as the entries converted of the entries
the raw rows name (`CoverageShort`), and a resubmit converts only the rest. Before, a
variant with 6 of 10 files converted read complete and the step read `cached`. A raw
file that names no sequence, such as a CalMS21 file, stands in that coverage as the
entry `["", <path relative to the dataset root>]` until a table records it as its
source, and then leaves it. Only the plan's coverage of the step changes: no run id,
table or index row does.

### A time window filters on `time` and needs no frame rate

`filter_start_time` and `filter_end_time` of a feature run, a recipe step's `run` block
and `Pipeline` keep the rows whose `time` is in `[start, end)`, in seconds. They no
longer convert to frames with `meta.fps_default`, so a plan accepts a time window on a
dataset with no frame rate, and on a table that dropped frames the window keeps exactly
the rows whose `time` falls in it. A table with no `time` column refuses the window.
The run id carries the bounds as seconds in a `_time_range` term, and `params.json`
records `_time_range` beside `_frame_range`. The inventory's artifact detail
(`ArtifactDetailWire`) gains `time_window` beside `frame_range`. The run ids of runs
with a time filter change, and a rerun with the same recipe writes them again under the
new ids; a run without one keeps its id. `resolve_frame_range` and
`TIME_FILTER_NEEDS_FPS` are removed from `mosaic.core.helpers`, and a plan no longer
reports a problem at `run.filter_start_time`. A frame filter and the time filter that
equals it at the dataset's frame rate are now two runs. A time window with
`overlap_frames` is still refused.

### `mosaic agent serve` starts with no dataset when it has a dataset root

`mosaic agent serve` refused to start unless a dataset was named, though
`manage_dataset` creates one inside a `dataset_roots` directory and serves it at once.
It now refuses only when it has no dataset and no `dataset_roots`. With roots it starts
empty, `list_datasets` returns an empty list, and a dataset root that does not exist yet
holds none instead of raising `NotADirectoryError`. No run id or table moves.

### `convert-tracks` fails when every entry fails

`mosaic convert-tracks` prints `"status": "failed"` and exits 1 when no entry converted,
and `partial` with exit 0 when some did. The `convert-tracks` op raises
`AllEntriesFailed` in the same case, where it raised a `RuntimeError`, as it still does
for a partial run. `ConversionOutcome.converted` counts the entries written or current,
where it also counted the entries that failed, so `converted` in the JSON result and
`entries_written` in the run-log no longer include them. No run id and no table moves.

### A scan reports the files it drops, and a source can group by path

`mosaic scan --json` and `manage_dataset` `scan` return `findings`, each naming its
source: a tracks, labels or media source whose path is missing or a dangling link, a
listed file that a rule skips (a resource fork, a tracker's generated file), and a group
pattern that matches no file. Each is also warned of on stderr, and `sources add` warns
of a missing path and still declares the source. A scan of a source whose path is
missing leaves the rows that source indexed, where it deleted them, and a scan of a
present path still drops what the path no longer holds. A tracks or labels files source
indexes every listed file that exists, whatever its suffix, where it indexed none.
`--group-pattern` searches the file stem, as it always did, and its help now says so.
The new `--group-path-pattern` (a source field, and a `manage_dataset` argument)
searches the path relative to the source and takes its first capture group, and excludes
`group_pattern` and `group_from`. A manifest with a source declaring it is written at
version 5, which mosaic 0.21 and earlier refuse with `ManifestVersionError`. A manifest
without one keeps its version, and no run id moves. `Dataset.scan_tracks` and
`scan_labels` return a `RawScanResult` (`path`, `findings`) in place of the index path.

### Short tracks and filtered entries no longer fail or blank a run

`speed-angvel` smooths an id shorter than `smooth_window` with the largest odd window
that fits, and leaves an id under 3 rows unsmoothed, where it raised and failed the
recording. `pair-position` and `pair-egocentric` write NaN velocity for a pair that
shares a single frame, where `np.gradient` raised. Neither changes the output of a valid
input, so their run ids stay. `track-subsample` moves to 0.4: `uniform` strides over
frames and keeps every row of a kept frame, where it strode over rows and kept some
animals of a frame and not others, so `target_frames` counts frames for `uniform` and
its run ids change. `sequence-aggregate` moves to 0.3: an entry whose `filter_expr` keeps
no row writes one row per group with 0 for `sum` and `count` and NaN for the other
aggregations, where it wrote no row, so `load_run_matrix` read the run instead of
refusing it for entries that differ in columns. Its run ids change.

### `convert-tracks` and a feature run cost the same per entry at any size

`convert-tracks` and `resample-tracks` write the tracks index once for each batch of
tables, where each table reread and rewrote the whole index, and `run_feature` no longer
runs a full garbage collection after each entry, rebuilds the map of its entries for each
one, or writes its feature index every ten rows however large the index is. On a
Tracktor dataset, `convert-tracks` over 800 entries with four threads went from 13.7
to 53.2 entries a second, and over 8,400 entries with six threads from 4.5 entries a
second (1,880 s) to 132 (63.6 s). `speed-angvel` over 800 entries with four threads went from 6.2 to
32.5 entries a second, and over 8,400 entries with six workers from 1,572 s (5.3 a second,
process mode) to 205.6 s in thread mode and 90.8 s in process mode. The tables, the index
rows and the run ids are those of the earlier code, which the golden and parallelism tests
and a comparison of the 8,400 tables and rows of both runs check, apart from the write
times in a row. A batch of tables is published when a thousand are waiting, or when the longer of ten
seconds and four times the duration of the last write has passed since it ended, so a
killed run leaves the tables of one batch without rows, and those are made again. A batch
that names a colliding entry is refused before any table moves. A rerun of `convert-tracks`
over entries already converted reads the tracks index and the source compositions once,
where it read both for each entry (`ConversionFacts`), and a worker is handed the facts of
its own entries. When a run with workers is under its memory floor with nothing in flight,
it collects garbage once before it stops.
`write_tracks_rows` writes a batch of `TracksRowDraft` in one read-modify-write of the
index, and `Scope.selecting` returns the test that `Scope.selects` applies, built once
for a caller that tests many entries. The index of a feature run lags the outputs by the
rows written in the last two seconds, or in four times the cost of the last write.

### Planning a recipe over thousands of entries takes seconds

`plan_recipe` and `submit_pipeline` on a dataset of 8,400 entries took 216 s and 244 s
cold and 20 s and 42 s warm, on a recipe of `convert-tracks`, `speed-angvel`,
`nearest-neighbor` and `sequence-aggregate` with the first two finished. They take 11 s and
8 s cold and 3 s and 3 s warm. A plan, its fingerprint and its steps are unchanged.
The inventory checked each variant row's table by a pass over the whole index per row,
the planner built the set of selected entries once per entry tested, and
a run's outputs were matched to entries by every stem against every key. Each is one pass
now. `submit_pipeline` records the plan it reviewed unless an index moved since
(`submit_request(reviewed=ReviewedPlan(...))`, `InventoryCache.generation`), and plans
again when one did. `InventoryCache.revalidate` rereads the `feature` kind alone when only
a feature index moved, and every kind otherwise, and keeps the parquet footers that parsed
by path, size and modification time (`ParquetFooterMemo`). `Dataset.resolve_paths`
resolves a list of stored paths with one resolution of each directory.

### `convert-tracks` and `resample-tracks` compute their entries at once

`Op` gains the class attribute `parallelizable`, false unless an op sets it, and
`convert-tracks` and `resample-tracks` set it. A pipeline step of either kind runs with
the `workers` and `parallel_mode` of its submission, as a parallelizable feature step does,
and `plan_recipe` and `describe_step_types` report `parallelizable` true for them.
`run_op` takes `parallel`, and an op reads what it was given from `ctx.parallel`, which
holds one worker for an op that is not parallelizable. A worker converts and writes one raw
file or one merged sequence of `convert-tracks`, or one table of `resample-tracks`, and the
calling process writes the tracks index rows, the failures, the progress and the cancel
check in the order of the raw index. The tables, the index rows and the run id are those of
one worker, which the worker count does not enter. A file that a worker fails to convert is
an `entry_error` as before, and a cancel waits for the files in flight and indexes them.
A worker writes each table under a hidden `.stage-*.staged` name in the variant directory,
and the calling process moves it into place and writes its row together. Of two raw files
that name one entry the first in the raw index keeps it, or the last when overwriting,
whatever the worker count. Staged files that a killed run left are removed when the op next
runs. A table that exists with no row for its variant, group and sequence is made again and
indexed, by `convert-tracks` and `resample-tracks` and by `Dataset.convert_all_tracks`,
where it was skipped as current. `read_tracks_index` reads a zero-byte index as an empty one.
`mosaic run --kind` still takes no `--workers`. `convert-labels` converts in turn.
`run_feature` computes its entries through the same pool, in `core/pipeline/entry_pool.py`,
and behaves as before.

### A submission defaults to one worker per physical core, and process mode is allowed

`ParallelLimits` and the MCP server's `ServerConfig` default `max_workers` to the host's
physical cores, at most 32, where they defaulted to 1, and `allow_process_mode` to true,
where it was false. A `submit_pipeline` that names no `workers` therefore runs each
parallelizable feature step with one worker per physical core, and one that names
`parallel_mode: process` is accepted unless the operator sets `allow_process_mode:
false`. A submission that names no mode still gets `thread`, so process mode is chosen
on purpose: choose it for a feature whose per-entry work is a Python loop, which holds
the interpreter lock in threads, at the cost of about one entry's tables per worker,
under the memory floor. A step that defines `set_scope` stays in threads and a step that
is not parallelizable stays at one worker. The physical core count is the processors the
process may use (the affinity mask where the platform has one) divided by the host's
threads per core. The memory floor `min_free_memory_fraction` defaults to 0.10 in
`ParallelLimits` too, where it was 0, so a backend built with no limits has the same
defaults as the server configuration. `plan_recipe`'s `parallel.default_workers` is
clamped to `parallel.cpus` like each step's `workers`, and `parallel.allow_process_mode`
now defaults to true. The `workers` and `parallel_mode` descriptions of
`submit_pipeline` and the users' agent guide say so. A configuration file that sets
`max_workers` and `allow_process_mode` keeps its meaning. `mosaic run` and `mosaic
pipeline run` are unchanged: they compute entries in turn unless `--workers` is given,
and then in threads unless `--parallel-mode process` is given. Run ids and outputs do
not change.

### Two Tracktor track converters read the DGRP looming release

Two new track converters, `tracktor_corrected_tsv` and `tracktor_raw_csv` (both version
0.1), read one arena recording per file into `mosaic_v1`, in pixels. The corrected
`*_tracked_fixed_final.tsv` has ids `Fly1` to `FlyN` that follow the animals, and the
tracks index records `carries_tracklets` true. The raw `*_tracked.csv` has ids that
swap between animals and is recorded false. `id` is the number in `Fly<n>`.

`time` is the corrected table's `seconds_total`. The recording drops frames, so no
frame rate gives a frame's time. The converters take no `fps` and no `fallback_fps`,
so the entry's measured media rate and `fps_default` never reach them, and the table
has no `fps` or `frame_rate` column, which `pair-position`, `pair-egocentric`,
`approach-avoidance`, the wavelets and `resample-tracks` would read as a stated rate.
The raw table has no time column and takes its time, `stimuli` and labels from the
corrected table beside it (the same stem ending `_tracked_fixed_final.tsv`). An entry
without that sibling fails with an error naming it. The sibling is not in the raw
variant's provenance: the `tracks_raw` composition and `source_md5` cover the `.csv`
alone, so after a corrected table changes, `convert-tracks --overwrite` rebuilds the
raw variant. Both formats name a sequence by the stem without `_tracked` or
`_tracked_fixed_final`, so a raw and a corrected table of one recording share a
sequence name and join across datasets.

The one param, `first_frame` (default 62), drops the frames before it. `stimuli` (`Y` or
`N`, as the file spells it) and the constant text columns `strain`, `sex`, `n_inds`,
`place` and `prefix` ride on every row. The smoothed columns and the raw table's arena
centre are not carried. A row whose position is `NA` has no row.

### The `feral` extra needs FERAL 1.0.4

FERAL 1.0.4 moved frame normalization out of `ClsDataset`, which now yields uint8
frames, into `feral.dataset.normalize_frames`, which its own loops call on each batch.
The held-out evaluation of a `feral` fit runs the model in mosaic's own loop, which now
calls `normalize_frames` too, and apply normalizes its frames with it in place of its own
copy of the same transform, so every path follows FERAL's. The `feral` extra requires
`feral>=1.0.4,<1.1`, since 1.0.3 and earlier have no `normalize_frames`. No run id moves.

## 0.21.0: `trajectory-smooth` flags gaps it cannot bridge, plus world-frame 3D tracks and FERAL training

### `trajectory-smooth` marks the positions it fills and the runs it cannot bridge, and two summaries exclude flagged rows

`trajectory-smooth` is at version 0.2, so every 0.1 run id is retired. Its positions
and `bad_frame` are unchanged. It adds four columns:

- `interpolated`: the centroid position was written by interpolation or an edge
  fill. Until now only `bad_frame` was marked, and the 2.9 % of guppy fish-frames
  filled from detection gaps could be found only by joining to the tracks table.
- `interp_run_frames`: the length of the filled run the row lies in, 0 for an
  observed row. It joins `BOOKKEEPING_COLS`, so no fit reads it as payload.
- `unbridgeable`: the row lies in a run whose straight line between the observed
  rows on either side moves faster than `speed_threshold`. The speed gate never
  compared the rows on either side of a missing run, so a jump across a detection
  gap was filled with a line at up to 1,760 cm/s in the guppy data. Positions are
  still filled; a summary excludes the rows.
- `long_interp`: `interpolated` in a run longer than the new param
  `long_run_frames` (default 30).

`social-motion-summary` moves to 0.3 and gains `exclude_cols`, which removes
flagged rows from each fish's samples and the accelerations and jerks that touch
them. `social-motion-summary` and `ffgroups-metrics` gain `exclude_scope`: `"row"`
(the default) excludes the flagged row, `"frame"` every row of its frame and arena.
The run id of a default `ffgroups-metrics` step moves (`0.1-690f995583` to
`0.1-e3d930e262`) because the new field is hashed; its output for a run that sets
neither field is unchanged. A recipe that excludes the marks in a summary adds the
`trajectory-smooth` step to its inputs, and `social-motion-summary` refuses a named
column its input lacks. A fish whose rows are all excluded emits no row.

### World-frame 3D tracks have a schema and two features, a converter reads the zebrafish workflow's CSV, and a feature declares the spaces it computes in

The `mosaic_world_v1` track schema is registered: per-frame, per-id tracks in
meters in a right-handed world frame with +Z up, in the new `world_m` space. It
requires `Z` beside the standard columns, forbids `camera` and the derived
columns, and may carry `poseX/Y/Z{k}` keypoints, a `gaze*` ray and a `head*`
pose, so a keypoint with `poseX` and `poseY` and no `poseZ`, and a partly
present `gaze*` or `head*` group, raise `IncompleteTrackColumnsError` whatever
`strict` says. `VZ` and `AZ` join the derived columns: `mosaic_v1` and its
extensions forbid them, and `trex_v2` and `mosaic_cm_v1` allow them. The
`tracks` catalog entry may provide `poseZ` and `Z`. The overlay and the crops
refuse a `world_m` table, as they refuse a centimeter one.

A feature declares the spaces it computes in with a `track_spaces` class
attribute, and a feature that declares none computes in the two 2D spaces. A run
whose scope resolves a `world_m` table, from a tracks input recorded as
`mosaic_world_v1` or from a track-shaped `Result` carrying `Z`, is refused for
such a feature with `schema_family_mismatch` (exit 65), before anything is
hashed or written. `keypoint-kinematics` and `label-statistics` compute the same
way in every space, so they accept all of them: the first measures in the table's
own units, meters on a world table. `frame-aggregate`, `sequence-aggregate`,
`individual-aggregate`, `id-tag-columns` and `label-predictions` read no spatial
column and accept every space too. No run id moves.

A recipe is checked for the same refusal when it is planned. `submit_request`,
`mosaic pipeline submit` and `mosaic pipeline run` refuse a feature step whose
tracks tables are in a space it does not compute in, or that reads through
`inputs` a stored run carrying `Z`, with `StepRefused` reason
`schema_family_mismatch` and the detail `feature`, `accepts` and `found`, and
write no request. A plan made without refusing, as the MCP `plan_recipe` preview
makes it, lists the refusal as a problem at the step's `inputs`. Tracks that a
step of the same recipe writes, and a run not yet on disk, are checked when the
reading step starts, which refuses with the same reason and never with
`recipe_refused`. A schema not registered in the process is skipped. The editor
catalog's `Declaration` gains `track_spaces`, the sorted spaces a feature
computes in, empty for an op and for `tracks`. It defaults to empty, so a reader
of the older wire is unaffected. mosaic-app's catalog fixture
(`src/test/fixtures/pipelineCatalog.ts`) needs a refresh to hold it.

A new feature, `pose-egocentric` (version 0.1), expresses each individual's 3D
keypoints in its own body frame and runs on `mosaic_world_v1` tables only: it
declares `track_spaces = {"world_m"}` and is refused a planar table with
`schema_family_mismatch`. The frame's origin is the mean of the `origin`
keypoints, +Z is world up, and forward and left come from exactly one of a
`lateral` (left, right) pair or a `heading` (front, rear) pair. It writes
`ego_x{k}`, `ego_y{k}` and `ego_z{k}` as float32, `k` the keypoint's position in
the table's keypoint order, and with `context` set, which is off by default,
also `body_yaw` and `origin_x`/`origin_y`/`origin_z`. The catalog lists it, and
the step-type detail declares its keypoint fields. `check_keypoints_distinct`
takes the parameter it names in its message as a keyword, defaulting to
`keypoints`.

A new track converter, `zebrafish_3d_workflow_csv` (version 0.1), reads the
per-experiment CSV of a zebrafish 3D tracking workflow (`frame_index` and
`fish{n}_{part}_{axis}` columns, empty fields as gaps) into `mosaic_world_v1`.
`id` is the fish number, keypoint `k` is the `k`-th part in header order, and
`X`/`Y`/`Z` is the mean of the keypoints with all three axes on that row. A
fish-frame whose keypoints are all empty has no row. Values are scaled by
`meters_per_unit` (default 0.01, from centimeters) and then mapped to the world
axes by `axes` (default `["x", "y", "z"]`), which must be a proper rotation, so a
reflection is refused at construction. The file records no frame rate, so the
converter times a table as SLEAP does: the `fps` param, else the entry's measured
media rate, else the dataset's `fps_default`, else `FrameRateUnknownError`. It
declares `carries_tracklets` as unknown.

A new feature, `pair-world` (version 0.1), measures every pair of individuals in
the world frame and runs on `mosaic_world_v1` tables only (`track_spaces =
{"world_m"}`). Its required `front` and `rear` keypoints give each focal's
heading, and `position` reads each individual's position from a keypoint
instead of the body center `X`/`Y`/`Z`. It pairs within one arena and writes one
row per frame, pair and perspective with `frame`, `perspective`, `id1`, `id2`,
`sequence`, `group` when present, and, as float32, `dist`, `dist_xy`, `dz`,
`bearing`, `elevation`, `rel_yaw_cos`, `rel_yaw_sin`, `rel_pitch`,
`heading_angle`, `pitch`, `speed`, `approach_speed` and `closing_speed`, in
meters, radians and m/s. It declares `dist`, `dist_xy`, `heading_angle`,
`rel_yaw_cos` and `closing_speed` symmetric, and its rows mirrored. An undefined
angle is NaN, and the speeds are central differences against `time`, NaN at a
track's ends and beside a missing frame. The catalog lists it, and the
step-type detail declares its keypoint fields. The providers that
`input_candidates` (the editor wire and the MCP `suggest_steps` input mode) and a
missing-column problem name for a step that reads tracks leave out a feature that
reads tracks in other spaces, so a planar step is not offered `pair-world` for
`speed` and a world-frame step is not offered `speed-angvel`.

### `feral` trains from a templates run and a labels kind

`feral` is at version 0.3, so every 0.2 run id is retired. The parameter set of
the konstanz_trophallaxis inference run is unchanged, but its run id moves from
`0.2-a3cefdc108` to `0.3-a34166be8c`. The artifacts of the old run stay on disk
under the old id, and a run under the new id computes again.

**Params.** `feral_code_dir`, `video_dir` and `label_json` are removed, and
`feral` always imports the installed package. Four params are added:

- `templates`, an `extract-labeled-templates` run. Its `train` entries are the
  entries the model fits on, and its `test` entries are the entries it is
  evaluated on.
- `labels`, a `GroundTruthLabelsSource`, which gives every frame its label.
- `unlabeled_as`, the label value that a frame without a label trains as. Unset,
  a video that holds such a frame is left out of its split.
- `model`, a trained `feral` run to apply.

`training` gains `val_fraction` (default 0.2), the fraction of the train entries,
drawn whole with `training.seed`, that validates each epoch and chooses the best
checkpoint. `class_names` and `default_class` are in the original label values.

**One mode per step.** Exactly one of `templates`, `model` and `model_dir` is
set. `labels` and `training` are required with `templates` and refused without
it, and `unlabeled_as` is refused without it. `model_dir` stays for a checkpoint
trained outside mosaic (`model_best.pt` and, optionally, `config.json`), and it
resolves through the dataset. A step given `templates` fits, and any other step
fits nothing.

**Files of a trained run.** `feral_model.joblib` replaces `feral_model.pt`, and
a run applied by `model` reads it. A trained run also writes `feral_labels.json`
and `config.json`. Its `model_best.pt` records the label value of each class, so
importing the run through `model_dir` keeps the original values. A fit whose
train split yields fewer chunks than `training.train_bs` is refused. A
checkpoint imported without a `config.json` builds with `freeze_encoder_layers`
set to 0.

**Output.** The columns are `prob_<value>` and `predicted_label`, named and
valued in the original label values instead of the class indexes. A crop input
writes a row per video frame, as before. A sequence input, `tracks` for one,
reads the entry's own media and writes a row per input row of a predicted frame.
`apply` decodes each frame at `resize_to`, as FERAL's training and evaluation
do, instead of resizing the full-resolution frame, so a model's probabilities
differ slightly from those of a 0.2 run.

**Provenance.** `consumed_roots` is `media_raw`, because a sequence input
decodes the entry's media. It is recorded in `params.json` under
`_scope.consumed_roots` and does not enter the run id.

**Python API.** `FeralFeature.evaluate` takes `dataset_root` in place of
`video_dir` and `label_json`, and reads `feral_labels.json` of the run.
`feral_setup_check` and `load_trained_model` no longer take `feral_code_dir`.
`CatalogEntry.ground_truth_fields` lists the `labels` field of `feral`.

**Dependency.** The `feral` extra is `feral>=1.0.2,<1.1`. mosaic imports FERAL
internals outside its `__all__`, and 1.0.2 is the release tested.

### The editor catalog no longer reads the class attribute `needs_ground_truth`

0.20.0 let a feature set the class attribute `needs_ground_truth = True` to
flag its `CatalogEntry`. The catalog no longer reads it. An entry's
`needs_ground_truth` is true only when a params field takes the
`GroundTruthLabelsSource` form and no other, or a params field takes
`LabeledTemplatesRef`. A feature outside mosaic that set the attribute must
declare such a field, or its entry reports `needs_ground_truth` false. `feral`
is flagged through its `templates` field, and its `labels` field is listed in
`ground_truth_fields`. No identifier or name on disk moves.

## 0.20.0: imported SLEAP, DeepLabCut and Ultralytics tracks are timed at the media's rate, the editor catalog flags the ground-truth labels fields, the aggregates reduce several columns by arena and subgroup, and a caller that holds an inventory decides when it is revalidated

### Imported SLEAP, DeepLabCut and Ultralytics tracks are timed at the media's rate

The `sleap_analysis_h5`, `deeplabcut` and `ultralytics_tracks` converters are at
version 0.3. Their `fps` param no longer defaults to 30 and takes only an explicit
rate, and a new `fallback_fps` takes the dataset's `meta.fps_default`. A table is
timed at `fps`, else the measured frame rate of the entry's indexed media, else
`fallback_fps`, and an entry with none of the three fails with
`FrameRateUnknownError`: `convert-tracks` reports `partial` and the
`convert-tracks` op fails. A param that is unset leaves the identity, and the
measured rate is not part of it. Every variant of these three formats is therefore a
new identifier, and a table converted earlier keeps its old variant. An earlier
version never read the media's rate. It timed a table at `fps`, else `fps_default`,
else 30 fps. Convert again any table converted without `fps` or `fps_default`. The
SLEAP, Lightning Pose and Ultralytics trackers pass the clip's measured rate and
`fps_default` the same way, so a clip with neither fails its entry.
`Dataset.measured_entry_fps` returns the rate an entry's media measured.

### The editor catalog flags the ground-truth labels fields

`CatalogEntry` gains two fields, which `mosaic pipeline catalog --json` prints.
`ground_truth_fields` lists the labels fields that accept the
`GroundTruthLabelsSource` form: the `labels` field of `evaluate-labels`,
`extract-labeled-templates`, `fit-label-map`, `label-statistics`,
`lightning-action`, `probability-ensemble`, `sequence-classifier` and
`tune-threshold`. `needs_ground_truth` is true for an entry that depends on
ground-truth labels: those features less `label-statistics`, which also takes a
`ResultColumn`, plus `xgboost`, which takes labeled templates, and `feral`,
which declares the class attribute `needs_ground_truth = True` for its
`label_json`. A feature outside mosaic declares the attribute the same way.
Both fields default to empty and false. A reader of the older wire is
unaffected. No identifier or name on disk moves.

### The aggregates reduce several columns, split by arena and by a subgroup column

`frame-aggregate` 0.3, `sequence-aggregate` 0.2 and `individual-aggregate` 0.2
replace `column` and `agg` with the lists `columns` and `aggs`, and drop
`output_column`. Each column is reduced by each aggregation into
`<column>_<agg>`, columns outer, so `{"column": "speed", "agg": "mean"}` becomes
`{"columns": ["speed"], "aggs": ["mean"]}` and still writes `speed_mean`. A
column or aggregation listed twice is refused. A recipe or a stored params
document that names `column`, `agg` or `output_column` no longer validates. The
three features group by the input's `arena` column when it has one and write it
to the output, so a table of several arenas gives a row per arena where it gave
one pooled row, and by the new `subgroup_col` when it is set, dropping rows
whose value is null. A plan resolves `pairs="auto"` to `once` only when every
listed column is declared symmetric, and `once` halves only the `sum` and
`count` of a step whose other aggregations read every row. `ParamColumn` takes
`suffixes`, a params field whose items each name is repeated with, which the
catalog's declarations carry. Every run id of the three features moves with the
version.

### A caller that holds an inventory decides when it is revalidated

`plan_pipeline` and `submit_request` take `revalidate`, true by default. Unset,
the plan reads a held `InventoryCache` as held, without the stats that refresh
it, for a caller that revalidates its view on a schedule of its own. A caller
that passes no inventory is unaffected. No identifier or name on disk moves.

## 0.19.0: Python 3.13 is the minimum, a feature step refuses an unrun input and recomputes when it drifts, a params model narrowed by a consumer gives mosaic's answer, feature fits claim their run root, a YOLO training identity follows its labels, raw tracks load without unpickling, and OpenCV is headless

### Headless OpenCV, and the tool environments on torch 2.14.1

mosaic requires `opencv-python-headless>=4.7,<6` instead of `opencv-python`.
The `lightning-action` and `movement` extras already required the headless
wheel, so an environment that installed one of them held two builds of `cv2`,
and `tests/conftest.py` refused to start in it. The headless wheel also links
no libGL, so a container without a graphics stack imports `cv2`. The wheel has
no window functions: `cv2.imshow` raises `cv2.error`. So `show_window` of
`play_video`, `play_video_with_spec` and `visualize_inference` (pose inference)
now defaults to `False`, where it defaulted to `True`. A call that passes
`show_window=True` on an OpenCV build with no GUI backend raises
`WindowSupportError` before it reads anything, and the message says to install
a GUI-capable OpenCV (conda-forge's `py-opencv`, the documented install) or to
pass `show_window=False`. A caller that relied on the old default passes
`show_window=True`. A call with `show_window=False` and no `output_path` has
nothing to do, and raises `ValueError` before it reads anything instead of
decoding the whole video. `show_window` is not a parameter of any feature, so
no `run_id` moves. A pip environment upgraded from an earlier release holds the
`opencv-python` wheel, and the upgrade installs the headless wheel beside it.
The two share the files of `cv2/`. Repair the environment, whether or not you
upgraded yet, with
`pip uninstall -y opencv-python opencv-python-headless && pip install "opencv-python-headless>=4.7,<6"`.

The Ultralytics and POLO environments lock torch 2.14.1, torchvision 0.29.1 and triton
3.8.0, and resolve on Python 3.13 as well as 3.12. Every other pin stays except the
CUDA 13 libraries that torch 2.14.1 requires. A host with an older GPU reinstalls the
same version from PyTorch's cu126 index, as `src/mosaic/tracking/external/README.md`
describes. No identifier or name on disk moves.

### Feature inputs, drift and unwired params

**A dict override for a field admitting several model types is validated as
given.** `Params.from_overrides` merged a dict into the field's factory default
whatever the field's type, so a partial or complete override of a field such as
`labels` (a `ResultColumn` or a `GroundTruthLabelsSource`), a `LoadSpec`, or a
`ThresholdsArtifact` beside a mapping was combined with the default's keys and
refused. Only a field typed as one model, with or without `None`, still merges a
partial dict into its default. A partial override of a discriminated-union field
names its tag. No run identifier, op `version` or golden changes.

**The params schema marks a keypoint field with `x-mosaic-keypoint`.** A field
whose value names keypoints publishes `name`, one whose value indexes them
publishes `index`, and one that accepts either publishes `either`, so a client
can offer the dataset's keypoints for it. The key is declared through
`Declared(..., keypoint=...)` and sits at the field level beside
`x-mosaic-unit` and `x-mosaic-unwired`. It reaches the step-type catalog's
`params_schema` unchanged. The kind is published only: no run identifier moves.

**A time filter on a dataset with no frame rate has one message.**
`resolve_frame_range` raised `ValueError("Time-based filters require fps")`, and
the plan's problem for the same case named the filters as `run.filter_start_frame`
and `run.filter_end_frame`. Both now use `TIME_FILTER_NEEDS_FPS`
(`mosaic.core.helpers`): "a time filter needs the dataset's frame rate, and this
dataset does not record one. Set meta.fps_default in its dataset.yaml, or filter
by frame with filter_start_frame and filter_end_frame". The `ValueError` from
`resolve_frame_range` therefore names `meta.fps_default` and the frame filters,
and the plan's message names the filters without the `run.` prefix. The opening
words are unchanged. No run identifier, signature or golden changes.

**An input naming no stored run is refused.** `build_manifest` and `run_feature`
raise `UnrunFeatureInput` (`mosaic.core.pipeline.manifest`, a `FileNotFoundError`)
for a feature input whose name has no index under `features/`, pinned or not, and
for an empty name, where they returned an empty manifest or finished over zero
entries. An input names a storage directory, `<slug>__from__<inputs>` for a feature
that reads inputs, so the bare slug of such a feature is refused, and the message
lists the stored directories with that slug. A refused run writes no run root,
`params.json` or index. `load_values` refuses a `ResultColumn` naming no stored run
the same way, and a params-field reference with no index raises the same error.
`on_missing_run="empty"` is unchanged. `AttentionTarget` now defaults to
`pair-facing__from__tracks` and `InteractionCropPipeline` to
`pair-interaction-filter__from__tracks`, where their bare-slug defaults never
resolved. No run identifier, `version` or golden changes.

**No parameter field is declared unwired.** Each of the eight is wired or
withdrawn, and the schema publishes no `x-mosaic-unwired`.

- Wired: `ParquetLoadSpec.frame_column` makes the column the loaded table's
  index, read even when `columns` omits it, and refuses a file without it.
  `pair-egocentric`'s `center_mode` takes `"mean"` or a keypoint index, read as
  `neck_idx` is, and refuses any other string. `track-subsample`'s `drop_nan`
  keeps rows with a non-finite `X`, `Y`, `ANGLE` or pose keypoint out of the
  output, and under `clips` starts a clip only where all its rows are finite.
- Versions: `global-kmeans` 0.4 to 0.5, `global-scaler` 0.2 to 0.3,
  `global-tsne` 0.4 to 0.5, `global-ward` 0.3 to 0.4, `xgboost` 0.4 to 0.5,
  `pair-egocentric` 0.1 to 0.2 and `track-subsample` 0.2 to 0.3. Every run
  identifier of those seven features moves in its version prefix, and its digest
  stays. In the goldens the `global-kmeans`, `global-scaler`, `pair-egocentric`,
  `track-subsample` and `xgboost` cases of `feature_run_id_golden.json` and
  `tsne/run_id` of `pipeline_plan_golden.json` move. A run reading one of those
  features' output also gets a new identifier, because its `_inputs` pin the
  upstream run id, and recomputes.
- Withdrawn, labels: `GroundTruthLabelsSource` (and `PredictionsLabelsSource`)
  no longer takes `source`, `load` or `pattern`. Each is accepted at its old
  value (`"labels"`, `{"kind": "npz", "key": "labels", "transpose": false}` in
  any spelling `NpzLoadSpec` reads as that, and `null`), which every recorded
  `params.json` carries, and refused at any other. `identity_dump` still writes
  the three at those values, so no labels-consuming run identifier moves and
  `mosaic reconcile` reports such a run `ok`.
- Withdrawn and refused: `strict_schema` in a label converter's params (it was
  `HASH_EXCLUDE`, so no convert-labels variant moves; the track converters'
  field stays), FERAL's `training.wandb_project`, and `backend="jax"` on `arhmm`
  (`HASH_EXCLUDE`, so no run identifier moves). A saved recipe or `--params`
  naming one is refused. FERAL training identities move, and `mosaic reconcile`
  reports a FERAL run whose recorded params carry `wandb_project` as
  unresolvable: that run is recomputed rather than re-addressed.

**A feature reading another feature's output recomputes after its upstream's
declared root moves.** The feature index gains `consumed_input_composition`:
per entry, each feature input's `consumed_composition` and its own
`consumed_input_composition` as `own/inherited`, joined with `+` in input order
(a `tracks` input's part is blank). `run_feature` compares it before serving a
cached entry, so an entry recomputes after its upstream entry recomputed for a
moved declared root, such as `scale-to-cm`'s `media_raw`, and a chain of three
features compares its first feature's roots. A row written before the column
recomputes once where its upstream records a root, and is then served. The
blind tracks warning also covers a run whose feature input read a named tracks
variant recording no composition, at any depth of its chain, and names that
input's storage and run id. `ResolvedScope` gains `input_root_compositions` and
`feature_inputs`. No run identifier, `version` or golden changes.

**A recipe rerun recomputes a drifted feature step.** `drifted_entries` takes the run's
`RunParams` and compares the declared roots, the tracks cell and the upstreams' roots
cell under `cached_entry_disposition` (now in `mosaic.core.pipeline.composition`), the
rule `run_feature` serves by. A moved tracks composition, a moved upstream root and a
one-sided blank are drift, and an entry the run's inputs no longer resolve, such as one
dropped from the tracks index, is not. A run resolves an entry every input holds, or any
input for a feature that declares `stacks_inputs`, and `params.json` records which as
`_scope.stacks_inputs`, outside the run identifier. A file written before the key counts
any input, so an entry dropped from one input of such a run reads drifted until the
run's next invocation records the key. The inventory therefore reads
`complete-but-drifted` on more feature runs, including runs whose rows predate a
recorded composition, until their next run. A feature step reading
`complete-but-drifted` with drifted entries in its target is planned as work
(`PlannedStep.drift_work`): in the plan wire its `status` stays `complete-but-drifted`,
`asked` lists those entries, `complete` is false, and the fingerprint differs from a
drift-free plan. It is among the runs a request computes, and its step run-log records a
`run_feature` attempt ending `finished` with `cache_hit` false and the entries it wrote.
`Pipeline.run` serves a step only when it is complete, drift-free and every step it
reads was served in the same call. `verify_plan` and `pipeline score` read
`PlannedStep.has_complete_run`, whether a complete run exists, and still compare and
score a drifted run. The MCP submit output gains `to_compute`. No status, `Reason`
variant, run identifier, `version` or golden changes.

### A params model narrowed by a consumer gives mosaic's answer

**Nothing moves.** No run identifier, op `version` or golden changes, and the full
model's verdict on every payload is the same.

**A subclass of an op's params without any one field builds and validates.** A
validator on a registered op's `Params` model returns, or raises `ValidationError`, on
a subclass that lacks a field it reads, where a consumer that removes the field from
its exposed model got an `AttributeError`, a `KeyError` or a `PydanticUserError`.
A value rule that needs a missing field gives no verdict and leaves it to the full
model's validation of the completed payload. What changes for a consumer:

- `prepare-training-data` with `sequence_groups` removed validates its default
  `split_by`.
- `train-pose` and `train-points` with fields removed refuse a `train_overrides` key
  that names one of them.
- The field validators of `convert-labels`, `select-frames`, `assign-identities`,
  `prepare-embedding-data`, `score-predictions`, `train-litpose`, `train-sleap` and
  `ultralytics` allow the removal of the fields they check.

### Feature fits claim their run root, and a held run root is a refusal

**A held run root is a refusal.** A one-shot op (training, preparing, converting,
scoring) whose run root another live execution holds raised a `RuntimeError`, so the
attempt ended with a traceback and exit 1. It now raises `RunRootHeld`, a `Refusal`
with the new reason `run_root_held`: every verb exits 65,
`--json` prints the reason and the holder (`holder_execution_id`, `holder_host`,
`holder_pid`, `holder_expires_at`) under `detail`, and the attempt's run-log records
status `failed` with the refusal in `error_json`. `run_root_held` is a wire addition to
`RefusalReason`, and no terminal status is added.

**The claim names moved.** `claim_run_root`, `renew_run_root_claim`,
`empty_claimed_run_root` and `RunRootHeld` are in `mosaic.core.pipeline.entry_claim`.
`mosaic.tracking.ops._common` no longer defines or re-exports them, so an import from
there fails.

**A feature fit claims its run root.** Two executions of one fitting identity share one
run root, and both used to fit and write into it. `run_feature` now takes the root once
`load_state` misses, loads the state again under the claim, fits, saves and releases the
claim before apply. A timer refreshes the claim while the fit runs. A second execution
arriving mid-fit is refused with `run_root_held`, and one arriving after loads the saved
state without fitting. A pipeline step refused this way is not counted as a step failure,
so backoff and quarantine ignore it. Apply is not claimed, so scope-free runs over
different entries still apply at once. A killed fit frees its root when its run-log
records the end, or by the claim's expiry.

**Every fitter saves its state atomically.** Each `save_state` writes every file through
an atomic helper and writes the file its `load_state` tests for last, so a reader never
takes a partial state for a whole one. No run id, version or output moves.

### Python 3.13 is the minimum

mosaic requires Python 3.13 or newer, the version mosaic-api runs on, and every CI job
runs 3.13. An environment on 3.12 must be recreated, conda packages first, as
`docs/installation.md` describes. The tool environments keep their own interpreters.
No identifier or name on disk moves.

### `prune-media` keeps current store exports

`mosaic prune-media` judges a file in `media/transcode/` against the recipe of a store
export as well as the transcode recipes. A linked current export is no longer listed as
a live derivative under a superseded recipe. `--apply` no longer deletes an unlinked
current export, which is `relinkable`, so an export interrupted before its forward link
no longer re-encodes the store on the next `export-store`. An unlinked export under an
older export recipe, or one made with a non-default `av1_crf`, stays `superseded`, and a
linked one is listed under a superseded recipe.
`--relink` skips a `relinkable` file that has no index row, for a transcode as well as
an export, because linking it made the file `unrowed` and the reuse gate then
reused a file with no row. The `--json` document gains `export_recipes`, and the report
prints `current export recipe, analysis: <hash>`. The hint to pass `--relink` appears
only when the flag would repair something, and the report now lists the dangling links
it would clear.

### A YOLO training identity follows its labels

A label file edited in place now moves the `train-pose` and `train-points` run id, even
when the edit keeps the file's byte length, such as a keypoint moved by one digit.
Before, a training on a YOLO or POLO tree whose labels were corrected in place reported
`already trained; reusing it` and returned the model trained on the old labels. POLO
trees now have their images listed in the id, as YOLO trees already did. Images count by
path and size. An image replaced at the same size does not move the id and needs
`overwrite` to train again. The label caches (`train/labels.cache`) are removed before
every training. `overwrite` reads fresh labels, a stale cache cannot hide an edit, and a
0-byte one left by a killed run cannot fail the next training on the dataset.

This moves every `train-pose` and `train-points` identifier (op version 0.3). A training
identical to a 0.2 run trains once more. Existing 0.2 models keep their index rows and
stay resolvable by their ids. No other op's identifier moves.

The YOLO pose reader and `prepare_yolo_dataset` try image suffixes in sorted order.
When one frame has several image files, both take the first, so `x.jpg` wins over
`x.png`; `prepare_yolo_dataset` used to try `.jpg` first. Both now recognize the full set
of image suffixes either trainer's Ultralytics accepts, which adds `.avif`, `.dng`,
`.heic`, `.heif`, `.jp2`, `.mpo` and `.pfm`.

### Raw tracks and label files load without unpickling

**A raw file no longer runs code when it loads, and a CalMS21 `.npy` and a BORIS `.pkl`
need a flag.** The TRex `.npz`, SLEAP analysis `.h5` and DeepLabCut `.h5` converters
read a file only after checking its headers, and refuse object arrays, malformed shapes,
and files whose declared arrays add up past `MOSAIC_RAW_ARRAY_LIMIT_BYTES`, 2 GiB by
default. A refused file fails its own entry, named with its reason: `mosaic
convert-tracks` converts the rest and reports `partial`, and a `convert-tracks` step
records an entry error, writes the rest and fails. No tracks variant, run id or output
moves for a file that loads.

**CalMS21 `.npy` and BORIS `.pkl` load only with `MOSAIC_TRUST_PICKLED_FILES=1`.** Both
are pickles, and the `calms21_npy` track and label converters and the
`boris_pandas_pickle` label converter read them by unpickling. Without the flag they
refuse the file and name it. A refused CalMS21 or BORIS label conversion fails whole,
and a refused track file fails its entry. A CalMS21 `.npy` user either sets the flag or
converts from the original CalMS21 `.json`, which `calms21_json` and the label converter
read without it. A BORIS `.pkl` user sets the flag or converts from the BORIS aggregated
CSV/TSV export with `boris_aggregated_csv`. Only `1` enables the flag. A deployment that
accepts uploads must never set it.

**A DeepLabCut `.h5` of an unusual layout may now be refused.** The converter reads the
files DeepLabCut and Lightning Pose write through h5py, and decodes the pickled
attributes pandas stores without calling anything. A file in another layout, or one with
links, external storage, virtual datasets or oversized attributes, is refused. Export it
as DeepLabCut CSV, or set `MOSAIC_TRUST_PICKLED_FILES=1` to let pandas read a file of an
unrecognized layout. A file refused as unsafe is never read by pandas.

**New API.** `mosaic.core.track_library.safe_load` holds the checks and the loaders. A
refusal raises `UnsafeRawFileError`, a `ValueError`, or its subclass
`PickledFormatNotTrustedError` for a pickle without the flag. `mosaic.env_settings` reads
an integer or a flag from the environment, and a `MOSAIC_RAW_ARRAY_LIMIT_BYTES` that is
not an integer raises an error naming the variable.
`tests/meta/test_converters_do_not_unpickle.py` fails a converter that unpickles outside
`safe_load`.

## 0.18.0: a request names its tracks variant and pins its fits, a GPU step leases a card, an imgstore divides into recordings, arenas pair the animals within them, SLEAP embeddings re-identify animals, classifiers smooth their probabilities, and predictions made outside mosaic are scored

### External predictions and agreement

**A request id is a ULID.** An id of any other form, such as `../x` given to
`--applies-request` or to `pipeline status`, `pipeline run`, `wait` or `cancel_request`,
is read as no such request instead of naming a file outside `requests/`.
`submit_request` refuses an externally minted `request_id` that is not a ULID with
`RequestIdMalformed` before it writes anything. A file under `.mosaic/pipelines/requests/`
whose name is not a ULID is no longer listed as a request, and a request file whose
`request_id` differs from its file name reads as unreadable. `REQUEST_ID_PATTERN`
(`mosaic.core.pipeline.graph.store`) is the pattern, for a caller that checks an id
before calling mosaic.

**`pair-wavelet` 0.2 names each row by its own entry under overlap.** 0.1 copied
`sequence` and `group` onto every output row from the first row of its input, which under
`overlap_frames > 0` belongs to the previous sequence, so an overlapped run wrote the
neighbor's `sequence` on every row. Its `group` was right, because the neighbors of an
entry share its continuous group. Each row now keeps the `sequence` and `group` of its own
input row. A run without overlap writes the same rows as 0.1. Every `pair-wavelet` run id
moves from `0.1-` to `0.2-` with the same digest, so an overlapped 0.1 run is not served
in place of a corrected one. The run id of every step that reads a `pair-wavelet` run
moves with it, so a dataset recomputes `pair-wavelet` and the steps below it once. The old
runs stay on disk.

**The classifier guide is a short recipe page with four reference pages.** The reference
pages cover cross-validation, thresholds and blends, sequence networks, and scoring and
evaluation.

**Predictions made outside mosaic are a label kind.** The `predictions_table` label
converter reads a `.parquet` or `.csv` file of per-frame predictions, with optional
probabilities, folds and blocks, and `convert-labels` with `kind: "predictions"` writes
them under `labels/predictions/<variant>/`. A later edit of the source file leaves every
run as it is. The new feature `label-predictions` reads a label kind of any format onto
the rows of a tracks table or a pair feature, as `predicted_label` and `prob_<class>`, and
writes `cv_folds.parquet` when the file marks out-of-fold rows, so `evaluate-labels`,
`tune-threshold` and `probability-ensemble` take it as they take a classifier.
`predictions_table` refuses two files that give one entry, before anything is written. A
`files` pattern that matches no raw file is a plan problem. Existing label converters
convert as before, and a label converter now reports params that do not build as a plan
problem. A recipe with two `convert-labels` steps is not scored by `pipeline score`, which
takes one.

**Agreement.** The `metrics.json` of `evaluate-labels` gains `kappa`, Cohen's kappa of the
scored rows, and `bootstrap`, the percentile intervals of the accuracy, kappa, the macro
F1 and each class's F1 over resamples of the sequences, `null` unless the run asked for
one. A run's `params.json` records the three new `evaluate-labels` fields, `bootstrap`,
`bootstrap_seed` and `bootstrap_confidence`, which leave the run id at their defaults.
`mosaic pipeline score` takes `--bootstrap`, `--bootstrap-seed` and
`--bootstrap-confidence` (the `ScoreProtocol` fields of the same names), and its tables
show `kappa` and the interval. `verify_plan` leaves a `kappa` or `bootstrap` key that a
report written before this change lacks out of its comparison and names it.

`EvaluationReport` refuses unknown keys, so an older toolkit refuses a `metrics.json`
written with `kappa` or `bootstrap`.

No other run id of an existing feature moves than those of `pair-wavelet` and the steps
that read it (above). `evaluate-labels` stays at version 0.2. The new plugins,
`label-predictions` and the `predictions_table` converter, start at version 0.1.

### Label controls and probability smoothing

**`remap` and `mask` on a labels source.** `labels` gains `remap`, a map from a class id
of the label file to the id every step reads, and `mask`, a list of class ids whose
frames become unlabeled. They apply to every entry a step reads, on
`extract-labeled-templates`, `xgboost` through its templates, `sequence-classifier`,
`lightning-action`, `tune-threshold`, `probability-ensemble` with `weights="fit"`,
`evaluate-labels`, `fit-label-map` and `label-statistics`. A labels step reference may
take them: `{"step": <id>, "remap": {...}, "mask": [...]}`, at a labels field only.
`params.json` of a run that reads labels now records `remap` and `mask`, `null` by
default.

**A truth class that the input cannot predict is refused where controls are set.** When
`remap` or `mask` is set on the step or upstream of its input, `tune-threshold`,
`probability-ensemble` with `weights="fit"` and `evaluate-labels` in `classifier` mode
refuse labeled frames of a class for which the input has no `prob_<class>` column. A
chain without controls scores such a class as missed, as before.

**A new feature, `smooth-probabilities`.** It smooths a classifier's `prob_<class>`
columns over consecutive frames (`gaussian`, `median` or `none`), merges bouts shorter
than `min_bout_frames`, and copies the input's `cv_folds.parquet`. It refuses a frame
step other than 1, and declares `follows_ids`, since it smooths each id's frames in
order. A `tune-threshold` decision threshold applies only with `method: "none"`, over
the step it was tuned on.

**`sequence-classifier` gains `init_from`.** The fit starts from another
`sequence-classifier` run's network and standardization. The head, its options other
than `dropout` and `columns` must match, the labels may contain a subset of the source's
classes, and a source that trained on an entry this run withholds is refused.
`check_folds` no longer warns of a class that no sequence contains.

**Other changes.** A step type's parameter table (`mosaic features describe`, the
`describe_step_types` tool) no longer lists fields that no step reads, and the reference
pages still do. `merged_classes` left
`mosaic.behavior.feature_library.probability_ensemble`, and `probability_classes` in
`classifier_common` parses the class columns. In `helpers`, `train_entries_of_templates`
became `entries_of_templates(templates_path, split)`, with `split` `"train"` or
`"test"`.

No run id moves and no feature's `version` changes. A run that omits `remap`, `mask` and
`init_from` has the identity it had.

### Request pins, tracklets and the aggregates

**A request names the tracks variant its steps read.** `Request.tracks_run_id` (default
`None`) is the variant that each feature step reading `tracks` without a `tracks`
reference reads. `plan_pipeline`, `submit_request`, `run_pipeline` and
`plan_with_cleanup` take it, and the plan's entries are those of that variant. A step of
such a request gets the run id that `run_feature(..., tracks_run_id=...)` gets over the
same params and scope, so each serves the other's cache. `save_request` leaves the key
out when it is `None`, so a request without it reads in mosaic 0.17, and the plan
fingerprint covers it only when it is set. No run id moves.

**`variant_ambiguous` is a new `RefusalReason`.** A feature step that reads `tracks` with
neither a `tracks` reference nor the request's variant is refused when any entry of the
dataset holds two variants, whatever the request's scope, because its identity reads
every entry. `plan_pipeline` with `refuse` set raises it as a `StepRefused` before any
step resolves, `submit_request` through that call, and `execute_step` for the starting
step alone, so a sibling that reads no unpinned tracks still runs. It was a `Problem` at
`tracks` (`RecipeRefused` at submit, `recipe_refused` at a step's start), and a plan with
`refuse=False` still lists that problem. Over such a step the schema-family check reads
the whole dataset too; with a variant or without such a step it reads the variant over
the scope. `refuse_mixed_schemas` takes `recipe=`, `tracks_run_id=`, `scope=` and
`only=`, and `submit_request` no longer calls it before planning, so a malformed recipe and
a retirement refusal now come before a schema refusal.

**The CLI and the MCP server take the variant.** `mosaic pipeline plan`, `submit` and
`run` take `--tracks-run-id`, and the MCP tools `plan_recipe` and `submit_pipeline` take
`tracks_run_id`. `mosaic run --graph-request` and `mosaic pipeline run --request` refuse
`--tracks-run-id`, since a request records its variant at submit. The first used to
ignore it. The MCP `list_sequences` envelope for an entry of two variants now reads
`variant_ambiguous` where it read `ambiguous_tracks_variant`, with the kind `invalid`.

**A request pins a fitted step to a run.** `Request.pins` (default empty) maps a step
that fits over its scope (`fits` and `scope_dependent`: a template step, or `arhmm`,
`kpms`, `vame` or `pair-posedistance-pca` without a `model`) to a finished run of its
storage. `plan_pipeline`, `submit_request`, `run_pipeline` and `plan_with_cleanup` take
`pins`. The pinned step is not executed: it reads complete over any scope, is served
from the cache under the pin, under `overwrite` too, and the steps below it derive their
identity from the run. A failure above it does not block or refuse the steps below it,
and it is exempt from the held-out guard and from the tracks variant check, as a bound
step is (`Request.stand_ins` names both kinds). A step reading it through `inputs` is a
problem at `inputs`. A cleanup keeps a run that another request pins, as it keeps a bound one. Four
new `RefusalReason` members refuse a pin before anything is written: `pin_unknown_step`,
`pin_not_fitted`, `pin_run_missing` and `pin_run_unfinished`. `Request` refuses an empty
pin and a step both bound and pinned. `save_request` leaves the key out when it is
empty, and the plan fingerprint covers the pins only when there are any. No run id
moves.

**A submission plans with its variant and pins.** `submit_request` plans with
`planning_request`, a request carrying the variant and the pins beside the binds, as each
of its steps plans, so its plan and fingerprint are the ones a step makes. A cleanup it
judges keeps the bound runs through that request (`own_request`) instead of by filtering
the approved runs. No run id moves.

**A request applies the fit of a finished request.** `Request.applies_request_id`
(default `None`) names a finished request of the dataset, and `plan_pipeline`,
`submit_request`, `run_pipeline` and `plan_with_cleanup` take it. Every feature step
that fits without a `model`, and every step one reads, is locked. It must match the
named request's recipe in every field but its `id` and `after`: what it runs, its
inputs, its `tracks` reference, its params as written and its run arguments. Each locked
step that fits over its scope is pinned to the run its attempt recorded, and the apply
reads the named request's tracks variant. The request records the field, the derived
pins and variant, and `Request.locked`, and a step of it plans from them without reading
the named request.
Four new `RefusalReason` members refuse an apply before anything is written:
`apply_request_missing`, `apply_request_unfinished`, `apply_step_changed` and
`apply_tracks_changed`. Passing `pins` beside `applies_request_id` raises `ValueError`.
`PlanWire.locked_steps` (default empty) lists the locked steps, outside the fingerprint.
`save_request` leaves `applies_request_id` and `locked` out when unset. No run id moves.

**The CLI and the MCP server take pins and an apply.** `mosaic pipeline plan`, `submit`
and `run` take `--pin STEP=RUN_ID` (repeatable) and `--applies-request REQUEST_ID`, and
the MCP tools `plan_recipe` and `submit_pipeline` take `pins` and `applies_request_id`.
Both plan and submit with the same choices, so a reviewed plan fingerprints as its
submission does. A malformed or repeated pin, or a pin beside an apply, exits 2 on the
CLI and is an invalid argument in the MCP tools, which also refuse a step both bound and
pinned. `mosaic pipeline run --request` refuses both options as it refuses
`--tracks-run-id`. `pipeline plan` lists the locked steps, and the MCP `plan_recipe`
result carries `locked_steps`. `MAX_SCHEMA_BYTES` rises from 8192 to 8448 so that the
`plan_recipe` output schema fits. `mosaic run --graph-request` now refuses
`--labels-run-id`, which it used to ignore: a step's labels are chosen in the recipe.

**`tool_unavailable` is a new `RefusalReason`.** A step whose worker lacks the tool it
runs ends as a refusal, `ToolUnavailable`, with the detail `{"tool": ..., "cause":
"license" | "environment"}`, and `mosaic run --graph-request` exits 65. `kpms` raises it
for an unaccepted license (cause `license`, tool `keypoint-moseq`) and, with `vame`, for an
interpreter that cannot be located or started (`RunnerProcess` takes the tool's name).
`lightning-action` and `feral` raise it from `fit` and `apply`, and no longer from
`__init__`, so that a worker builds the steps beside one it cannot run. A feature names
its tool in a `tool` class attribute, else its slug. A step checks its own declaration
before it plans, and plans past an unavailable sibling (`plan_pipeline` and
`reject_unless_valid` take `ignore_unavailable`); submit and plan still report the step as a
problem. `run_feature` re-raises a `ToolUnavailable` from an entry as the run's refusal
and cancels the entries it has not started, since a missing tool fails every entry. A
`Refusal` now survives the process pool with its reason, step and detail. The
`ToolNotFoundError` of a tracker still exits 1. `check_license_accepted` raises
`ToolUnavailable` where it raised `RuntimeError`, and a `RunnerProcess` start raises it
where it raised the tool's `ToolNotFoundError`, now its `__cause__`. `feral`'s
`_import_feral` raises it too. A direct `mosaic run` of `kpms`, `vame`,
`lightning-action` or `feral` without its tool or license now exits 65 with
`tool_unavailable`, where it exited 1. No run id moves.

**A tracks row records whether its ids follow an animal.** `TracksIndexRow` gains a last
column, `carries_tracklets`: `"true"`, `"false"`, or blank for unknown. A conversion
writes its converter's answer, which `TrackConverter.carries_tracklets` declares:
`True` for the TREx, CalMS21, DeepLabCut and Ultralytics formats, and `None` (blank) for
`sleap_analysis_h5`, whose file cannot say. `SleapConvertParams.tracks_named` (default
`None`) is the user's answer for a SLEAP export and sets the cell. An unset answer
leaves `identity_dump` unchanged, so no existing tracks variant id moves, and an answer
enters the variant id, so a re-import with one is a second variant beside the
unanswered one. `read_carries_tracklets` reads the cell and, for a blank, answers from
`producer` where the producer settles it (`infer-pose`, `infer-points` and
`infer-localizer` false; `trex`, `ultralytics` and `litpose` true), so a row written
before the cell takes its producer's answer, and the plan refuses an older inference
row too. `rows_without_tracklets` lists each entry whose resolved row records false,
with its variant. An index written before the column reads blank and is widened on its
next write. A mosaic 0.17 worker that rewrites the tracks index drops the column,
because its `adopt_legacy_columns` drops off-schema columns; the rows then read blank
and are answered from `producer`. No run id moves.

**Every tracker and op writes the answer.** `write_tracks_row` and `publish_tracks_table`
now take `carries_tracklets` without a default, so no row is blank by omission. The
inference ops (`infer-pose`, `infer-points`, `infer-localizer`) record `false`, because
a detection's `id` numbers it within its frame. TREx, the Ultralytics tracker and
Lightning Pose record `true`, a SLEAP run records its `tracking` parameter, and
`assign-identities` records `true`. `resample-tracks`, `assign-arenas` and
`upgrade_trex_tables` copy the answer of the source row. The cell enters no identity, so
no run id, op identity or tracks variant moves, and a row written earlier keeps its
cell.

**Every feature declares `follows_ids`.** The class attribute `follows_ids: bool` sits
beside `emits`, outside the `Feature` protocol as `fits` and `relates` are, and
`test_every_feature_declares_whether_it_follows_ids` fails on a feature that leaves it
off. A feature that reads each row alone declares `False`. One that differences,
smooths, windows or groups by `id` across frames, or labels a row by its ids, needs ids
that name one animal over time and declares `True`; the catalog shows each feature's
value. `Declaration.follows_ids` and `StepTypeDetail.follows_ids` (default `False`)
carry the class value, so a plan reads it without building the feature; the editor
catalog's `CatalogEntry.declaration` carries it as part of `Declaration`. A class that
declares nothing reads `True`; `tracks` and the ops read `False`. It enters no run id or
feature version, and no run id moves.

**A plan refuses a step that follows ids over tracks without tracklets.** A feature step
that reads `tracks` and declares `follows_ids` gets a `Problem` at `inputs` when the row
of any entry it is asked for, in the variant it reads, records `carries_tracklets` as
false (`rows_without_tracklets`). The message names the feature, each variant, up to
five of the entries and that the step needs ids that name one animal over time. A blank
cell is not refused, and neither is a step bound or pinned, a step that reads another
step's output, or one that does not follow ids, such as `heading`. It is a `Problem`, so
a submit raises `RecipeRefused` and a step's own plan refuses with `recipe_refused`; no
`RefusalReason` is added. Rows from `infer-pose`, `infer-points` and `infer-localizer`
now refuse a `speed-angvel`, as every row whose converter or tracker declared no
tracklets does. A test that registers a feature without `follows_ids` reads `True` and
needs the attribute set to `False` to plan over such rows. No run id moves.

**`collective-motion-metrics` 0.2 computes over tracks without tracklets.** A feature
may define the optional hook `set_tracklets(by_entry)` (`SetsTracklets`), which
`run_feature` calls once per run after `set_scope` with each entry's
`read_carries_tracklets` answer from the rows of the tracks variants the run reads
(`tracklets_by_entry`), and an empty map when the run reads no `tracks` input.
`process_apply_worker` takes the map as its `tracklets` argument and calls the hook
before `load_state`. On the frames of an entry whose row records false,
`collective-motion-metrics` takes `centroid_speed` and `centroid_heading` from the
all-id centroids of successive frames and writes NaN for `group_angvel` and
`n_centroid_common`; under velocity headings `mean_heading`, `polarization`,
`rotation`, `rotation_signed` and `n_ids_heading` are NaN too and `state` is
`Undefined`, and under orientation headings they are unchanged.
`n_ids_heading` and `n_centroid_common` are float64 on every entry whatever the tracks
carry, where 0.1 wrote integers; their values are those of 0.1.
The version moves to 0.2, so both of its golden run ids move from `0.1-` to `0.2-` with
the same digest. `entries_without_tracklets` is removed; `rows_without_tracklets` gives
the same entries with their variants.

**`frame-aggregate` 0.2 takes a `pairs` rule for `sum` and `count`.** A pair table holds
each pair once per perspective, so 0.1 counted every pair twice unless the recipe set
`filter_expr="perspective == 0"`. 0.2's `pairs` field reads `auto`, `once` or
`each_perspective`, and only `sum` and `count` over an input with a `perspective` column
read it. `once` keeps the `perspective == 0` rows after `filter_expr`, so each pair counts
once, and `each_perspective` reads every ordered pair row. `auto`, the default, is
resolved by a recipe's plan: the plan writes `once` into the step's params when the
aggregated column is declared symmetric, the merged input's rows are declared mirrored and
`filter_expr` is unset, and any other `auto` reads every row. A run outside a plan
(`mosaic run --feature frame-aggregate`) has no input chain to resolve and reads every row
under `auto`, as 0.1 did; set `pairs` to `once` there. `mean`, `median`, `min`, `max` and
`std` read every row under any rule. The resolved rule enters the run id through the
params, so two runs that read different rows have different ids, and a planned `auto`
that reads every row shares its id with the direct run. The new field enters the identity
of every 0.2 run, and the golden run id of `frame-aggregate/column-speed` moves from `0.1-`
to `0.2-` with a new digest. The reduction lives in `feature_library/aggregate_common.py`
(`AggregateParams`, `PairAggregateParams` and `reduce_column`), which the sequence and
individual aggregates share.

**`sequence-aggregate` and `individual-aggregate` 0.1 are new.** Both reduce one column with
the parameters of `frame-aggregate` (`AggregateParams`), and both require `group` and
`sequence` and copy them from the frame. `sequence-aggregate` emits `unidentified`: one row
of `group`, `sequence` and the value per entry. It takes the `pairs` rule of
`frame-aggregate`, which a recipe's plan resolves for it as for `frame-aggregate`
(`Declaration.pair_rule_column` is `column`), and reads every row under `auto` outside a
plan. `individual-aggregate` emits `individual`: one row of `group`, `sequence`, `id` and
the value per individual. Pair input is grouped by the focal `id1`, written as `id`, over
every perspective row for every aggregation, because each ordered pair row is one focal's
view and `perspective == 0` would drop the rows whose focal is the higher id; its params
have no `pairs` field. Both are scope-free and refuse overlap. `follows_ids` is `False` for
`sequence-aggregate` and `True` for `individual-aggregate`. The registry grows from 60 to 62
features, and no existing run id moves.

**Symmetric and mirrored pair declarations.** `Provides.symmetric` names the output
columns that hold one value on the two perspective rows of a pair in a frame, and
`Provides.mirrored` says the feature writes both rows of every pair on every frame where it
writes one (a non-empty `symmetric` implies it). The column walk propagates both through
passthroughs, payload families, renaming merges and stacks; a widened column is not
symmetric, and a merge is mirrored only when every pair-level input is. `approach-avoidance`
(`aa_event`, `label_id`), `pair-position` and `pair-egocentric` (`AB_dist`,
`rel_heading_cos`), `pair-facing` (`distance`) and `pair-interaction-filter`
(`interaction_id`, `interaction_start`, `interaction_end`) declare symmetric columns;
`pair-keypoints` and `hidra` declare `mirrored` alone. A declaration of these changes
which rows a downstream `sum` or `count` reads, so a change to one bumps the feature's
version. `Declaration.pair_rule_column` names the params field an aggregate reduces, and
`validate.pair_rules` gives the rows each such step reads. The editor wire adds
`PlannedStepWire.pairs`, `once` or `each_perspective` for an aggregate's `sum` or `count`
and `null` for any other step. The MCP `plan_recipe` tool returns it too. The editor
catalog's `CatalogEntry.declaration` gains `pair_rule_column`, `provides.symmetric` and
`provides.mirrored`. A non-empty `symmetric` implies mirrored rows, so a reader takes
`mirrored or symmetric`: the raw `mirrored` flag reads `false` on a feature that declares
only symmetric columns.

**A feature reading a feature's output compares the tracks its input read.** A run with a
feature input records on each row's `consumed_tracks_composition` its inputs' tracks
compositions joined with `+` in input order: a feature input's cell is its upstream row's
own, and a `tracks` input's is the tracks rows'. The cached entry is compared on it as a
run over tracks is, so an entry recomputes when its upstream entry recomputes under the
same run id after a re-conversion, where it used to be served. A run whose only input is
`tracks` records the cell as before. After upgrading, a cached entry of a run with a
feature input recomputes once where its upstream recorded a tracks composition, because
its row recorded the cell without its upstream's part. No run id moves.

**mosaic-api's follow-up.** Its submit answers 409 `dataset_refused` with
`variant_ambiguous` through `submit_request`. Its plan calls `refuse_mixed_schemas(dataset,
"")` and plans with `refuse=False`, so it reports the ambiguity as a problem at `tracks`
until it passes `recipe=`, `scope=` and the variant to `refuse_mixed_schemas` and answers
409 `dataset_refused` at plan. Its test helpers that call `write_tracks_row`
(`tests/helpers/pipelines.py` and `tests/helpers/tracks_tables.py`) must pass
`carries_tracklets`, which is now required.

### The `visual-network` feature

**A new pair feature, `visual-network`.** It writes one row per ordered pair per frame
in which `id1` sees `id2`, by 2-D ray casting from the eyes (Davidson et al. 2021), with
`angular_size_deg`, `n_rays` and `distance`. Its output directory is
`features/visual-network__from__tracks/`. No existing run id, op identity or tracks
variant moves.

### GPU card leases

**A local request leases a GPU card to each step on a GPU lane.** The driver of a local
request, which `mosaic pipeline run --request [--detach]` runs and `mosaic agent serve`
starts, takes one card before it starts such a step and sets the step's
`CUDA_VISIBLE_DEVICES` to that card's UUID, so `cuda` and index 0 inside the step name
it. One user's requests that run at the same time on a multi-card host take separate
cards, and a request waits, checking every 2 seconds, while every allowed card is held.
A GPU step whose run, and the runs of all its upstream steps, were complete when the
request was submitted only records a cache hit, and takes no card and does not wait.
Every other GPU step takes one, also a step below a conversion, whose run id the
submission could not resolve. The driver reads the runs a request computes from
`pipelines/computes/<rid>.json`, and leases a card to every GPU step of a request
without that file, which an older mosaic submitted. The lock is a file per card in
`/tmp/mosaic-gpu-leases-<uid>`, or in `MOSAIC_GPU_LEASE_DIR`, and the kernel frees it
when the step and its supervised tools have exited, also after a killed driver. A host
without `nvidia-smi`, a failed query, a card in MIG mode and Windows leave GPU steps
unleased, as before, with a warning in the driver log. `mosaic pipeline run --recipe`,
`verify`, `score`, `mosaic run` and mosaic-queue workers take no lease. No run id, op
identity or tracks variant moves: the card is part of no params model, recipe, request
or `run_id`.

**A new refusal reason, `gpu_card_not_leased`.** A step that holds a leased GPU card
(`MOSAIC_GPU_CARD` set) and whose `device` names another card or several, such as `1`,
`cuda:1`, `gpu:1` or `0,1`, is refused in its preflight before any coverage check, so
`allow_partial` does not answer it. `0`, `cuda:0`, `cuda`, `cpu`, `auto` and an unset
`device` pass. `RefusalReason` gains the member, so the `reason` of `error_json` and the
`mosaic run` payload (exit code 65) can carry it; its detail is `{"card", "device"}`. A
plan on a host with `nvidia-smi` adds a caution at `params.device` for such a GPU-lane
step. The caution is not part of the fingerprint, and `plan_recipe` gains no field. Every
tracker's `device` description gains a sentence saying so.

**A step's lane follows one declared param.** `lane_for(declared, params=None)` and
`lane_for_step(name, params=None)` take the step's params as a `Mapping[str, object]`,
which accepts a recipe step's params and a submission's. A declaration that names a GPU
param, `Declaration.gpu_when` (`GpuWhen(field, values)`), is GPU work when
`params[field]`, or the field's default where `params` lacks it, is among the values.
Without `params` the answer is the one for the defaults, which is what
`step_type_lane` and the editor catalog list.

`xgboost` and `global-kmeans` declare `gpu_when` on `device="cuda"`, so a step with
`device: cuda` reaches `gpu-train` and raises the `gpu_lane` confirmation. With `cpu`, or
no `device`, they stay on `feature-compute`. No run id moves: `device` was hashed already.
`gpu_when` is a new field of `Declaration` in the editor catalog (`null` for every other
step type). A caller of `lane_for_step` passes the submission's params to follow it.

**A run-log records the card its process was leased.** A `started` event gains `gpu_card`,
`<index>:<uuid>` as `MOSAIC_GPU_CARD` holds it, written only when the process was leased a
card, so a log without it reads as before. `RunLogSnapshot` and `RunStatusWire` gain
`gpu_card` (`""` when unrecorded), folded from the last `started` like `boot_id`, and
`StepStatusWire` gains `gpu_card` with a default of `""`. It is apart from the fit
environment's `gpu`, the card's model name. `runlog.TERMINAL_STATUSES` is unchanged. A
step that runs nothing (a refusal, a cache hit, a stall, a bound step) records the card of
the process that recorded it, and one a driver records ended names none.

**A step waiting for a card is reported.** `DriverLease` gains `gpu_wait_step`, the step
its driver waits to start for a GPU, `""` otherwise. A reader that predates it drops the
key, and a lease file without it reads `""`. `StepStatusWire` gains `waiting_for_gpu`,
true for that step while the lease is live. A brief report lists the waiting step instead
of counting it in `omitted_pending`. `mosaic pipeline status` prints `waiting for a GPU`
as its status and adds a `gpu_card` column when a step recorded one.

**The operator limits the cards a driver may lease.** `mosaic pipeline run --request`
takes `--gpu-cards`, one comma-separated value of `nvidia-smi` indexes (PCI bus order)
or UUIDs among the visible cards, such as `0,1`. A card the host does not show, or an
empty value, ends the command with exit code 1 before a step is recorded, and with
`--detach` before a driver starts. `--recipe` refuses the flag, since an in-process run
takes no card. `ServerConfig` gains `gpu_cards: list[str] | None` (`None` leases every
visible card, `[]` is invalid, an index may be a YAML integer), and `mosaic agent serve`
refuses to start, on standard error before the transport opens, when it names a card the
host does not show. `start_detached_driver`, `run_request`, `LocalBackend`,
`LocalBackend.discover`, `serve` and `serve_http` take `gpu_cards` as a keyword, and a
`DriverStarter` takes the card limit, `tuple[str, ...] | None`, as a fourth argument
after the three it took. The limit is part of no recipe, request or run id.

### Duplicate requests compared by run

**A submission is a duplicate of an open request that computes one of its runs, of any
recipe.** A submission writes `.mosaic/pipelines/computes/<request_id>.json`: the
runs (step, storage, `run_id`, `whole`) its plan left to compute. The request file is
unchanged, so an older mosaic still reads it. A submission compares its own runs with
each open request's. One run computed whole, as a fit, a run named by its entries or
an op that takes no scope, is a duplicate over any entries.
Another run is one only where the two steps' scopes and step scopes overlap. A request
of another recipe computing the same fit is now reported, and two requests of one
recipe whose step scopes split a fit are not. A request without that file, which an
earlier mosaic wrote, is matched by its recipe and scope as before.

`SubmittedRequest.duplicates` holds `OpenDuplicate`s (`request_id`, `steps`): the
submission's steps whose runs the open request computes, empty for a request matched
by recipe. `open_duplicates` replaces `open_requests_matching`. `DuplicateRequest`'s
detail is `{"recipe_digest", "duplicates": [{"request_id", "steps", "steps_omitted"}]}`,
`mosaic pipeline submit --json` prints `duplicates` in that shape, and so does
`submit_pipeline`. Each names at most three steps (`DUPLICATE_STEP_SAMPLE`) and counts
the rest, as the refusal, the warning and the confirmation question do.
The check runs once, after planning, under the submission lock, since it needs the
plan. No run id moves.

### Validation says each caution once

**A listing of cautions says a repeated caution once.** `mosaic pipeline validate` and
the MCP `validate_recipe` merge the cautions of one location and text: the first step
carries it, and its message ends with `; the same holds for steps ...`. The guppies
recipe's six `ANGLE` cautions list as one. `validation_report`, the wire
`ValidationReport` and `mosaic pipeline validate --json` keep one caution per step, as
an editor marks the step a caution names. `merge_cautions` is the merge. `plan_recipe`
is unchanged.

- MCP `patch_recipe` returns only the cautions its edits added over the base recipe, in
  `cautions`, merged among themselves, and counts the ones the base held in the new
  `cautions_unchanged`. An added caution can repeat the text of a kept one. Its
  `problems` and `unchecked` are as before.
- A requirement that any of many columns meets reads `any of 'a', 'b', 'c' and 18 more`
  in a caution, not a chain of `or`. A requirement of up to three names and a problem
  read as before. `NamedColumns.label` is unchanged and `NamedColumns.phrase` is the
  short form.
- A step reading converted tracks still gets a caution for `poseX*` and `poseY*`. Not
  every schema requires them (`mosaic_v1` makes keypoints optional), and a recipe is
  validated with no dataset. A plan reads the tables and does.

### A bound step is the run it names

**A step that a submission binds is never executed.** `bind` maps a step id to a run
(`BoundRef`: `feature`, `run_id`), and the step is that run: its `run_id` is the pinned
one, its storage the bind's, and the steps below it read the run, their run ids
derived from it as from any upstream run. Before, the bind replaced only the step's
`inputs`, and the step ran over the pinned run, so a bound fitting step fitted where
the held-out guard and the reach check skipped it. To read an older speed run, bind
the speed step to it, not the step below.

- The plan gives a bound step the status `bound`, which counts as complete
  (`COMPLETE_STATUSES`). `PlannedStepWire.status` takes it (`StepStatus`), and the
  MCP `plan_recipe` output schema stays within its budget.
- The plan refuses, at `bind.<step>`, a bind of an op step, of a storage other than
  the step's own output storage, and of a run the dataset does not hold, and at `bind`
  a key naming no step of the recipe, which before was ignored, so a typo recomputed
  the step it meant to pin.
- `execute_step` on a bound step computes nothing: it records a cache hit of the
  pinned run (`StepOutcome.state` `bound`), or refuses a bind the step could not have
  written, which a request submitted before this check may hold. `run_pipeline` and
  `run_request` call it in their own process, so a bound step starts no step process.
  A failure above a bound step does not block or refuse the steps below it.
- `request_rollup` reads a bound step as `finished` with the pinned run
  (`StepAttempt.bound`) unless its run-log records a refusal, so a request status,
  `mosaic wait` and the rollup treat it as done. `StepStatusWire.outcome` names it
  `bound` (`AttemptOutcome` gains `bound`) with no liveness. `COMPLETE_STATUSES` moves
  to `graph/model.py`, and the `submit_pipeline` summary and `first_steps` count no
  complete step, bound or drifted, as work.
- A bound step computes no run, so `computes/<request_id>.json` leaves it out.
- `submit_request` plans once with its binds, so the returned plan, its fingerprint
  and the `submit_pipeline` counts and `first_steps` are those of the bound graph.
  `plan_pipeline` and `plan_with_cleanup` take `bind`. MCP `plan_recipe` takes `bind`,
  and a bound submission given the fingerprint of an unbound plan is refused as
  `PlanChanged`, whose message names the binds.

A request submitted before this change whose bind used the old meaning is refused
when its driver reaches the bound step. If that request's driver died after every
other step finished, its rollup is already terminal, so the bind is never re-checked.

No run id moves for a request without binds.

### A request reads failed once no step it has left can start

**A request with a failed step reads `failed` as soon as no unstarted step can
start.** Before, a failed request with an unstarted step read `running` while its
driver lease file existed, then `orphaned` once the lease went stale, even when every
unstarted step sat below a failed one and no driver would start it. The rollup now
walks down from each failed step with the walk the drivers use to block a branch
(`blocked_by`, which stops at a bound step). When every unstarted step is below a
failed one, the request reads `failed` at once, and `mosaic wait` ends with exit
code 1. A request that can start a step beside the failure keeps reading `running`
under its lease.

- The rollup reads the recipe file to decide. It stays `running` if the recipe cannot
  be read. `request_verdict` reads neither the lease nor the recipe.
- `run_pipeline` releases its lease in that case, so a call that left steps unrecorded
  below a recorded failure ends the request instead of leaving it to read `orphaned`.
- MCP `get_request_status` defaults to `brief: true`, listing the steps that need
  attention and counting the rest in `omitted_finished` and `omitted_pending`. The
  CLI's `mosaic pipeline status` keeps its default. A result above the size budget is
  refused naming the arguments that narrow it, less `brief` once it is true.
- The recipe readers move from `store.py` to a leaf, `recipe_store.py`, which the
  rollup imports without the request listing and status wires above it.

### `lightning-action` cross-validation

**`lightning-action` takes `cv_folds`.** With it, and the `cv_seed`, `cv_unit`,
`cv_blocks_per_sequence`, `cv_gap_frames` and `cv_group_by` settings that `xgboost` and
`sequence-classifier` take, a fit trains one package model without each fold beside the
full model. The run directory then holds `cv_folds.parquet`, as the other two write it,
and a directory `lightning_action_model_fold<k>` per fold beside
`lightning_action_model`. The bundle gains a `cv` key that names them, and a bundle
without it loads as before. A training entry is scored by its fold's model, so the
probabilities a `probability-ensemble` blend or `tune-threshold` reads are out of fold.
Unset, none of the settings enters the run id. No run id moves.

### Sharded embedding labels

**`prepare-embedding-data` writes shards, in bounded memory.** Version 0.2 writes
`models/prepare-embedding-data/<run id>/labels/train/shard-NNNNN.slp` and
`labels/val/shard-NNNNN.slp` in place of `labels.slp` and `labels.val.slp`. A shard
holds whole windows of one source entry, up to 512 frames, and a longer window gets a
shard of its own. The index row's `artifact_path` is the `labels` directory, which
appears only once it is complete. Each entry's frames are decoded once, so memory no
longer grows with the number of windows: 40 windows took 292 MB where they took
5,434 MB, and 400 windows of 4 frames in 10 shards took 474 MB. While an entry is
written, its planned frames also sit on disk as PNG files, about the size of that
entry's frames. The version segment of the run id moves from
`prepare-embedding-data.0.1-3862762b90` to `.0.2-3862762b90`, so a 0.1 preparation is
not reused: the same parameters prepare again under the new id. 0.1 runs stay on disk
and readable under their own ids.

**`train-sleap` trains on a labels directory.** `labels` may be a directory whose
`train/` and `val/` hold `.slp` shards, or the run id of a preparation that wrote one.
The fingerprint of such labels covers every shard in order. Neither the fingerprint of a
`.slp` nor any `train-sleap` run id moves.

### `sequence-classifier` training options

**`sequence-classifier` predicts on its `device`.** `apply_device` is now `auto`,
`cpu` or `cuda`, default `auto`: a network predicts on `device` where CUDA exists and on
the CPU otherwise. It was `cpu` by default. A new run on a GPU host therefore predicts on
the GPU, and its probabilities can differ in the low bits from a CPU prediction under one
run id, since `apply_device` is not hashed. `cpu` restores the old behavior. An apply also
runs at `n_threads` threads and restores the process's count afterward. No run id moves.

**`sequence-classifier` takes label smoothing and refinement stages.** `label_smoothing`
(default 0) smooths the cross-entropy targets. Every head's options gain `stages`
(default 1): each stage after the head is a default `tcn` that refines the logits before
it, every stage trains on a loss of its own, and the step's `temporal_reach` adds 63
frames per stage. A model's bundle records `stages` in `head_config`, and a bundle
without it loads as one stage. At the defaults neither setting enters the run id, and a
fit computes the network it did before. No run id moves.

**`xgboost` and `sequence-classifier` keep tied entries in one fold.** `cv_group_by` maps
an entry token to a tie key or a list of them, such as an animal or a session. Training
entries linked by shared keys, directly or through a chain, are dealt into one fold, the
largest tie first to the fold with the fewest entries. With every entry a tie by itself
the folds are those dealt before. It needs `cv_folds` and `cv_unit` `sequence`, and
`cv_folds.parquet` keeps its columns. Unset, it does not enter the run id. No run id
moves.

**`sequence-classifier` takes a head from an installed package.** An entry point in the
`mosaic.sequence_heads` group names a head: its name is the value of `head`, and its
object is a `HeadSpec`. `get_head` loads it on the first lookup and registers it, so the
command line and a queue worker find a head that a recipe names. A registered or built-in
head of that name takes precedence. An entry point that fails to load, is not a `HeadSpec`,
carries another name or shares its name with a second one is refused with a `ValueError`
naming it and its distribution. `head_names()` lists installed names without loading them.
An installed head is hashed by its name, options and `head_revision`, as a head registered
in Python is. No run id moves.

**`sequence-classifier` gains a `transformer` head.** Its options are `hidden` (128),
`layers` (4), `attention_heads` (4, a divisor of `hidden`), `window` (64), `kernel_size`
(5, odd) and `dropout` (0.1). A convolution of `kernel_size` frames gives the layers
position, and each frame attends to its block of `window` frames and the blocks on either
side, so a series of any length predicts in one pass at a cost that grows with its length.
The step's `temporal_reach` is `kernel_size // 2 + (layers + 1) * window - 1` frames, 321
by default, plus 63 per refinement stage. It takes `stages` as every head does. No run
id moves.

**`sequence-classifier` gains a `unet` head.** Its options are `hidden` (64), `depth`
(4), `kernel_size` (5, odd) and `dropout` (0.3). Each level convolves twice with batch
norm and halves the frames by a max pool, and each level on the way back up doubles
them by nearest-neighbor upsampling, joins the skip of its level and convolves twice.
A series is padded to a multiple of `2 ** depth` frames by repeating its last frame.
The step's `temporal_reach` is the bound
`(4 * (kernel_size // 2) + 1) * (2 ** depth - 1)` frames, 135 by default, plus 63 per
refinement stage. No run id moves.

### Per-keypoint body-frame features and individual wavelets

**`keypoint-kinematics` measures in the animal's own frame.** A new `heading` param names
a (neck, tail base) pair. Set, each reported keypoint gains `vx__{kp}` and `vy__{kp}`,
its velocity along the heading and along the heading's left-hand normal, and
`ego_x__{kp}` and `ego_y__{kp}`, its position from the midpoint of neck and tail base
along the same axes. On a 3D table the heading is projected on the XY plane and
`vz__{kp}` is unchanged. The four columns are NaN where either heading keypoint is
missing or the two coincide in the plane. Unset, `heading` stays out of the identity, so
`keypoint-kinematics/default` keeps `0.1-4bfb0ea209`. The run-id golden adds
`keypoint-kinematics/heading`.

**`pair-keypoints` places the partner in the focal's frame.** A new pair feature writes,
for each ordered pair and frame both animals share, `partner_x__{kp}` and
`partner_y__{kp}`, each partner keypoint's position from the focal's body center along
the focal's heading and its left-hand normal, and `partner_vx__{kp}` and
`partner_vy__{kp}`, its velocity along the same axes, taken on the partner's own frames.
`inter_distances` adds `inter_dist__{a}__{b}`, the distance from the focal's keypoint `a`
to the partner's keypoint `b`. `heading` is required, and a 3D table is refused. The
run-id golden adds `pair-keypoints/heading` and `pair-keypoints/inter-distances`.

**`individual-wavelet` transforms each individual.** A new feature runs the wavelet
transform of `pair-wavelet` on individuals and writes `W_{col}_f{fi}`, the log power of
input column `col` at frequency index `fi`, beside `frame` (or `time`), `id`, `sequence`
and `group`. It takes the params of `pair-wavelet` and reads the columns `cols` names,
else the `PC*` columns, else every numeric feature column. With a `frame` column, an
individual's missing frames read as NaN, and a coefficient is NaN where its wavelet
support covers a missing frame or a NaN, which blanks each frequency for half its
wavelet's support on each side: about 40 s at 0.2 Hz and 1.6 s at 5 Hz with the default
wavelet. A repeated `(frame, id)` and a non-integer frame are refused. The run-id golden
adds `individual-wavelet/default` (`0.1-0fbf2d766d`) and
`individual-wavelet/params-nfreq` (`0.1-9221abe0f4`), the identifiers `pair-wavelet` has
under the same params, each under its own feature's directory. `pair-wavelet/*` lines do
not move.

### One-call submission from an agent

**A recipe file as a recipe argument.** The MCP server's recipe arguments also take
`{"path": "<file>"}`, a JSON file inside the `recipe_roots` of the server's
configuration, read at each call. A submission saves what it read under its digest, so
a later edit of the file changes nothing submitted. A path outside the roots is refused
with `outside_roots`, and a server without roots refuses the form with
`roots_not_configured`. A file that is missing or not JSON is `json_file_unreadable`,
which the CLI's `@file.json` arguments now raise through the same reader.

**`plan_fingerprint` is optional on `submit_pipeline`.** Without it the submission is
planned in the same call, and its confirmation conditions still refuse it until it is
confirmed. With one, a changed plan still refuses the submission as a conflict. A
cleanup without it is refused with `cleanup_needs_plan`.

**A compact `submit_pipeline` result.** `SubmittedPipeline.steps` is replaced by
`counts`, the steps by plan status, `first_steps`, the first three steps to compute,
and `truncated`, whether more are to compute. A result stays under 1,000 characters
whatever the recipe's size, and `get_request_status` with `brief: false` lists every
step.

**`--recipe` takes a file path.** The `mosaic pipeline` verbs read a `--recipe` value
that names an existing file, and does not open with `{`, `[` or `@`, as that file. A
value that names no file and is not JSON fails saying both. The `@file.json`, `@-` and
inline JSON forms are unchanged.

**A step scope file.** A bare `--step-scope @file.json` holds a JSON object of `STEP:
SCOPE`, each scope checked as a `STEP=SCOPE` token's is. A step named twice across the
tokens and the file is refused.

### Individual results joined onto pair rows

**A pair consumer reads per-individual inputs.** A feature whose `emits` is `as-input`
or `pair` takes an individual-level input after a pair-level input 0. The merge joins
the individual input onto each pair row twice, on the order column and `id1`, then on
the order column and `id2`, and names each measurement `<column>__id1` and
`<column>__id2`. Recipe validation predicts the same names and accepts the inputs;
`ConsumerDecl` gains `expands_individuals`. A pair row without both individuals in that
frame is dropped, a repeated `(frame, id)` on the individual side is refused, and an
entry whose pair input holds no rows beside individual rows is an `entry_error`
(`PairRowsMissing`). Every other consumer, the reverse order and `load_values` keep the
refusal.

**What moved: nothing.** These inputs were refused before, so no run id, digest or
stored output moves, and no line of `feature_run_id_golden.json` changes.

### Agent reads and waiting

**A smaller `describe_step_types` search.** A search lists each step type of its
page by category, name to summary, in `listing`, and no longer returns index rows
in `entries`. When the page would exceed 4,500 characters, every summary is cut at a
word to one length, so a listing of the whole catalog stays under 5,000 characters.
`names` with `detail: "summary"` still returns the index rows. No identifier moves.

**`mosaic wait`.** `mosaic wait <request ids> --until any|all [--timeout S] [--json]`
reads each request until any or all of them end, past the 45-second cap of one status
read, and prints each one's verdict. `orphaned` ends a wait and stays out of
`runlog.TERMINAL_STATUSES`. It exits 0 when every ended request is `finished`, 1 when
one is not, 124 on a timeout and 2 for an unknown or unreadable request. It opens the
dataset read-only.

**`list_activity` since a read.** Each page reports `as_of`, when its read began, and
`since` lists only the requests created and the attempts created, started or ended at
or after it. `list_runs` and `list_requests` take it as `changed_since`.
`parse_instant` moved from `core/pipeline/markers.py` to `mosaic.runlog`. No
identifier moves.

### Recipe, scoring and verification fixes

**`pair-posedistance-pca` reports its explained variance.** A fit writes
`explained_variance.json` beside `model.joblib`: the share of variance each component keeps,
their running total and the samples seen. It is the run's report resource. The run id does
not change.

**`orientation-rel` runs without a body-scale run.** With `scale` unset and no
`body-scale` run in the dataset, the run failed with `FileNotFoundError` on the missing
index. It now scales each row by the focal individual's median keypoint distance in that
frame, as the param's description says. A `scale` that names a run the dataset lacks still
fails. The default, the params and every run id are unchanged.

**`pipeline verify` bounds threads and takes `--step`.** Each step is fitted and applied
with every BLAS and OpenMP threadpool limited to `--n-threads` (1 by default), where the
libraries used their own count before. `--step <id>`, repeatable, verifies only the steps
named and reports the rest as skipped. A step the recipe lacks is refused. No run id
changes.

**A plan cautions about a large `xgboost` fit on the CPU.** `plan_recipe` and `mosaic
pipeline plan` caution on an `xgboost` step whose `device` is `cpu` and that is asked for
more than 50 entries, when the host can import `torch` and shows a GPU
(`CUDA_VISIBLE_DEVICES`, or `/dev/nvidia0` when it is unset). The default, the run ids and
the lanes do not change, and the plan does not import `torch`.

**`pipeline score` scores each held-out group.** `test_scores.json` gives every member a
`per_group` mapping of group to `n_entries`, `n_scored`, `accuracy`, `macro_f1` and
`per_class_f1`, and `test_scores.txt` a "by group" block when there is more than one
group. A group's score pools the counts of its entries, as the pooled score does, so no
entry's own `macro_f1` is averaged. The scores already reported do not change.

**`preview_output` names the report.** Its description says that one entry's rows hold no
pooled scores and points to the run's report resource for an `evaluate-labels` run's
pooled metrics.

**Catalog reach of `sequence-classifier` by head.** The step-type detail gains
`temporal_reach_by_option`, the reach of each registered head at its own defaults
(`mlp` 0, `tcn` 63, `gru` unknown), beside `temporal_reach`, which stays that of the
default head. A step type whose params model has a field without a default now reports
its reach from the other fields instead of `unknown`. The plan reads each step's own
params as before.

**`zip` beside `repeat`.** A recipe step or input item binds names in lockstep with
`zip`, as `"zip": {"behavior": ["attack", "mount"], "threshold": [0.3, 0.6]}`, which is
two steps where `repeat` would make four. The lists must have the same length, the id
names at least one zipped name, and beside a `repeat` the zip is one more axis of the
product. The expanded recipe, its digest and every run id are those of the steps written
out in full, so no existing recipe changes.

### Appearance re-identification with SLEAP embedding models

**`train-sleap` trains an embedding model.** `head` gains `embedding`, a network that
maps the crop of each detection to an appearance vector. It needs sleap-nn 0.3.5 or
later and trains on one device. Before the claim, the run refuses the scopes and labels
that cannot train: `global_id` without the declaration that each track name is one
individual in every video, or on labels that are not a `prepare-training-data` run with
`track_by="alias"`; `tracklet` on labels that are not a `prepare-embedding-data` run, or
without `restrict_same_video`; fewer than two tracks; labels with no validation file;
and more than one device. An embedding model fine-tunes only from an embedding base.

**Typed `train-sleap` settings.** `train-sleap` gains `batch_size`, `backbone_size`,
`pretrained_backbone`, `stem_stride`, `max_stride`, `optimizer`, `learning_rate`,
`ensure_grayscale` and `cache_images`, each unset by default. Unset, a pose head writes
the config it wrote before, and an embedding head writes a batch of 64, a tiny convnext
or swint with its ImageNet weights at stem stride 4, AdamW at 1e-4, xavier
initialization, evaluation every epoch and a checkpoint monitor on the selection metric.
`backbone_size`, `stem_stride` and a true `pretrained_backbone` are refused with `unet`,
and a convnext or swint `max_stride` other than 16 times the stem stride is refused, as
is `ensure_grayscale` with `pretrained_backbone` on a pose head, which sleap-nn trains
on RGB. `stem_stride` sets the stem's stride only, so ImageNet weights load at any
stride. On an embedding head the objective's sampler sets the training batch, and
`batch_size` sets the validation batch. The fields enter the run id, so every
`train-sleap` run id moves while the op stays at 0.3.

**`prepare-embedding-data` and `assign-identities`.** `prepare-embedding-data` cuts short
training windows from a `sleap` tracker run into a training file and a validation file.
The two lists share no recording, and the sequences of a divided recording are one
recording. `assign-identities` builds one prototype per named identity from reference
tracks and writes a tracks variant whose `identity` column names the same individual in
every video. An assigned tracklet's `id` is its identity's position among
the sorted names, and an unassigned tracklet takes a negative `id` numbered within its
entry. A downstream step names the relabeled variant with `tracks_run_id`, because the
source and the relabeled variant both contain every entry. Each relabeled row records its
source's `first_frame`, and its `consumed_composition` folds into the source's cell a
digest of the entry's tracks and appearance tables and of every reference entry's
composition, first frame and tables. A direct run writes a table again when any of them
changes. A recipe step treats a variant that covers its scope as done, so it recomputes
only with `overwrite`.
The variant is minted through `chained_variant_payload`, as `resample-tracks` and
`assign-arenas` mint theirs.

**Appearance tables.** A `sleap` model list that ends in an embedding model tracks by
appearance with `features="embeddings"`, `scoring_method="cosine_sim"` and
`candidates_method="local_queues"`, and writes `tracks/<variant>/appearance/<entry>.parquet`
beside each tracks table. The tracks index gains the trailing column
`appearance_abs_path`, after `first_frame`, blank on a row without a table and on every
older row. The appearance table is placed on the recording's frame axis with its tracks
table, and is published again with it when the sequence's first frame moves.
`mosaic reindex` and relocation rewrite it, and a coordinate change keeps the vectors
(`emb_` columns). The sleap index gains the column `n_vectors_unmatched`, the count of
vectors dropped for detections without a tracks row. The column is blank on older rows
and on runs without an embedding model, and is kept from the recorded row when a rerun
reuses the table. An entry with no detections publishes empty tables. An embedding
run allows each entry silence in proportion to its frames, and never less than
`idle_timeout`.

**`track_by` column.** A `prepare-training-data` index row records `track_by`, blank on
rows written before the column. A rerun of an older preparation fills it.

**Written values.** A `sleap` index row's `model_type`, and the `model_type` in its
variant's `params.json`, name every model of the run's set joined with `+`, such as
`centroid+centered_instance`, where they named the first. A `train-sleap` model row's
`n_epochs` counts the epochs the run trained, 0 when it logged none, where it recorded
`max_epochs`. A SLEAP step writes each file under a staging name with `.partial` before
its last suffix, `labels.slp` as `labels.partial.slp` where it was `labels.slp.partial`,
and moves it into place when the step succeeds.

**Validation windows.** `prepare-embedding-data` gains `val_windows_per_entry`, 60 by
default: each validation entry keeps that many windows, evenly spaced. Unset keeps every
window.

**Checkpoint metric.** An embedding `train-sleap` run writes
`trainer_config.model_ckpt.monitor` as `eval/val/<metric>` for the
`trainer_config.eval.select_metric` in effect after `sleap_overrides`, `rank1` by
default, with that metric's `mode`. An override whose monitor names another metric, or
whose `mode` is wrong for it, is refused before the claim. sleap-nn stops early on the
selection metric and keeps the monitor's best epoch.

**Planned preparations.** `mosaic pipeline plan` reports a finished
`prepare-training-data`, `prepare-embedding-data` or `convert-points` run as complete,
where it reported no coverage for one.

**Relative manifest path.** A dataset opened through a relative `-m` path writes
root-relative index rows, where it wrote absolute ones.

**Stale model directory.** `train-sleap` removes `run_root/model` before it trains, for
every head. Under `overwrite` or a retry, sleap-nn used to write `model-1` beside the
stale directory, and mosaic registered the stale one.

**No other run id moves.** The `sleap` run id, the tracks variant, the
`prepare-training-data` run id and the feature run ids are byte identical. The new
columns and the provenance recorded in a variant's `params.json` are not part of any
identifier.

### Two tracks variants of one entry through the graph

**No identifier moves.**

- A dataset with two tracks variants of an entry no longer refuses every graph step with
  `schema_family_mismatch`. `refuse_mixed_track_schemas` compares the families of every
  candidate row (`variant_candidate_rows`) and chooses no variant, so a tracker sweep
  plans, submits and runs through a recipe and through the MCP. Two families on one entry
  still refuse by name.
- A step that reads tracks and names no variant of an ambiguous entry is now a plan
  problem at that step: at `tracks` for a feature, and at `params.source_tracks_run_id`
  for `resample-tracks` and `assign-arenas`. `plan_recipe` lists it, `submit_pipeline`
  raises `RecipeRefused`, and a step that meets it after submit refuses as
  `recipe_refused`. The other steps of the request run.
- `select_variant_rows` raises `AmbiguousTracksVariant`, a `ValueError` with the same
  message that carries `entry` and `variants`.

### The `hidra` feature

**No identifier moves.** The feature run id golden gains `hidra/default`.

- `hidra` (`behavior/feature_library/hidra_feature.py`) runs HiDRA's published mouse
  social-behavior heads zero-shot through `hidra-predict`, located by `HIDRA_ENV`
  (`MOSAIC_HIDRA_CONDA_ENV`, `MOSAIC_HIDRA_BIN`). It writes one row per frame and
  ordered pair with `prob_<action>__<lab>`, `call_<action>__<lab>` and
  `predicted_label`. The weights revision is hashed. Its directory under `models_root`
  (or `MOSAIC_HIDRA_MODELS_ROOT`, or `~/.cache/mosaic/hidra`) is not.
- A run records the HiDRA install that predicted each entry (version, source commit,
  bundled thresholds and head table) under `hidra_provenance/` in its run root.
- A new `hidra` pytest marker and CI job run the feature against the real program. The
  job installs HiDRA unpinned and also runs weekly.

### Arena layouts, the `assign-arenas` op, and pairs within one arena

**No identifier moves.** Run ids, entry keys, compositions and paths of existing
artifacts are unchanged. The op golden gains `tracks/assign-arenas-variant`, and the
`mosaic describe --json` golden gains an empty `arena_layouts`.

- A dataset gains the `arenas` root, filled by `backfill_roots` with no manifest version
  move. `Dataset.set_arena_layout(layout, group=, sequence=, camera=)` writes one
  `ArenaLayout` (`core/arenas.py`) per recording and camera to
  `arenas/<recording_storage_name>[.<camera>].json` and a row of `arenas/index.csv`
  with its digest, under the index lock. A divided recording is keyed `(G, "")`, and
  an undivided one by its entry. A write refuses `(G, "")` for a group that is not
  continuous, a sequence of a divided recording, a recording without an entry in the
  media or tracks index, and a file name another key uses.
- `Dataset.arena_layout(group, sequence, camera="")` tries the entry's key, then its
  recording's, under the camera and then under camera `""`, and skips a `(G, "")`
  row of a group that is not continuous. `Dataset.arena_layouts()` refuses
  (`ArenaIndexError`) an index that does not parse, two rows of one key, a file that is
  missing or does not parse as a layout, and a file whose digest differs from its row.
  Both read without the lock and write nothing. `Dataset.recording_named` finds a
  recording by its summary name.
- `mosaic arenas set -r <recording> (--layout FILE | --xs ... --ys ...
  [--exclude-x x0,x1] [--exclude-y y0,y1]) [--camera]`, where a strip is excluded from
  each grid arena it crosses and one whose lower edge is not first or that crosses no
  arena is refused, and `mosaic arenas show [-r <recording>] [--camera] [--json]`. The
  MCP `manage_dataset` gains the action `set_arenas` (`recording`, `camera`,
  `arena_layout`), and `describe_dataset` and `DatasetSummary` gain `arena_layouts`.
  An arenas index or layout file that cannot be read is an `inventory_errors` entry.
- The standard track schemas (`mosaic_v1`, `trex_v2`, `mosaic_cm_v1`) declare an
  optional text column `arena` (`TrackSchema.optional_text`), and a non-text value is
  refused whatever `strict` says. `classify_column("arena")` is `invariant`.
- The `assign-arenas` op (version `0.1`) reads a tracks variant and writes a new one.
  Each row gains `arena` from its body center, a row in an excluded rect, in no arena
  or without a position is dropped, and above capacity the rows of highest
  `confidence` are kept. Without a `confidence` column an arena above capacity is
  refused. `id` becomes the arena's ordinal at capacity 1, and otherwise numbers the
  `(ordinal, source id)` pairs. The variant id is its params and its source variant.
  Each row records `<source composition>;arenas=<digest>` and its source's
  `first_frame`, so a changed layout recomputes the recording's tables and the features
  that read them. A run reports each entry's dropped rows in a `rows_dropped` run-log
  event, an ordinary event kind, and an entry whose cameras find different layouts
  fails with that reason. The pure step is
  `core/pipeline/arena_assignment.assign_arenas`.
- Every registered feature declares `relates` (`RelatesLevel`: `none`, `arena-aware`,
  `arena-blind`). The pair features form pairs through `core/individuals.py`
  `individual_pairs(ids, id_arenas(df))` (or `same_arena_mask`), which pairs only
  individuals of one arena when the table has `arena`: `pair-position`,
  `pair-egocentric`, `pair-facing`, `pair-interaction-filter`,
  `pair-posedistance-pca`, `approach-avoidance`, `orientation-rel` and
  `neighbor-delta-response`. A table without `arena` gives the rows it gave, and no
  feature version moves. `run_feature` fails the entry of an `arena-blind` feature
  (`nearest-neighbor`, `social-motion-summary`, `attention-target`,
  `collective-motion-metrics`, `ffgroups`, `ffgroups-metrics`, `local-order-metrics`,
  `nn-delta-bins`, `nn-delta-response`) when its input holds two arenas, or when its
  recording has a layout of several arenas and its input names none
  (`ArenaBlindFeature`). Such a feature serves no cached output of an entry whose
  recording has a layout of several arenas, so `run_feature` recomputes and refuses an
  output computed before the layout was declared. A `Pipeline` or recipe step whose
  run is complete is not run again and keeps that output until `mosaic run --overwrite`
  or `Pipeline.run(force_from=...)` recomputes it.
- `tracks_identity.resample_variant_payload` is renamed `chained_variant_payload`, and
  `resample-tracks` and `assign-arenas` share their source resolution
  (`tracking/ops/chained_tracks.py`). `write_tracks_row` takes `consumed_composition`
  to record in place of the composition of its source roots.

### Training splits by recording, and the group and recording of an annotated frame

**Every `prepare-training-data` run id minted without `split_by` moves.** `split_by`
gains `"recording"` and defaults to it, and the dumped default enters the run id. The
op version stays `0.3`. A preparation that set `split_by` to `"sequence"`, `"group"` or
`"frame"` keeps its id. A training run named by a moved preparation's run id moves when
it is trained from the new one. The golden entries `prepare-training-data/run-id`,
`run-id-revisions-named` and `holdout` move.

**A keypoint set saved again with a frame of a divided recording is a new revision.**
Its frames record that recording, so its digest, and the run id of every preparation that
reads it, differs from those of the revision saved before. A set without such a frame
saves the bytes it had, and an existing revision keeps its digest.

- `split_by="recording"` draws every sequence of a divided recording as one unit,
  `"{origin}:{group}:"` (`split.recording_unit_key`), and each other sequence as its
  sequence key. Without a divided recording it draws as `"sequence"` does. The unit
  comes from the revisions alone: a sequence is drawn as its divided recording when a
  saved frame of it records one. A library that claims a project's revision draws its
  recordings without linking the project, and a later change to the project's
  continuous groups, or an unreachable link to it, changes neither the split nor the
  run id. The claimed revision itself must still be readable. A hold-out removes every
  frame of its recordings.
- The run id takes no term for the recordings. A recording split's identity is its
  parameters, its revisions' content and its hold-out units.
- `PoseFrame` gains `recording`, a `FrameRecording` of `kind` and `key`, and the
  `mosaic-pose-annotations` frame record gains `recording` (`kind`, `group`,
  `sequence`) at format version 2. `write_keypoint_set_revision` and
  `anchored_keypoint_set` set it on every frame whose group the saving dataset
  declares continuous, replacing the recording that the caller set, and leave it unset
  on every other frame. A file's record of an undivided recording is accepted, and a
  preparation reads it as unset. A group declared after a save applies from the next save. A
  frame without it, including every frame of a revision saved before the field, has a
  sequence that was not part of a divided recording at save time, and is drawn as its
  own sequence unless another saved frame of the sequence records one. A version-1
  file that records a recording is refused.
- `split.recording_unit_key` takes an origin uuid and a `RecordingKey`.
- `sequence_groups` with `split_by="recording"` is refused when the parameters are
  validated.
- The unit noun of `"sequence"` in refusals is now "sequence", and a refusal of a small
  split or a hold-out names the unit of its `split_by`.
- `split.unit_key` takes `recording_units`, the sequence keys of the members of divided
  recordings mapped to their recording unit.
- `PoseFrame`, `AnnotationFrame` and the `mosaic-pose-annotations` frame record gain
  `group`, `""` by default. A state with a frame of a non-empty group or a recording is
  written at format version 2, and every other state at version 1 with the bytes it
  had. A mosaic older than this refuses a version-2 file as newer, and a version-1 file
  that records a group is refused. A frame that no frames run extracted takes the
  group its revision records, so its sequence key and unit name `(group, sequence)`.

### A recording's calibration, wall-clock labels and division summary

**No identifier moves.** Run ids, entry keys, compositions and paths are unchanged.

- `Dataset.set_media_calibration` takes `recording=` (a recording's name as the
  summary lists it) and `camera=`, and writes the value on every matching media row.
  `recording=` with `group=` or `sequence=` is refused.
- `Dataset.media_calibration(group, sequence, camera=None)` refuses two scales in one
  camera, as before, and now refuses cameras that record different scales unless
  `camera=` names one. A camera without a scale beside a camera with one counts as
  different. `scale-to-cm` reads the scale of the camera that a tracker reads, the
  first by name, so an entry calibrated only on a later camera now refuses with no
  recorded scale.
- A media scan or a division write keeps a calibration for a new row of a divided
  recording from the rows of its recording and camera when they agree. A store or a
  sequence added to the recording then keeps the scale.
- A division write labels each division without a label by its start on the store's
  `timezone_local` clock (`2021-02-19 11:22:53 PST`), or in UTC
  (`2021-02-19 19:22:53Z`) without one. A label already recorded is kept, and a
  later write labels divisions written before (`division_display_name`). A label
  cleared with `set_display_name(..., "")` is written again by the next write, and a
  division's `display_group` and `derived_from` are kept.
- `Dataset.set_display_name` keeps a sequence's `derived_from` lineage, which it
  used to clear. Every writer of `sequences.csv` goes through
  `amend_sequence_labels`, which keeps the cells a writer does not set. It reads
  the row and appends the amended row under one lock, so two writers of one entry
  keep both cells. `read_sequence_labels` reads a `sequences.csv` without a header
  as no labels.
- `DividedRecordingSummary` gains a nullable `division`
  (`RecordingDivisionSummary`: `frames`, `chunksize`, `identity`, `camera_serial`,
  `first_start_utc`, `last_start_utc`, `n_breaks`). `mosaic describe` prints one
  `division` line per recording divided from its stores.
- The MCP `SequenceRow` and the entries of `mosaic sequences --json` gain
  `first_frame`, `frame_count`, `start_utc` and `follows_gap`, `null` unless the
  entry is a division of a store.

### Dividing an imgstore at scan and import, and manifest version 4

**Manifest version 4, written only by a dataset that divides a store.** A media
source gains `division` (`MediaDivision`: `frames`, `identity` `store` or `camera`,
an optional `name`), and `MANIFEST_VERSION` is 4. A manifest is written at 4 when a
media source declares a division or a write has put division rows in the media
index. Every other manifest is written at `UNDIVIDED_MANIFEST_VERSION`, 3, as
before. A mosaic older than this raises `ManifestVersionError` on a version-4
manifest. Reading a version-3 manifest changes nothing in memory.

- `mosaic sources add --divide-frames N [--recording-by store|camera]
  [--recording-name X]` and the MCP `manage_dataset` fields `divide_frames`,
  `recording_by` and `recording_name` declare it (`SourceFields`).
- `scan_media(include_partial=False)` returns a `MediaScanResult` (`path`,
  `divisions`, `held_back`, `refused`) instead of a `Path`. A dividing source writes
  one row per division (`assignment_source` `scan-imgstore-division`) in place of
  the store's row, and declares each recording in `continuous_groups`.
  `mosaic scan --include-partial` releases the sequence still recording, and
  `mosaic scan --json` adds `divisions`, `held_back` and `refused`. The MCP's `scan`
  takes `include_partial` and returns `divisions`, `held_back` and `refused`.
- `MediaIndexScope.division` divides the one store its directory is, under a
  derived name when `group` is `""`. `write_media_index(include_partial=False)`
  replaces every row of the store in one index write, and `MediaIndexResult` gains
  `divisions`, `held_back` and `refused`. The rows stay `assigned`, and a scan of a
  source that does not divide keeps them.
- `DivisionRefused.reason` gains the refusals of a write: `synchronized_store`,
  `not_one_store`, `assigned_store`, `recording_name_taken`, `mixed_recording`,
  `redivision_with_outputs` and `tracking_unregistered`. Dividing a recording again
  (another rule or name, a division that moved, a store indexed whole) is refused
  while its entries have outputs, which `Dataset.entry_outputs` lists. The tracking
  outputs are listed after `mosaic.tracking.register_ops()`, which `mosaic scan` and
  the MCP call. Call it before a write that divides.
- `Dataset.set_continuous_groups` refuses to leave out a recording whose store the
  media index divides.
- A converted table of a division is numbered from 0 and placed at the division's
  `first_frame`. A table that continues past the division's frames is refused. Label
  events of a division move to its `first_frame`.
- A division's `time` is moved by its time offset (`ResolvedMedia.time_offset`,
  `EntryAxis.time_offset`, `EntryHints.time_offset`,
  `shift_to_recording_axis(time_offset=...)`). The offset continues the division
  before it at that division's rate, which is `first_frame / fps` at one rate, and
  after a gap, a store boundary or a missing division is the store clock's offset.
  A table written while the division before its own was missing keeps the clock's
  time once that division is written, and does not read as out of date.
- A division scope or a dividing scan of a store indexed whole is refused while that
  store's entries have outputs, whether or not the other stores of its camera are
  divided. A recording divided again without outputs is reported on stderr.
- Indexing a divided store whole divides its recording again: a scan without a
  division (`index_media`, or a source whose division was removed), `reassign=True`
  over the divisions a scope assigned, and a `MediaIndexScope` without a division.
  It is refused with `redivision_with_outputs` while the entries of the replaced
  division rows have outputs. When it is written, each recording that keeps no
  division row leaves `continuous_groups`.
- A write of division rows raises the manifest to 4 once its refusals pass and
  before it writes the media index, and declares the recordings continuous after
  it. A refused write leaves the manifest as it was.
- `Dataset.division_facts` gives each division's first frame, start, frames, gap
  and time offset (`OrderFacts` gains `frame_count`, `follows_gap` and
  `time_offset`). Two divisions are neighbors only where the second's frames
  continue the first's (`recording.adjacent`). A gap, a store boundary or a refused
  division ends the overlap, and the feature cache recomputes the entries whose
  neighbors changed.
- `tools/check_divided_store.py` divides a real store through both paths into a
  scratch directory and checks the rows, the boundary frames, an export and the
  store's listing.
- Undivided datasets keep their manifests, indexes, compositions and run ids.

### One media index row per division of a store, and reads of a division's chunks

**Seven trailing media index columns.** `media_raw/index.csv` gains `chunk_first`,
`chunk_last`, `first_frame`, `start_utc`, `start_source`, `follows_gap` and
`division_rule` after `cm_per_pixel`. All seven are text and blank on an
undivided row, and every write adds them blank to an index that lacks them. A
division row fills all seven, and a row that fills some and not others is
refused when it is read. A division row's `frame_count`, facts, `size_bytes` and
`mtime_iso` are those of its chunks, its `video_uuid` is its
`imgstore-division/1` uid, its `camera` is blank, its `camera_serial` is the
store's, and its `assignment_source` is the new `scan-imgstore-division`, or
`assigned` when a `MediaIndexScope` writes it. Nothing writes a division row
yet: `build_division_rows` (`core/media/store_division.py`) builds them from a
plan.

- A media row is keyed by `media_row_key`: its path and its chunks.
  `Dataset.media_rows_of`, `indexed_entries_of` and `indexed_entry`, and
  `MediaRows.positions`, take these keys, and `ResolvedMedia.row_keys` gives them.
  `media_row_division_key` is `media_row_path_key` with the chunks, for the
  control plane, which keys a row on `media_row_path_key` today.
- `ResolvedMedia.windows` gives the chunks of each path that a division reads,
  `None` for a file read whole. `NativeStore`, `ImgStoreCapture`,
  `ImgStoreFrameReader`, `open_frame_reader`, `read_frames_at`,
  `extract_candidate_features`, `extract_frames` and `get_video_metadata` take a
  `window`, and `open_multi_video_reader` and `read_entry_frames` a required
  `windows`. Frame 0 is the window's first frame, and a window on a plain video is
  refused. Every reader, tracker, `infer-*` op, `extract-frames`, `preprocess`,
  the crops, the renderer and `export-store` read a division's chunks alone.
- A division of a continuous group is placed at the `first_frame` its row
  records. A continuous group that holds division rows and other rows places
  none of its sequences, and a division of a group that `continuous_groups`
  does not list reads its window but is not placed.
- `export-store` exports a division's chunks alone, named by its uid, and links
  the division's row. `entry_stores` returns `EntryStore` records.
- `probe_store` reads a store once, and `window_probe` gives the facts, size and
  time and uid of the store or of a window. `reprobe-media` probes a divided
  store once, and its `content_digest_changed` and `video_uuid_changed` lists
  name a division row by its path and chunks (`rec [chunks 4-4]`).
- The dataset summary counts a divided store as one video.
- `load_media_index_frame` reads the text columns as text. `rewrite_index_paths`
  and `make_portable` read every index as text and write back each cell they do
  not rewrite as it was read, where a blank cell beside a number used to turn
  `0` into `0.0` and `false` became `False`.
- `refuse_unjoinable`, `refuse_unidentified_clips` and `current_join` take the
  entry's `windows`, and the command in a refusal names the entry by its first
  row's path and chunks.
- Undivided rows keep their keys, compositions, uuids and run ids. Golden corpora
  do not change.

### The division of a store recording, planned from its chunks

**`core/media/store_division.py`.** `plan_division` divides a recording's stores
into sequences of whole chunks under a `DivisionRule` (frames a multiple of the
`chunksize`, the gap threshold, and whether a recording is one store or one
camera). It returns the divisions with their first frame on the recording axis,
UTC token and `imgstore-division/1` uid, the trailing sequence held back while
its store records, and the divisions and stores it refuses, each with a reason.
A chunk without an index refuses its division unless it is the trailing chunk of
a store still recording, and the rate check compares the recording's slowest and
fastest stores, whatever order they are given in. `read_store_clock`
(`core/media/imgstore_io.py`) reads the clock that names them, from
`created_utc`, the frame times, the extra data's `recording_start` or the
directory name. `NativeStore.chunk_table()` lists every chunk with its index
facts, a chunk without an index included. No code calls the planner yet.
Indexes, manifests, run ids, compositions and frame reads do not change.

- `validate_entry_name` moves from `mosaic.core.helpers` to `mosaic.core.entry`.

### An imgstore export at the store's frame rate, a probe of a store, and measured store facts

**`export-store` 0.2 to 0.3.** A store whose chunks are H.264 was copied at the
rate its chunk files declare. Motif declares 25 fps on every chunk. A store
recorded at 20 fps therefore exported at 25 fps, and a tool reading the export
timed every frame 20 percent early. The copy is now stamped at the store's rate,
measured from its frame times, on a time base of at least 20,000 ticks per second
and 1000 ticks or more to a frame, which states the rate to within 2.5e-5 of
itself. A store below one frame per second is copied at its rate too. A copy is
refused when its measured rate differs from the store's by more than the store
tolerance, when it presents two frames at one timestamp, or when two neighboring
frames are more than 1.5 frame periods apart. The encode of a store without H.264
chunks is unchanged.

- Export file names (`media/transcode/<video_uuid>.<recipe>.analysis.mp4`) and the
  `export-store` run id move with the version, so `export-store` copies every store
  again. Run `mosaic prune-media` to remove the old exports.
- A tracker or `infer-*` op refuses a linked export whose rate differs from the
  store's, and names `mosaic run --kind export-store ... --overwrite`
  (`StoreExportStaleError`, a `StoreExportMissingError`). A planner answers it
  with the store's `export-store` run.
- Tracks converted from a tool run over an old 25 fps export are timed at that
  rate, and the run should be repeated.
- A store whose first chunk header does not read is encoded instead of refused, and
  `stream_copy.stream_codec` is replaced by the tolerant `header_codec`.
- `stream_copy.restamp_expression` takes the copy's rate as `out_fps` in place of
  a time base, and `stream_copy.copy_time_base` replaces `TICKS_PER_FRAME`.
- Feature and tracker run ids, the ids of every other op, compositions and media
  uuids do not move.

**`mosaic media probe` on a store.** Given an imgstore directory or its
`metadata.yaml`, `probe` prints the store's facts and the verdict that the media index
records for it, and adds `store`: the store's identity fields (its uuid and the Motif
fields), the declared `chunksize`, the number of indexed chunks and the codec in the
header of the first chunk. Any other path prints what mosaic-media's `probe` prints.
`mosaic media` is now mosaic's own app, which mounts mosaic-media's `compare` and
`transcode`. `imgstore_facts` returns the `MediaFacts` that `imgstore_probe` writes
to a store's row, and the store verdict is the public `STORE_VERDICT`. No identifier
moves.

**Store facts measured from the store.** A store's facts stated its `format` as its
codec, a constant frame rate, and a timestamp gap of one period, and its row recorded
the size and time of the store's directory. The facts now state the codec in the
header of the first chunk of a video store (`h264` for a Motif store), and the
`format` of an image store (`npy`, `png`). `constant_frame_rate`,
`max_timestamp_gap_frame_periods` and `max_instantaneous_fps` are measured from the
chunk indexes' frame times as `probe_media` measures a file's timestamps.
`size_bytes` sums `metadata.yaml`, the chunk videos, the chunk indexes and the
`NNNNNN.extra_data.json` files, skipping `._*` resource forks, and `mtime_iso` is the
newest of their times. `measure_store` and `store_stat` (`core/media/imgstore_io.py`)
take the measurements, `NativeStore.frame_times` returns the frame times, and
`store_facts` takes the three timing values as required arguments.

- The read gate (`verified_read_facts`) passes store facts for every target. Each
  video chunk is still gated at `"raw"` when `NativeStore` opens it. An in-process
  op that reads a store, such as `infer-localizer`, no longer refuses it for an
  analysis transcode.
- A store row's `codec`, `media_facts`, `size_bytes` and `mtime_iso` change at the
  next scan or `write_media_index`. `reprobe-media` leaves them on a store row whose
  identity is unchanged, and rewrites them when it patches the row for another reason,
  such as a new or changed store uuid or a stale facts cell.
- `video_uuid`, `fps`, `frame_count`, `duration`, `identity_scheme`, the stored store
  verdict, compositions and run ids do not move. A store is still probed on every
  write, without the probe cache.

### Neighbor maps over every neighbor, and body lengths as a unit

**`nn-delta-bins` 0.1 to 0.2.** The two-dimensional output gained an `occupancy`
metric: the count of neighbor positions per bin, unmirrored, with `value` the fraction
of the binned rows in it. Every `nn-delta-bins` run id moves with the version, and a
default run writes the new rows beside the `turn` and `speed` rows, which are
unchanged. `start_time` and `end_time` bin only the rows in `[start_time, end_time)`
of the `time` column, which the input must then carry. `focal_category_col` takes
`null`, which bins every row together with `center_category` null and requires no
category column.

**`neighbor-delta-response`** writes the response of `nn-delta-response` against every
neighbor rather than the nearest: one pair row per focal, neighbor and frame (`id1`,
`id2`, `perspective`), with `neighbor_dist` and `neighbor_rank`. `max_neighbor_rank=1`
reproduces the nearest-neighbor pairing. `time_shuffle` shifts each neighbor's
trajectory circularly by its own seeded offset, the chance-level control of a map.
`windowed_delta` in `nn_delta_response` lost its leading underscore, and the
nn-delta-response run id does not move.

**`body-length` and `scale-to-bl`.** `body-length` measures each individual's length
along a chain of keypoints, by index or name, or reads a length column a tracker
measured, and reports the per-individual median over the sequence. `scale-to-bl`
divides every length column `scale-to-cm` would scale by one length per sequence, the
median over individuals, from an explicit `length` or a referenced `body-length` run.
`BodyLengthResult` joins `mosaic.core.pipeline.types`.

### Frame predictions, scores, hold-outs and selections, mosaic-media 0.3.5 and the conda install line without an `av` pin

**A model predicts on extracted frames, the predictions are scored against annotations,
a hold-out stays out of training, and frames are selected from tracks.** Three ops are
new: `predict-frames` (0.1), `score-predictions` (0.1) and `select-frames` (0.1). The
dataset gains two roots, `frame_predictions/` (`predict-frames/` and
`score-predictions/`) and `selections/` (`select-frames/`), the pose-predictions file
format that `predict-frames` writes one per entry camera, and three inventory kinds,
`frame-predictions`, `prediction-score` and `frame-selection`. A manifest without the
two roots gets them in memory, and a read creates no directory. `AnnotationObject`
gains `origin` and `source_ref`, which default, so code that builds one is unaffected.
`resolve_keypoint_refs` moves from `mosaic.core.pose_columns` to the standard-library
leaf `mosaic.core.keypoint_refs`.

Ids that move:

- Every `prepare-training-data` id moves (0.2 to 0.3), so each "Train again" builds a
  new preparation and retrains once. `train-sleap` (0.2 to 0.3) and `convert-points`
  (0.2 to 0.3) move too. Stored training records keep their old ids, which stay
  resolvable.
- The ids of `train-pose`, `train-points`, `train-litpose` and `train-localizer` move
  on the next training, because their data is a new preparation or, for
  `train-localizer`, a dataset reconverted under the hash split. Their versions do not
  change.
- `extract-frames`, `infer-pose`, `infer-points` and `trajectory-smooth` keep their ids
  under this change. An `extract-frames` run without `exclude` is named as before.

What changed in the data:

- The train, validation and test split is a hash of the split unit, not a shuffle. The
  first preparation under it does not reproduce the old shuffle, so a fine-tune from a
  model trained before can see some of its old training frames in validation once.
  Every split through `split_filenames` changes the same way, with no op identity
  moving: `prepare_yolo_dataset` and the converters `coco_*`, `cvat_localizer`,
  `cvat_points` and the Lightning Pose converter.
- A prepared frame is named by its entry and camera, with its group, so frames of two
  groups or two cameras that share a sequence name no longer collide.
- `sequence_groups` keys are `<origin_uuid>:<group>:<sequence>`, each part
  percent-encoded, or a bare sequence name. A key in the old
  `<origin_uuid>:<sequence>` spelling, and any key that matches no sequence, is refused
  with a message naming the spelling, where an unknown key was ignored before.
- `holdout` names annotation sets that stay out of training. Every frame of a set that
  shares a split unit with a held-out frame leaves training and validation, and the
  model's provenance records the held-out sets.
- With target `sleap` and a test share above 0, the `test` frames go to neither `.slp`
  file, where SLEAP trained on every frame before. About the test share of the annotated
  frames leaves SLEAP training. Use a test share of 0 for `sleap` when a hold-out
  serves evaluation. `prepare-training-data` writes a validation file beside the
  training file, and refuses a split in which SLEAP would have an empty one.
- `train-sleap` fine-tunes from `base_model` in place of resuming, and a validation
  file beside the labels is used in place of `validation_fraction`.
- An `extract-frames` run that fails a camera ends `partial`, or raises
  `AllEntriesFailed` when every attempted entry is lost, and reports `entries_written`.
  A failed extraction that read as finished before reads as `partial` or `failed` now. A
  failed camera leaves no partial frames, where its directory stayed before and the next
  run skipped it, so the next run extracts it again. `exclude` keeps frames out of a
  `uniform` or `kmeans` extraction, and a selection is extracted with method `list`.
- The prepare index gains the columns `held_out_sets`, `n_held_out` and
  `keypoint_schema`.

For mosaic-api: the new inventory kinds and roots above, the three new ops (lanes
`gpu-infer` for `predict-frames`, `feature-compute` for `score-predictions` and
`select-frames`), and `check_preparation`, which now also raises the hold-out, the
`sequence_groups` key and the small-set refusals a run raises, as `ValueError` as
before. The new fields to pin in `SERVER_OWNED` on upgrade, so the generated forms do
not offer them, are `extract-frames` `"exclude": None` and `"exclude_spacing": 0`, and
`prepare-training-data` `"holdout": ()`. Once `predict-frames` is exposed, its entry
pins `"precision": "fp32"`, as `infer-pose` and `infer-points` do. The test
`test_split_filenames_counts_the_training_and_validation_items` pins exact counts that
the hash split reproduces for its fixture only by coincidence (seed 7); it still passes
but no longer states the contract. A training wizard should default the test share to 0
for target `sleap`, or say that frames leave training.

**`mosaic prerequisites` prints the runs that an op needs before it reads its entries.**
A user chained `export-joined`, `export-store` and H.264 `preprocess` runs by hand, from
the command that each refused run printed. `plan_prerequisites(ds, kind, params=None, *,
entries=None)` in `mosaic.tracking` puts each entry through the checks of the op's run,
from the media index, the stores' metadata, the media variants' rows and recipes, and
file headers. It does not decode a frame or write a file. It returns a
`PrerequisitePlan` with the runs to make first, in dependency order, the op's `media`,
a refusal per unreadable entry, and the op's scope once the runs finish. One entry's
failure refuses that entry alone. No run id moves.

- The verb takes the `--kind`, `--params` and scope flags of `mosaic run` and opens the
  dataset read-only. It prints each run with its run id and its `mosaic run` command,
  each refused entry with its cause and reason, and the op's command with `media` set.
  It does not run them. `--json` prints one object with `kind`, `media`, `runs` (each
  with `kind`, `run_id`, `params`, `entries`, `after` and `command`), `refusals`,
  `entries`, `command`, `no_command` and `omitted`. `after` lists positions in `runs`,
  counted from 0.
- The op's command is withheld when every entry is refused, the scope is empty, or the
  media index is absent or empty, and `no_command` gives the cause. A run's scope names
  every camera of an entry. An unscoped plan that refuses one camera of a nameless entry
  therefore lists the labels of its other cameras under `omitted`, and the verb
  withholds the command when those labels are every entry left.
- It answers for `trex`, `sleap`, `litpose`, `ultralytics`, `infer-pose`,
  `infer-points`, `infer-localizer`, `extract-frames` and `preprocess`, and raises
  `ValueError` for any other kind. A tracker and an `infer-*` op are answered for each
  camera that their run reads, one per entry key. Their run keys each camera of a
  nameless entry by its first file's stem, in any scope. `preprocess` is answered for
  the one camera of each entry that it writes, and `extract-frames` for every camera.
  An unscoped plan answers `preprocess` for every camera of a nameless entry, each
  under its label. The run writes one of them.
- The plan does not probe a file, and a run's probe can still refuse an entry that the
  plan passes. An `entry-files` runner refuses a store without an export when a probe
  measures one of its chunks at another frame count than the store's index gives. SLEAP
  refuses a file that its decode probe does not decode.
- A missing join is an `export-joined` run, with `reencode` set for clips in two stream
  profiles. A missing store export is an `export-store` run, which exports every camera
  of the entry. An export that its run would refuse is the entry's refusal instead: a
  join of one camera of an entry with several (`multi_camera_join`), clips without frame
  counts or a store without a `video_uuid` (`needs_media_reprobe`), and a store export
  on a dataset without a `media_raw` root (`no_media_raw`).
- A tool handed a codec in its decoder's `never_reads`, less the codecs that
  `MOSAIC_ALLOW_TOOL_CODECS` names, reads the step-less H.264 variant
  `{"steps": [], "codec": "h264"}` when the variant's run writes at least one camera in
  the codec and fits its entry, or a camera in the codec has a current file of the
  variant. `media` then names the variant for every entry, and an entry that it does
  not fit is refused. Otherwise each camera in the codec is refused. Today that codec
  is AV1 under `litpose`.
- An op that names a variant in `media` needs a `preprocess` run of the variant's
  recorded recipe over each entry whose file is missing or out of date, after the run of
  a chained variant's upstream. A variant without a recipe that makes it is refused with
  `no_variant_recipe`, and a variant in a codec of the tool's `never_reads` with
  `undecodable_codec`. The run writes one camera of each entry, and a tool reads every
  camera of a nameless entry. Each other camera of a nameless entry without a current
  file of the variant is refused with `multi_camera_variant`. Its reason says to index
  the entry's media under a sequence name, as does the reason of `multi_camera_join` for
  a camera of a nameless entry under a tracker or an `infer-*` op.
- For `extract-frames`, the plan refuses clips that cannot be read as one video. Its run
  fails such clips only in the worker, and the run's check before the work is
  unchanged.
- `required_media_ops`, `MediaRequirement`, `MediaRequirementCause` and `MediaOpKind`
  are removed from `mosaic.tracking.common.tool_input`. mosaic-api imports the first two
  in `inferences/prerequisites.py` and its tests, and its contract test reads all four.
  A `MediaRequirement`'s `op` and `reencode` are a `PrerequisiteRun`'s `kind` and
  `params.reencode`. The causes `no_join` and `superseded_join` are a planned
  `export-joined` run, and `store_export` a planned `export-store` run.
  `several_joins`, `unidentified_clips` and `unjoinable` remain refusal causes. The
  `MediaProbeError` that the old function raised for the whole call is the entry's
  refusal, `needs_analysis_transcode` or `unresolved_media`. Without a media index the
  old function raised `FileNotFoundError` for the whole call, and it left out an entry
  of `entries` that is not indexed. Each entry of `entries` without indexed media is
  now a `no_media` refusal. An unscoped plan without a media index is empty.
  `missing_joins` is unchanged.
- `export_run_id` in `mosaic.core.pipeline.store_export` takes `StoreExportParams`,
  where it took their recipe hash. The run id is unchanged.
- `SCOPE_FLAGS_REMEDY` and `refuse_scope_in_params` move from `mosaic.cli.run` to
  `mosaic.cli._io`, and the first is renamed `RUN_SCOPE_FLAGS_REMEDY`, since
  `mosaic.cli.pipeline` declares another `SCOPE_FLAGS_REMEDY`.
- `mosaic_run_command` builds the `mosaic run` command that four refusals print: the
  join of clips, the export of a store, the media variant of an entry whose stores
  cannot be joined, and the run of a media variant that lacks an entry's current file.
  The first three quote an entry with `shlex.quote`, only where a shell needs it:
  `--entries ":sess"` is now `--entries :sess`, and `--entries "day 1:t"` is now
  `--entries 'day 1:t'`. Their params and the fourth command read as before.
- A run finds the export of a nameless entry's store. It looked the store's index row up
  by the entry's label, the stem of its first file. The index records the entry under an
  empty key, and the lookup raised `FileNotFoundError`. The run now finds the row by the
  store's file (`Dataset.media_rows_of`). A dataset reads the index for such lookups
  again only when the index, the media root or the path map changes. A plan refused
  such an entry with `unresolved_media`. It now plans an `export-store` run scoped by
  `("", "")` until the export is built. For `litpose`, which does not read the export's
  AV1, it plans the `preprocess` run of the H.264 variant, scoped the same way.
- A refusal's command names a nameless entry by its indexed key, `--entries :`, which
  `mosaic run` resolves. It named the entry's label, which `mosaic run` does not
  resolve. The refusals are those of a missing join, a missing store export, unjoinable
  stores, a missing or out-of-date variant file, and a variant in a codec that the tool
  does not decode.
- `refuse_unjoinable` takes the dataset first. `refuse_unidentified_clips` takes the
  dataset first and the clips' paths before their facts, and `current_join` takes the
  paths before the facts. The `variant` of `refuse_undecodable_codec` and
  `entry_runner_sources` is the variant's `VariantSource`. It was the variant's run id.
  `UnresolvedEntry` gains `run_entry`, the entry's indexed key.
  `unreadable_variant_refusal` reads the entries of `unresolved` as indexed keys, and
  lists the keys in `lost`.
- `preprocess` fails the later of two entries that share an entry key, in the order of
  the media index, with a message naming the entry that it writes. Like a tracker, it
  checks every camera of the scoped entries for a shared key. A camera of a nameless
  entry is keyed by its first file's stem. Both a nameless entry and an entry indexed
  under the key of the nameless entry's first camera were encoded into one file, and the
  later encode replaced the earlier. An entry indexed under the key of another camera of
  the nameless entry was encoded, and is now refused. Of two named entries, such as
  `(a, b__c)` and `(a__b, c)`, the later failed with `no media is indexed for it`. An
  entry without indexed media now fails with `the media index does not list it`.
- New API: `plan_prerequisites`, `PrerequisitePlan`, `PrerequisiteRun`, `EntryRefusal`,
  `PrerequisiteKind`, `RefusalCause` and `indexed_entries` in `mosaic.tracking`, from
  the module `mosaic.tracking.prerequisites`; `Dataset.routes_derivatives`,
  `Dataset.media_rows_of`, `Dataset.read_media_rows`, `Dataset.indexed_entries_of`,
  `Dataset.indexed_entry` and `MediaRows` in `mosaic.core.dataset`; the module
  `mosaic.core.pipeline.index_stamp`, with `IndexStamp`, which moves there from the
  inventory; `media_row_entry` in `mosaic.core.media.facts_columns`; `run_entries` in
  `mosaic.tracking.common.scope`; `resolve_entry_media`, `consumed_cameras`,
  `first_cameras`, `ResolvedEntryMedia` and `ConsumedMedia` in
  `mosaic.core.pipeline.consumed_camera`; `preprocess_entry_failures` in
  `mosaic.core.pipeline.preprocess`; `joined_run_id`, `join_codec` and
  `join_frame_total` in `mosaic.core.pipeline.joined_export`; `entry_stores`,
  `unnamed_stores` and `export_codec` in `mosaic.core.pipeline.store_export`; the module
  `mosaic.core.pipeline.run_commands`, with `mosaic_run_command`; `codecs_never_read`,
  `handed_codecs` and `refuse_unreadable_entry` in `mosaic.tracking.common.tool_input`;
  `listed_frames` and `listed_entries` in
  `mosaic.tracking.frame_extraction.dataset_runs`; the module
  `mosaic.cli.prerequisites`, with `prerequisites_command` and `NoCommandCause`; and
  `refuse_scope_named_twice`, `command_line_params`, `command_line_scope`,
  `RunKindOption`, `RunParamsOption`, `RunGroupsOption`, `RunSequencesOption`,
  `RunEntriesOption` and `RunScopeOption` in `mosaic.cli._io`.
  `refuse_unreadable_entry` and `listed_entries` were private.

**`keypoint-kinematics` measures the speed and acceleration of every keypoint.**
`speed-angvel` measures the body center alone. The new feature fits a Savitzky-Golay
derivative to each keypoint of each individual and writes `speed__<kp>` and
`accel__<kp>`, the distance between any pairs of keypoints you name (`dist__<a>__<b>`),
and optionally every measure divided by a body segment's length. It adds a registered
feature (52), and no existing run id moves.

- A table with `poseZ*` columns is measured in 3D and also writes `vz__<kp>`, the
  velocity along +Z. A table without them is measured on `poseX*`/`poseY*`.
- A keypoint is named by its position in the table's keypoint order, or by a name from
  `keypoint_names`. `core.pose_columns.pose_column_triplets` lists a table's
  `(poseX, poseY, poseZ)` columns as `pose_column_pairs` lists the pairs.

**`label-statistics` summarizes a label sequence per individual.** It reads ground-truth
labels (`GroundTruthLabelsSource`) or a categorical column of a feature's output
(`ResultColumn`), such as `arhmm`'s `syllable`, and writes one row per
`(group, sequence, id)`: usage, bout counts and durations, rates per minute,
transition probabilities and two entropies per state. It adds a registered feature
(51), and no existing run id moves.

- `GroundTruthLabelsSource.kind` accepts any label kind and not only `behavior`, so the
  labels of any `labels/<kind>/` index resolve the same way. The default is still
  `behavior`, and a recipe that names no kind keeps its run id.
- A label file may carry segments beside its per-frame arrays: `seg_start_frame`,
  `seg_end_frame` (one past the end), `seg_label` and optional `seg_individual`
  (`mosaic.core.label_intervals`). `label-statistics` reads them as bouts that may
  overlap or nest, where the per-frame arrays merge them. Seconds become frames by the
  midpoint rule (`seconds_to_frames`), so back-to-back segments share a boundary.
- A frame that no event, segment or value labels counts toward `n_frames` and nothing
  else. Name the background label in `ignore` to leave it out of every statistic, or in
  `states` to count it.

**The overlay and the crop features refuse every table in centimeters.** `overlay`,
`egocentric-crop` and `interaction-crop-pipeline` placed `X`/`Y`, or the keypoints, on
video as pixels. Their check refused only a `trex_v1` table, and only when the table had
no keypoints or `center_mode` was `xy`. A `trex_v1` table with keypoints, and every
`mosaic_cm_v1` table, was drawn and cropped at centimeter coordinates without an error.

- The check runs for every table and every `center_mode`, and refuses a table recorded
  as `trex_v1` or `mosaic_cm_v1`. A notebook that cropped such a table now raises.
  `mosaic upgrade-tracks` converts a `trex_v1` table to pixels. A `mosaic_cm_v1` table
  records no pixel factor and cannot be drawn.
- A `TrackSchema` declares an optional `space`, `image_px` or `plane_cm`, inherited
  through `extends`. A schema without one, or one this process never registered, is
  drawn as pixels with a warning. A blank recorded schema is still read as `trex_v1`.
- The check judges the table the caller holds: the schema in `ResolvedScope.tracks_schemas`
  for a crop, or the index row of the variant `tracks_run_id` names for the overlay,
  instead of the first row of the entry.
- No run id or tracks variant moves. `tracks_schemas` is never hashed.

**An agent creates a dataset, declares and scans its sources and sets its tags through
the MCP.** Every demo dataset was built by hand with `init`, `sources add` and `scan`, and
a dataset that was scanned and not converted read as empty.

- New MCP tool `manage_dataset` (the sixteenth; the shared-tool cap is now 16) with an
  `action`: `create`, `add_source`, `remove_source`, `scan`, `set_tags`. The server's
  configuration gains `dataset_roots` and `source_roots`: a dataset is created only
  inside the first and a source declared only inside the second, each path resolved
  through symbolic links and `..`, and a source's patterns and files may not be
  absolute or hold `..`. Two creates of one path make one dataset. Without them both
  actions are refused
  (`roots_not_configured`). The datasets below a dataset root are served, and one
  created while the server runs is served without a restart. No action writes
  `splits`, and a managed dataset is refused.
- New confirmation conditions `create_dataset` and `add_source` (which also covers
  removing a source). `mosaic agent confirm-hook --approve` takes them.
- `DatasetSummary` gains `next_steps` (default empty), which `mosaic describe` prints and
  `describe_dataset` returns: a tracks source to declare, sources to scan, raw files to
  convert with a `convert-tracks` or `convert-labels` step. A plan over a dataset with no
  converted tracks and no converting step cautions that it covers no entry and says to
  convert first, where it said "covers all 0 entries".
- `Dataset.declare_scan_source`, `undeclare_scan_source` and `update_tags` write the
  manifest under its lock. `mosaic.core.source_fields.scan_source_from_fields` builds a
  source for `mosaic sources add` and the tool alike, so `sources add` now refuses a flag
  of another kind of source (`--patterns` on media, `--layout` on tracks), which it
  ignored.

**`mosaic agent serve --http` serves the MCP tools to one user over the network.** A
client on a laptop, such as one whose sandbox allows no SSH, could not reach data and GPUs
on a server, because the server spoke stdio only.

- `--http HOST:PORT` serves streamable HTTP at `/mcp`, with stateful sessions. It needs
  `--token-file`, a mode-0600 file holding a bearer token of at least 32 characters, on
  any address, loopback included. `--allowed-host` names the hosts clients use, which the
  DNS rebinding check accepts; `--tls-cert` and `--tls-key` serve HTTPS. The other new
  options apply with `--http` only.
- A client that supports elicitation is asked to confirm during the call, as over
  stdio. A client that cannot is refused with the new reason `confirmation_unavailable`
  where it would have needed `confirm: true` from its model, unless the server runs with
  `--allow-model-confirm`. Over stdio nothing changes.
- The request state of a confirmation is keyed with a secret of the server process, and
  an answer is read only from a client that can be asked, so a client cannot write the
  user's answer itself. A question asked before a server restart is asked again.
- On a loopback address the DNS rebinding check accepts the address itself and the
  loopback names. The bearer scheme is read in any case.
- `mosaic.agent.mcp.server.serve_http` is the function behind it, and
  `bind_server(..., model_confirm=False)` the binding it uses.

**A recipe writes a repeated step once, is patched in place and is named by digest.** The
CalMS21 Task 3 recipe had 71 steps, an agent sent all 24 KB of it on every call, and agents
wrote scripts to generate recipes, because seeds, behaviors and folds multiply steps. No run
id or recipe digest moves.

- A step, or an item of a step's `inputs`, may carry `repeat`, a mapping of names to lists
  of values, such as `{"id": "xgb_s{seed}", "repeat": {"seed": [1, 2, 3]}, ...}`. It stands
  for one copy per value (the cartesian product for several names), with `{seed}` replaced
  in its strings; a string that is `"{seed}"` alone takes the value with its type. A step's
  id names each of its names and stays text. `repeat` is read nowhere else, so a param of
  that name is left as written, and a recipe expands to at most 10,000 steps and inputs. A recipe is expanded when it is parsed, so the saved file,
  the digest and every run id are those of the steps written out, and `schema_version`
  stays 1: an older mosaic reads a saved recipe. A fault inside a repeated step is
  reported at the expanded step's id, and a `repeat` that cannot expand at the step that
  declared it.
- New MCP tool `patch_recipe` (the fifteenth) applies `add_step`, `remove_step`,
  `set_param` (a dotted path into `params`; without `value` the param is removed) and
  `replace_step` edits to a recipe, saves the result in the dataset under its digest, and
  returns the digest, the expanded step count and the validation report. It saves a
  recipe that parses even when it has problems, changes no data and asks no confirmation.
  A recipe that a step still reads cannot be removed. Step scopes stay on the request, so
  no edit sets one.
- `validate_recipe`, `suggest_steps`, `plan_recipe` and `submit_pipeline` take a saved
  recipe as `{"digest": "<digest>"}` or `{"saved": "<name>"}` in place of the document,
  and the first two take an optional `dataset` for it. A name that several saved recipes
  share, as versions of one recipe do, is refused with their digests (`not_found`
  `recipe_not_saved`, `invalid` `recipe_name_ambiguous`).
- `entries` and `step_entries` take the scope that `--step-scope` takes,
  `{"entries": [...]}` or `{"groups": [...], "sequences": [...]}`, beside the bare list of
  pairs. A step scope that selects nothing now says that the request's `entries` must
  cover it. `mosaic.agent.mcp.spec.GroupSelector` is now `ScopeSelector`.
- The graph package exports `expand_repeats`, `patch_recipe` with its edit models, and
  `resolve_saved_recipe` with `recipe_reference` and `find_saved_recipe`.

**Block cross-validation, `tune-threshold` and a declared temporal reach.** A dataset with
one training sequence had no cross-validated score, and a decision threshold was chosen by
hand.

- `xgboost` and `sequence-classifier` take `cv_unit` (`sequence`, the default, or `block`),
  `cv_blocks_per_sequence` and `cv_gap_frames`. With `block` a fold holds out contiguous
  blocks of frames, `cv_folds.parquet` has one row per block with `start` and `stop`, and the
  model of a fold trains without its blocks and the gap around them. The new params leave
  the run id of an existing run unchanged while they hold their defaults. `lightning-action`
  has no `cv_folds`, and so no `cv_unit`, yet.
- `extract-labeled-templates` moves 0.6 to 0.7: the templates gain a `frame` column and the
  provenance gains `labeled_start` and `labeled_stop`. **Its run id moves, and so does the
  run id of every `xgboost` and `sequence-classifier` run built on an older templates run,
  `cv_unit: sequence` ones included.** Run the templates again. `xgboost` with `cv_unit:
  block` refuses templates from an older run.
- New `tune-threshold` (0.1) chooses the per-class thresholds of a classifier fitted with
  `cv_folds` on its out-of-fold probabilities, and reports a plain and a nested estimate. It
  warns, in the report and the log, of a threshold at the edge of its grid. It hashes no
  scope. Only `probability-ensemble` takes `decision_threshold: {"step": "<tune>"}`; the
  classifiers keep a number or a mapping, and the ensemble refuses a tuned run whose input
  is not what it blends. The default class of a tuned rule has
  threshold 1.0 and a class left out of `classes` has 0, which the description of
  `decision_threshold` now says.
- A feature may declare `temporal_reach`, the frames on each side that one row depends on.
  The catalog reports it. A plan refuses a block-cross-validated classifier whose
  `cv_gap_frames` is below the reach declared above it, and cautions when a step above does
  not declare one, unless a positive gap covers the reach that is known. The check runs for
  a recipe whose upstream has not run yet. The classifier's own reach is not counted.
- `probability-ensemble` compares the `start` and `stop` of block folds beside `group`,
  `sequence` and `fold` when it checks its members' fold tables.
- Review fixes. `pair-wavelet` declares its reach as unknown, since the frame rate may come
  from the data's `fps` column. The description of `cv_blocks_per_sequence` says that the
  blocks of all sequences are dealt together, so a fold holds a near-equal count of blocks
  and not one of each sequence. `xgboost` given a `model` that did not resolve says so,
  where it read "No templates loaded". `probability-ensemble` and `tune-threshold` say that
  their first run must be asked for over a scope that holds their input's training entries,
  where they pointed to a `model` param they do not have.

**A fit is scope-free where the training entries are fixed, evaluations pool, and
`mosaic pipeline verify` checks a result.** Widening a classifier from the training
groups to train plus test fitted it again, about five minutes per seed, although the
templates run had already named what it trains on. Run ids move, as below.

- `sequence-classifier` moves from 0.1 to 0.2, `lightning-action` from 0.5 to 0.6, and
  `probability-ensemble` from 0.1 to 0.2. Their run ids no longer hash the request scope
  (`probability-ensemble` only with `weights: fit`), so a wider request is the same run:
  it applies the stored fit to the new entries and fits nothing again. A run stored under
  an older version is not found by the new one (the version segment moved), and fits
  again. The first request must hold the training entries and is refused otherwise.
  A fit does not move when a training entry is converted again: that entry's output is
  computed again with the stored model, and a parameter is what fits again. `--overwrite`
  recomputes entries and loads the stored fit. The entries below say what held through
  the earlier versions.
- `probability-ensemble` with `uniform` or listed weights no longer reads its members'
  `cv_folds.parquet`, so members of which some were cross-validated and some applied
  from a stored model are averaged, and the blend then writes no fold table. `weights:
  fit` still refuses them. A `model` that did not resolve is now named in the refusal of
  `sequence-classifier` and `lightning-action`, where it read "No templates loaded".
- `arhmm`, `kpms`, `vame`, `global-identity-model`, `global-identity-embedding` and
  `global-identity-dinov2-temporal` hash no scope when given a `model`, which applies it
  to each entry alone. Their versions did not move, because a fit's run id is unchanged,
  but the id of a run given a `model` is new, so such a run stored before is applied
  again under the new id. The fit that produced the model is untouched. A `model` that
  does not resolve to a stored file is refused, where `arhmm` fitted a new model in its
  place and stored it under the missing model's id. `extract-templates`,
  `extract-labeled-templates`, `fit-label-map` and `pair-posedistance-pca` without a
  `model` still hash their scope: scope each to the training groups once.
- `evaluate-labels` takes several inputs over disjoint entries and scores them as one
  stack, with the pooled counts of a single run over all of them. The plan refuses inputs
  asked for the same entry, where the run refused it only after its inputs had run.
- `mosaic pipeline verify` fits each fitting step of a finished recipe again in a scratch
  directory and compares it with the stored run, then scores again on the new
  predictions. It exits 1 on a difference, and when nothing was compared. A network is
  held to `--atol` and every other feature to equality. The dataset is opened read-only.
- `pipeline verify` reports `differences found` only when a step differs, and otherwise says
  how many steps have no complete run or raised. A booster that would not serialize is
  reported unchecked and is not counted as compared.

**A dataset can name its held-out groups, and a plan refuses to fit on them.** An agent
run on CalMS21 could widen a fitting step over the test group and score a model that had
seen it, and nothing said so. The manifest gains `splits`, and the planner and a new
verb act on it. No run id, version or parameter moves, and the manifest version stays 3.

- `splits` maps a named group to `train`, `test` or `sealed`. It is a top-level key, so
  an older mosaic keeps it through a save and does not enforce it. `mosaic splits
  list|set|remove` and `Dataset.set_splits` and `remove_splits` write it, and
  `mosaic describe` and the dataset summary report it. No agent tool writes it.
- Every `global` or `scope_dependent` feature declares `fits`, whether it learns from
  its inputs. `describe_step_types` and `mosaic pipeline catalog` report it. It is not
  hashed. `evaluate-labels` is `scope_dependent` and declares `fits = False`.
- `plan_pipeline` refuses a step that is `scope_dependent` and `fits` when its target
  holds a `test` or `sealed` group, with or without a step scope. `submit_pipeline`
  refuses the same recipe. A step that applies a fitted model is not refused. A plan
  over the whole dataset names the groups it covers with their roles, and a plan that
  waits on a conversion cautions each unscoped fit, which is refused when it runs.
- `plan_recipe` and `mosaic pipeline plan` take `assume_added` (`--assume-added`), and
  note in the plan's cautions which steps would fit again and which would only re-score
  if those groups joined the dataset.
- `mosaic pipeline score` scores a finished recipe on held-out data on a copy of the
  dataset. It compares the run id of every step before and after the data joins, exits 1
  with `RUN IDS CHANGED` when one that fits moved, and otherwise runs the recipe with one
  `evaluate-labels` step per answer and writes `test_scores.json` and `test_scores.txt`.
  The dataset is opened read-only.
- `submit_pipeline` asks for confirmation (`score_sealed`) when an `evaluate-labels`
  step reads a sealed group. Its hook declines it by default. It fires on the sealed
  group's tracks, whether or not its labels are in the dataset, and it backs up, and
  does not replace, keeping the labels outside it.
- Review fixes. On a graph that converts first, a step scope or request scope that names
  a held-out group is a problem at plan time, a step planned under an unresolved fitting
  step is cautioned, and a step bound to a run is not. `assume_added` counts a step scope
  that names entries of the assumed group. `plan_recipe` through `mosaic agent serve` reads
  the roles at each call, so roles set after the server started apply. The gap check reads
  `cv_gap_frames` as the params validate it, so `"11"` counts as 11.
- Review fixes to `mosaic pipeline score`. It refuses a `--heldout` name that is neither a
  path nor a group of role `test` or `sealed` before it copies the study. `--reuse` takes
  only a directory that a finished copy of this study left, which holds a
  `scoring/copy-complete` marker with the study's uuid. `--expect-plan` is compared under
  `--dry-run` as well. A reused directory that holds the plan of another recipe says so.
  A mistyped `--answers` path is reported as a missing file. `mosaic splits set` warns of
  a group with no indexed entry and echoes each group once.

**Each sequence of a continuous group reads its own media.** A sequence of a group
declared in `continuous_groups` resolved to every media row of the group. A join, a
transcode, a store export, playback and the crops each read the whole recording once
for each of its sequences. A sequence now resolves to the rows of its entry, and
`ResolvedMedia.first_frame` is its first frame on the recording's frame axis: the summed
media frames of the group's sequences before it, in a natural sort on their names. No
run id changes. No known dataset declares `continuous_groups`.

- Playback, `overlay`, `egocentric-crop` and `interaction-crop` find a tracks frame at
  media frame `frame - first_frame`, and refuse a frame outside the sequence with
  `FrameOutsideSequenceError`. A window that starts before the sequence draws from its
  first frame. Outside a continuous group the crops stop at the end of the file, as
  before. Playback now refuses a start past an entry's last frame, which wrote an
  empty video.
- A tracker or `infer-*` run on such a sequence reads the sequence's media and numbers
  its table from `first_frame`. `tracks/index.csv` gains a `first_frame` column, the
  first frame that a tracker or inference table was numbered from. It is blank for a
  conversion. A row that records a media composition and has a blank cell reads as
  numbered from 0.
- Media drift reports a tracker or inference table whose sequence now starts at
  another frame, as when a sequence before it changes length, and the next tracker
  run publishes it again from the tool output without running the tool. A table made
  from the whole group's media therefore reads as stale for every sequence after the
  first. Its `frames_read` also differs from the sequence's media frames, and the next
  run recomputes it. A table numbered past frame 0 also reads as stale once its group
  is no longer declared continuous.
- A feature of a tracker or inference table numbered past frame 0 records that first
  frame with the table's composition. A table published again at a moved first frame
  then recomputes its features instead of serving them from the cache.
- `ResolvedMedia.first_frame` raises when a sequence before it lacks media, has a clip
  of unknown frame count or has clips at a frame rate outside the store tolerance. It
  also raises when a tracks variant numbers the group's sequences in another order
  than their names. The sequence still resolves, and `export-joined`, `preprocess` and
  a store export read it. Playback and the crops refuse it. A tracker or `infer-*` run
  records it as a failed entry, runs the other entries and reports `partial`. A
  sequence that lacks media rows fails with a message naming its divided recording.
- Extract-frames indices and annotation frame indices count from 0 in each sequence's
  own media.
- `mosaic describe` counts frame rates within the store tolerance as one rate, listed
  at the lowest of them. Stores of one camera that measure 20.0000797 and 20.0001013
  fps share a row.

**`overlap_frames` reads neighbors only inside a continuous group.** A run with
`overlap_frames > 0` refused every entry outside a group declared in
`continuous_groups`. One overlapped step could not run over a dataset with undivided
sequences. Such an entry now has no neighbors and reads only its own frames, and the
run prints one note to stderr with their count. No run id changes.

- A continuous group keeps every check: each of its entries and their neighbors must
  record a frame extent, and the extents must be disjoint and increasing.
- An entry outside a continuous group writes the rows an `overlap_frames=0` run writes,
  under the overlapped run's own run id.
- Each entry of an overlapped run records the neighbors it read, by entry key and
  tracks composition, in a new trailing `consumed_neighbors` column of the feature
  index. Declaring a group, adding a sequence to one or converting a neighbor again
  recomputes the entries whose neighbors changed, under the same run id, where the
  cache served them before. An entry recorded before the column recomputes once. The
  cell is empty at `overlap_frames=0`. No run id changes.

**A feature run reads frame extents only for continuous groups, under the variant its
inputs read.** A run whose only input is another feature's output raised
"tracks/index.csv holds 2 variants" on a dataset where an entry has two labeled tracks
variants, even at `overlap_frames=0`, because every manifest read every entry's extent
without a pinned variant. The extents of a continuous group's members alone are read
now, each under the variant that a `tracks` input resolved or that the upstream run
recorded in its `params.json`. The run refuses only when such a member has two labeled
variants and neither `tracks_run_id` nor the upstream names one. No run id changes.

**One rule names an entry's recording, and a write refuses a key two entries share.**
An entry's recording is its continuous group, else the entry itself
(`mosaic.core.recording`, `Dataset.recording_of`, `Dataset.recordings`). No key, run id
or path changes.

- A write to the media, tracks_raw, tracks, labels or media-variant index, and a
  promoted correction, refuse a new entry whose key equals that of a different entry in
  that index or the media index, such as `("", "R__0900")` beside `("R", "0900")`.
  Entries already indexed keep resolving. A media or tracks_raw write that replaces
  every row of an entry may write the new entry under that entry's key, unless another
  of the media, tracks_raw, tracks and labels indexes still names the old entry. A
  dry-run promotion lists the collision in `blocked`, and `force` does not lift it.
- `Dataset.set_continuous_groups` refuses a name containing `__` or `:`, the name of an
  empty-group sequence, and a group with no entry in the media, tracks_raw, tracks or
  labels indexes. A manifest that already declares such a name still loads.
- The same index writes refuse a new empty-group sequence named like a declared
  continuous group, such as `("", "R20210219")` once `R20210219` is declared. The two
  recordings would share one name. A sequence indexed before the declaration keeps
  resolving.
- A media request in the empty group no longer matches the rows of a continuous group
  by their sequence name.

**`mosaic describe`, `mosaic sequences` and the MCP tools report recordings.** No key,
run id or path changes.

- `DatasetSummary.counts` gains `recordings` and `divided_recordings`, counted over the
  entries of the media index and the tracks index. `DatasetSummary.recordings` lists
  each recording with its `name` and `kind` (`divided` or `undivided`). A divided one
  also gives `n_sequences`, `first_sequence` and `last_sequence`, the entry tokens of
  its first and last sequences. The summary has no per-sequence rows, and
  `list_sequences` with `group` set to a divided recording's name lists its sequences
  a page at a time. `counts.sequences` and `continuous_groups` are unchanged, and
  `describe_dataset` returns the same fields.
- `mosaic describe` prints `sequences: N with a tracks table`, and
  `recordings: N in the media or tracks index (M divided: a, b)` in place of the
  `continuous_groups` line.
- `mosaic sequences` looks each label up under the entry's own group, where it used the
  `--group` value, or the empty group without one. `--json` gains `entries`, one
  `{group, sequence, recording, display_name}` per entry. `sequences` is unchanged.
  `labelled` has one row per entry, and lists a sequence name that two groups share
  twice. The plain output names each entry by its `group:sequence` token.
- `list_sequences` gives each row its `recording`.
- `mosaic sequences` lists every entry of the media and tracks indexes. A dataset
  holding only media lists its entries instead of exiting 1. `--json` entries gain
  `has_tracks`. The command still exits 1 when neither index names an entry.
- `list_sequences` lists an entry that has media and no tracks table, with `null`
  `tracks_variant`, `producer`, `std_format` and counts, unless `tracks_variant` is
  given. Those three `SequenceRow` fields are now nullable.
- A divided recording's `first_sequence` and `last_sequence` follow the order an
  overlapped run reads its sequences in: by the first frame of each tracks table, then
  by name. A recording with a member of two labeled tracks variants keeps the name
  order, since a summary chooses no variant.

**A converted tracks table with a repeated `(frame, id)` row fails its entry.**
`convert_all_tracks` and `convert_one_track` published such a table without a word, as
when one sequence's per-clip files, each numbered from frame 0, were merged. Each frame
number then named two moments. The conversion now refuses the table, names the entry,
the first repeated frame and its id, and reports the entry as failed, at each of the
three convert sites: a file of one sequence, a sequence of a multi-sequence file, and
the merge of a sequence's files. Nothing is written for it. Tracker publishes are
unchanged, and the inference bridge already refused a repeated pair. No run id changes.

**Tracks and labels have a recording frame axis.** A divided recording's tracks number
`frame` and `time` across the recording. `EntryAxis` and `EntryHints` gain
`first_frame`, a sequence's first frame on that axis, which `shift_to_recording_axis`
(`core/pipeline/placement.py`) adds to every frame column after every other mapping.
`time` gains `first_frame / fps` seconds, and TRex's `timestamp` the same offset in
microseconds. Converters and label conversion pass 0, and their outputs, keys, run ids
and paths are unchanged. Trackers and inference pass the sequence's first frame, which
is 0 outside a continuous group (see the first entry).

- Label conversion refuses dense labels, one label per position, for a sequence of a
  declared continuous group that starts past frame 0 of its recording
  (`ResolvedMedia.first_frame`), since their positions count from the sequence's first
  frame. It also refuses them for a sequence whose first frame is unknown, such as a
  later sequence without indexed media. The group's first sequence, the first in a
  natural sort of the names that the media and tracks indexes give, starts at frame 0,
  and its dense labels convert with or without media. The refusal comes before the
  first label file is written, and a refused conversion leaves the labels root and
  index as they were. Event labels (`individual_pair_v1`) convert as before.
- Renamed and new public names: `ProbedEntry.camera` is `camera_serial`.
  `recorded_tracks_composition` is `recorded_tracks_reads`, which returns
  `RecordedTracksReads`. `Dataset.list_entries` is new. The tracker bridges
  `_bridge_npz_to_tracks`, `_bridge_analysis_h5_to_tracks`, `_bridge_csv_to_tracks`
  and `_bridge_predictions_to_tracks` are public as `bridge_*` and take a required
  `recorded_first_frame`. `EntryJob.recorded_first_frame` is a new required field.

**A refused manifest setter leaves the dataset as it was.** `set_notes`,
`set_continuous_groups`, `define_tag`, `set_tag_value` and `add_library` held the new
manifest before checking it. After a refusal the next `save`, such as the one
`add_scan_source` makes, wrote the refused value, and the dataset then failed to open.
Each now checks the manifest it would make first. `set_continuous_groups` refuses an
empty or repeated name with a `ValueError` that names it, where the empty name raised a
pydantic error and a repeated name was reported as the group of no entry. No key, run id
or path changes.

**A media index write refuses imgstores it cannot group, and records each store's
`camera_serial`.** No key, run id, path or media composition changes.

- A scan of a synchronized recording whose stores have different base names warned and
  used the smallest name. It now refuses the recording. It also refuses a synchronized
  recording of two or more stores where one has no `camera_serial`, counting the
  stores an earlier scan indexed under its entry.
- A scan refuses stores of different recordings that derive one `(group, sequence)`,
  such as two cameras' stores both named by their start time. They joined one entry as
  two cameras. The scan also compares the stores that an earlier scan indexed under
  that entry. Scanning each camera's directory on its own is refused too. Each
  unsynchronized store counts as its own recording. Two stores of one camera that derive
  one entry, as a copy of a store does, are refused as well. An entry restored from an
  assignment is not compared.
- `write_media_index` refuses a scope holding unsynchronized stores of two or more
  distinct `camera_serial` values. The stores of one camera still join as clips.
- The media index gains a text column `camera_serial`, filled for an imgstore from its
  metadata and empty for a plain video. An index written before it reads the column as
  empty until the next scan or write. It enters no media composition.

**`infer-points` and `infer-localizer` number the detections of each frame in `id`.**
Both wrote each detection's number within its frame as `detection_id` and wrote no `id`,
and the inference bridge set `id` 0 on every row. Every detection of a table was then
one individual: `nearest-neighbor` reported `nn_id` 0, the detection's own id, and
`trajectory-smooth` smoothed all detections as one track. The bridge now renames
`detection_id` to `id`, the name that `infer-pose`'s runner already writes.

- `infer-points` (0.4 to 0.5) and `infer-localizer` (0.3 to 0.4) move their run ids and
  tracks variants. A table written under the older versions has `id` 0 on every row.
  Re-run it.
- The tracks table no longer contains `detection_id`. The predictions parquet beside
  each entry keeps it.
- The bridge no longer supplies an `id`. A table without one is refused as a failed
  entry, and nothing is published for it.
- The inference bridge refuses a table in which a `frame` and `id` pair repeats, as a
  failed entry, and publishes nothing for it. The trackers' bridge does not check this
  yet.
- The `id` of every `infer-*` op numbers the detections of one frame and names no
  animal across frames. A feature that follows `id` across frames needs a tracker's
  table.

**`infer-points` suppresses duplicate points as the model was trained to.** POLO drops
a lower-scoring point whose distance to a higher-scoring one, divided by its class
radius, is below `dor`. Two inputs of that step were wrong.

- `PointInferParams.dor` entered the run id and the tracks variant but never reached
  POLO, which suppressed at its own 0.3. It is now sent. Its default is unset, which
  predicts at the `dor` the checkpoint was trained with (0.8 for a `train-points` model
  at its defaults, 0.3 for one trained with POLO's defaults).
- POLO reads the radii from the dataset config that the checkpoint names, by its path on
  the training machine. Where that path is absent it suppressed every class at a radius
  of one pixel, so each animal could keep several points. The runner now sends the radii
  the checkpoint itself carries. On a bee-feeder clip, a checkpoint trained elsewhere
  went from 9.4 points per frame to 2.6, for two or three bees.

The change shares the 0.5 of the `id` change above, and tables written under 0.4 or
earlier should be re-run.

**`infer-pose` and `infer-points` pass every detection argument the predictor reads.**
Both called Ultralytics' `predict` with `device`, `conf` and `imgsz` alone, and left
`iou`, `max_det`, `agnostic_nms`, `augment` and half precision at whatever the installed
release defaults to. None of them entered the run id, so an environment built from a
refreshed lock could compute different predictions under an id already on disk. Both
ops now declare `max_det` (300), `agnostic_nms` (false) and `precision` (fp32), and
`infer-pose` also declares `iou` (0.7). The runner passes these, with `augment` false,
and spells precision `half` or `quantize` as the installed release takes it, as the
tracker does. The defaults are what the locked Ultralytics 8.4.121 and POLO `dc3c45b`
apply, so passing them changes no prediction in either locked environment.
`infer-points` takes no `iou`, because POLO's locate NMS reads none.

- `infer-pose` moves from 0.4 to 0.5, and `infer-points` takes the same 0.5 as the
  `id` and `dor` changes above. `iou`, `max_det` and `agnostic_nms` enter the run id, and
  `precision` does not, as for the tracker. Every run id and tracks variant of both
  ops changes, and an existing run is recomputed rather than reused.
  `infer-localizer` reads none of these arguments.
- The tracks variant of both ops records the probe's `ultralytics_version` under
  `observed`, beside the model, as the tracker's does.
- The `ultralytics` tracker declares the same four fields from one place
  (`tracking/common/detection_params.py`). Its identifiers do not move, and its `iou`
  description no longer mentions the tracker.

**The classifiers share their output, standardizer, fold and bundle code.** `xgboost` and
`lightning-action` each assembled their `prob_` columns and `predicted_label`, applied
the decision threshold, standardized, dealt cross-validation folds and wrote their bundle
by code of their own. They now use `feature_library/classifier_common.py`. No run id,
version, bundle key or parameter changes, and two behaviors are fixed.

- `lightning-action` writes its model bundle to a temporary file and renames it, as
  `xgboost` does. A kill during the write no longer leaves a truncated file at the path
  that `load_state` reads as a finished model.
- `lightning-action` raises `ValueError` for a templates run without
  `template_provenance.parquet`, where it raised `FileNotFoundError`. `xgboost` raises
  `ValueError` for the same condition.
- The prose of `lightning-action`'s `decision_threshold` and `default_class` is the text
  that `xgboost` declares, with the case of a frame in no series added to the second.
- `helpers.iter_series_positions` yields the row positions of each series, ordered by
  frame, and the apply of `lightning-action` uses it.

**`sequence-classifier` fits a neural network on runs of consecutive frames.** Small
sequence networks matched XGBoost on CalMS21 in agent runs that trained them outside
mosaic, and `lightning-action` did not (a unidirectional LSTM, a constant learning rate,
fixed windows). The step is new, so no run id moves.

- A `head` is a registered network: `tcn` (dilated convolutions), `gru` (bidirectional)
  and `mlp` are built in, `head_config` holds the options of the chosen head, and
  `register_head` adds a head of your own in the process that runs the step. A head
  registered in a notebook is invisible to the command line and to a queue worker.
- It trains on random crops of whole runs of consecutive labeled frames of each series
  (one per `id`, or per `(id1, id2, perspective)`), with AdamW under a one-cycle schedule
  and square-root class weights, and predicts a whole series in one pass. A series is cut
  at a gap in its frames. The defaults are those of the agent's scripts, and a test
  checks the loop against a copy of them. Frames are standardized by the training
  frames' statistics, stored with the model.
- `cv_folds` and `cv_seed` deal the folds as `xgboost` does, so two classifiers on one
  templates run share them, and fit one network without each fold. `cv_folds.parquet`
  counts labeled frames where `xgboost`'s counts sampled template rows. Through 0.1 the fit
  read its stream, so widening the scope from the training groups to train plus test
  was a new run that fitted again. 0.2 does not hash the scope (see above).
- `device` (`cpu` or `cuda`, default `cuda`) is part of the run id, because a GPU and a CPU
  need not give one model. `apply_device` and `n_threads` are not, and a fitted network
  applies on a CPU. A CPU fit repeats at one thread count. The torch version, the CUDA
  version and the GPU are recorded with the model.
- The step declares `resource_class` `gpu`, so it is offered to a `gpu-train` worker. It
  needs the `deep-learning` extra. A schedule needs `pct_start * steps` above 1.
- The shared module gains `balanced_class_weights`, `refuse_entries_outside_scope` and a
  `min_std` for the standardizer. `xgboost`, `lightning-action` and the ensemble use them
  with no change in behavior.

**`probability-ensemble` averages or blends the probabilities of classifier runs.** A
seed average, or a CV-chosen blend of different models, was a script over the parquet
output of the members. The step reads two or more runs that write `prob_<class>`
(`xgboost`, `lightning-action`, or another ensemble) and writes their weighted mean as a
classifier would, `prob_<class>` and `predicted_label`. It is new, so no run id moves.

- `weights` is `uniform`, a list with one weight per input, or `fit`. `fit` searches the
  simplex on a grid of `grid_step` for the weights that maximize the pooled macro F1 of the
  blend over `score_classes`, from the members' out-of-fold probabilities against `labels`.
  It takes the first maximum in the grid's order, refuses a grid of more than 20,000
  weight vectors, and refuses a member without a `cv_folds.parquet`, so an in-sample
  probability never chooses a weight. Only `fit` reads its stream. Through 0.1 a `fit` run
  held its scope in its run id; 0.2 does not. The report is `ensemble_report.json`.
- When every input writes `cv_folds.parquet` and the tables agree on `group`, `sequence`
  and `fold`, the step writes that table of its own, because an average of out-of-fold
  probabilities is still out-of-fold. With `weights: fit` it refuses inputs of which some
  have a table and some do not, and inputs whose folds differ. `uniform` and listed
  weights average such inputs and write no fold table. The count columns are not
  compared, since `xgboost` counts sampled template rows.

**`lightning-action` reads a pair table, and trains on frames in order.** It trained on
the class-sampled templates, which hold no frame order, and normalized each file by its
own statistics, so the temporal network that it fitted read neighbors that were not
neighbors. The held-out entries of the templates run trained too, and `apply` wrote an
entry's rows as one sequence, which interleaved the two perspectives of a pair table.
A pair-level run trained and then raised at its first entry.
Through 0.3 the package dropped the first feature and class column of every file, so
every real fit raised, and no model of that version exists to be lost. 0.5 trains and
predicts on each individual, or each `(id1, id2, perspective)` of a pair table, as a
sequence of its own, and the optimizer settings now reach the package: it read them at
the top level of its config, and `optimizer`, `learning_rate` and `weight_decay`
sat under `training`, so every fit used the package's weight decay of 0.1.

- `lightning-action` moves from 0.3 to 0.5, and every run id changes its version
  segment, with the runs that read one through `inputs` or fit their `model` from one. A
  0.4 model is refused with a message to fit again, because it stored no
  statistics.
- The step fits from its own inputs and, through 0.5, its scope was part of its run
  id (0.6 hashes none, see above). It trains on the runs of consecutive
  labeled frames of the entries that its `templates` run assigned to `train`, aligned to
  the new `labels` param, which `templates` now requires. A run with a `model` takes no
  `labels` and stays scope-free. The drawn sample is no longer read, only the entries it
  was drawn from. A train entry that has labels and is missing from the step's scope is
  refused.
- Frames are standardized by their mean and standard deviation over the training frames,
  which the model stores, and a missing value reads as the mean. `sequence_length` must
  exceed twice the context of the encoder, or the fit raises. A run shorter than
  `sequence_length` does not train.
- `apply` returns a row for every input row, in the input's order. No row falls to
  `default_class` for lying past the last whole window, which it did for up to
  `sequence_length - 1` rows of an entry. A series shorter than a window is predicted.
  It reads its prediction batches in the calling process, where the package started four
  worker processes for each series: two series of about 1,700 frames took 90 seconds to
  predict and now take under a second.
- The step declares `resource_class` `gpu`, so it is offered to a `gpu-train` worker
  whatever its `device`, and `device` defaults to `gpu`. The package trains on the CPU
  where there is no CUDA device.
- `refuse_pair_rows` leaves `mosaic.behavior.feature_library.helpers`, which has
  `train_entries_of_templates` in its place. `consecutive_runs` is in
  `mosaic.core.track_quality`.

**`arhmm` reads each ordered pair as a sequence of its own, and keeps its columns.**
`arhmm` split a table by `id`, and a pair table has none, so its rows were one sequence
in table order. The two perspectives of a frame interleaved, the autoregressive lag read
the other animal's row, an even `downsample_rate` kept one perspective only, and the
output held `frame` and `syllable` with nothing to join it back to the pair features.
A table with an `id` splits as before. A table without one splits by `id1`, `id2` and
`perspective`, those the table has, in sorted order whatever the order of its rows, and
the output carries the same columns beside `frame` and `syllable`. It also carries the
`group` and `sequence` of its input, as the output of every other fitter does. `arhmm`
wrote neither before, and a step that finds an entry's labels by those two columns
(`fit-label-map`, and `evaluate-labels` in clusters mode) found none and failed with
"no labeled row to fit a map on". With them, set `prediction_column` to `syllable` to
score the states against labels.

- `arhmm` moves from 0.2 to 0.3. Every `arhmm` run id changes its version segment, and
  so does every run that reads an `arhmm` result through `inputs` or fits its `model`
  from one, with the runs that read those. An existing dataset recomputes those chains
  once. The states of a pair-level 0.2 run are not comparable with 0.3's.
- The catalog declares `emits` `as-input` for `arhmm`, where it declared `individual`,
  and its output may contain `id1`, `id2`, `perspective`, `group` and `sequence`. A chain from pair features
  resolves to a pair-level `arhmm` step, whose output merges with other pair inputs and
  not with individual ones.
- A sequence with two rows of one frame fails `arhmm`, in fit and in apply, naming the
  frame and the sequence, as `vame` does. It used to stable-sort them into one sequence.
- A sequence with no more rows than `n_lags` after `downsample_rate`, which the fit
  already left out, gets no states in apply and its rows are absent from the output,
  where apply raised an `IndexError` that failed the entry. A pair that meets for a
  few frames is such a sequence, and an entry of such sequences alone writes an empty
  table. The run reports the count on its standard error.
- `label_series` keeps the `group` and `sequence` of its input beside the series key.
  `iter_series`, `series_columns` and `refuse_repeated_series_rows` join
  `mosaic.behavior.feature_library.helpers` beside `label_individuals`. `kpms` and `vame` keep their split by individual.

**`arhmm` standardizes over the values that are present.** It replaced every NaN and
infinity with 0 before computing the mean and standard deviation that it standardizes by.
In a synthetic check on wavelet-like log-power columns with NaN at the edges of each
sequence (7% and 20% of the rows), that moved a column's mean by up to 0.26 and 0.95 of
its standard deviation and inflated the deviation by up to 1.36 and 2.10 times, and every
NaN frame decoded as a state that no other frame used. The mean and standard deviation
now count the finite values only, and a missing value reads as its column's mean (as 0
when `standardize` is off, as before). This is inside the 0.3 bump. An input with no
missing value gets the scaler of 0.2 up to rounding.

**`body-scale` and `orientation-rel` compute an entry at once, and a run of them takes
seconds.** Both looped in Python over each `(frame, id)`, and `orientation-rel` also
rebuilt the ids of a frame from every pose it had cached, once per frame. On a table of
20,000 frames, two individuals and 7 keypoints, `body-scale` took 15.6 s (2,600 rows per
second) and now takes 0.02 s (1.6 million), and `orientation-rel` took 32.0 s (1,250 rows
per second) and now takes 0.06 s (700,000).

- No run id moves. Neither feature's `version` or params changed, and the outputs agree
  with the loops' to float rounding: the largest difference is 1.1e-14 on 40,000 pair
  rows, and the frame, the ids, `perspective`, the column order and the dtypes are
  identical. A cached run stays a hit.
- `body-scale` keeps the dtype of the input's `frame` and `id`. A table with no
  `group` or `sequence` column came out with float keys, because the loop read a row as
  one numeric Series. `mosaic_v1` requires both columns, so no stored run changes.
- A row with a missing heading is NaN in the `orientation-rel` columns as before, and
  no longer emits an "All-NaN slice" `RuntimeWarning` for each pair.
- Both features stay `parallelizable`, and `orientation-rel` still receives the
  `body-scale` lookup in `load_state`, so a process worker needs nothing shared. A run
  still computes entries in turn until the operator raises `max_workers`.

**The agent guide and the `parallel_mode` tool text agree on when to use `process`.**
`SKILL.md` said to use `process` only for small, fast steps, and the `submit_pipeline`
argument said it is faster for work that holds the interpreter lock. The second is what
happens. On 8 entries and 10 cores, a Python loop took 17.9 s in turn, 26.2 s in four
threads and 4.8 s in four processes, and a vectorised numpy step took 2.0 s in turn,
1.1 s in four threads and 2.1 s in four processes. Both texts now say to start with
`thread` and to use `process` for a step that stays slow in threads because its Python
code holds the interpreter lock, when the host's memory allows. Nothing recomputes.

**A request can be waited for, and a detached driver that exits is gone.** A detached
driver was reaped only when the same process started another, so an exited driver stayed
a zombie child of `mosaic agent serve`, and `kill -0 <driver_pid>` kept succeeding: a
shell loop on it ran 1 h 53 min past the end of its request. mosaic's own liveness
already read a zombie as exited, so no verdict, lease or run id changes.

- `start_detached_driver` starts a daemon waiter thread per driver, which reaps it as it
  exits. The pid is released at once, whether or not another driver is started.
- `request_status_wire`, the MCP tool `get_request_status` and `mosaic pipeline status
  --request` gain `wait_seconds` (`--wait-seconds`, 0 to `MAX_WAIT_SECONDS`, 45) and
  `brief` (`--brief`), both defaulted. A wait returns as soon as a step has ended since
  the call began, or the request has ended or reads `orphaned`, and otherwise when the
  time is up. It runs on the worker thread that answers the call, never on the server's
  event loop. The cap keeps a wait that runs to its end under the 60 s that clients
  built on the MCP TypeScript SDK allow a request by default. A client with a shorter
  timeout should ask for less.
- A brief report lists the steps that are running, failed, cancelled or `partial`, and
  those that ended during the wait. `RequestStatusWire` gains `omitted_finished` and
  `omitted_pending`, which count the steps it leaves out and read 0 for a report that is
  not brief. `brief` joins the tool's `narrowing`, so a `result_too_large` refusal names
  it. The server still has 14 tools.
- `GetRequestStatusInput` gains `wait_seconds` and `brief`. A backend of another server
  that ignores them returns the whole report at once. `plan_fingerprint`, recipe digests,
  run ids and the files on disk are unchanged.
- The summary of a submission no longer says the request is "driven by process N", and
  the guide, the prompts and the server instructions say to wait with `wait_seconds`
  instead of polling or watching the driver. `driver_pid` and `driver_log` stay in
  `SubmittedPipeline`.

**A report says where its label map came from, a clustering's counts are kept, and
every entry's hits and misses can be pooled.** A clustering scored without a
`label_map` is mapped on the rows it is scored on, so `accuracy` is its purity and
no row is held out. Nothing in `metrics.json` said so, and the
`EvaluationReport.label_map` docstring said the map was empty when none was given.
`evaluate-labels` goes from 0.1 to 0.2.

- `EvaluationReport` gains `label_map_source`: `""` for a classifier,
  `"scored_rows"` for the map of the rows scored, `"fit-label-map"` for a referenced
  map. It defaults to `""`, so a report saved by 0.1 loads. The `clusters` dict
  gains `homogeneity`, `completeness` and `v_measure`, which
  `cluster_label_scores` already computed.
- `evaluate-labels` writes `cluster_confusion.parquet` in clusters mode: a row per
  cluster, `cluster` and a `class_<k>` count per class. Each entry's output row gains
  `tp_<k>`, `fp_<k>` and `fn_<k>` (integers) for every class of the report, 0 for
  an entry that scored no row. They add across entries, and the declared output
  gains the prefixes `tp_`, `fp_` and `fn_`.
- New in `mosaic.core.evaluation`: `pool_entry_counts` scores any set of those
  rows as one, and equals the report's number to the last bit; `bootstrap_sequences`
  resamples the entries with a required `random_state`; `pool_reports` and
  `aggregate_reports` combine the reports of separate runs, such as the folds of a
  cross-validation, which the entry-coverage rule keeps from being one run;
  `cluster_contingency`; and `majority_mapping(..., weighting=)`.
- `fit-label-map` goes from 0.1 to 0.2 and gains `weighting`. `"count"`, the
  default, is the map of 0.1. `"class_balanced"` gives a cluster to the class whose
  rows it holds the largest share of, so a common behavior does not take every
  cluster and leave a rare one at an F1 of 0.
- `fit_scope.json` of a scope-dependent run gains `via`: the pinned artifacts it
  applied without fitting, with their run ids. An `evaluate-labels` run over the test
  groups now names the `fit-label-map` run of its `label_map`, whose own record holds
  the training groups. Its `entries` still list the entries scored. A run that pins no
  artifact writes `via` empty, as before. A superseded-run cleanup already reads `via`
  as a read of that run.
- Run ids: the identifier of every `evaluate-labels` run moves from `0.1-` to `0.2-`.
  The ten hex digits stay for the same params, and change for a step that takes its
  `label_map` from a step, which pins the new `fit-label-map` id. The identifier of
  every `fit-label-map` run takes a `0.2-` version and new digits, because the
  `weighting` field joins the hash although its default gives the map of 0.1. This
  change moves no other feature. A dataset recomputes those two steps once, and the maps
  are the same.
  The old runs stay on disk.
- mosaic-api does not read `EvaluationReport`, `label_map` or `metrics.json` in this
  checkout, and every addition to the report and the output is a new field or column
  with a default.

**A params reference to a step of another feature is refused where the field names a
feature.** A field typed as one feature's artifact, such as the `model` of `global-kmeans`
or `xgboost`, must name a step that runs that feature. `mosaic pipeline validate`, the
plan and submission report the step and the field (`params.model`) with both feature
names. Several features write a `model.joblib`, so a reference to the wrong step used to
resolve to a file that loads and was read as the wrong model. No run id moves. A recipe
stored in mosaic-api that does this no longer validates. `ArtifactSpec.pinned_feature()`
returns the feature that a typed artifact names, or `""` for a generic one.

**`pair-posedistance-pca` applies a basis fitted on other entries.** The feature (0.2 to
0.3) takes `model`, a `PairPoseDistancePCAModelArtifact` naming a `pair-posedistance-pca`
run's `model.joblib`, as the global fitters take theirs. A run with `model` loads that
basis and fits nothing, and its run id has no scope term, so one apply step is one run
whichever entries it covers. A recipe with a fit step narrowed to the training groups
and a second step with `"model": {"step": "<fit step>", "pattern": "model.joblib"}`
projects every group onto the training basis.

- Every `pair-posedistance-pca` run id moves with the version, and the digest stays
  (`0.2-c217c7a3fd` is now `0.3-c217c7a3fd`), because `model` is left out of the hashed
  params while it is unset. Every run that reads one through `inputs` moves too. An
  existing dataset recomputes them once and the bases are the same. The old runs are
  superseded runs for a cleanup. This change moves no other run id, and a plan
  fingerprint moves only for a plan with such a step.
- `scope_dependent` is True on the class and for a fit, and False on an instance given
  `model`. The planner, the run id and the inventory read the instance, so a step that
  applies a model is planned and measured as a scope-free step and is asked for the
  entries it lacks. `StepTypeDetail.scope_dependent` reads the class and still says
  True.
- A run that applies a model writes no `fit_scope.json`, as a `global-kmeans` run given
  a `model` writes none.
- The apply refuses a `model` whose run holds no `model.joblib`, a file of another
  feature, an `n_components` that differs from the fit's, and `pose` and `include_*`
  params that make vectors of another length. Other differences between the two steps
  pass, such as `pose_indices` that select other keypoints of the same number. It never
  refits on the scope.

**`load_run_matrix` reads a finished run as a row index and an array.**
`mosaic.core.pipeline` gains `load_run_matrix(ds, result, scope=, perspective=,
columns=, dtype=, allow_partial=)` and its result `RunMatrix`, which holds `index`
(`group`, `sequence`, and the run's `frame`, `id` or `id1`, `id2` and `perspective`),
`values` (float32 unless `dtype` says otherwise), `columns`, `entries`, `missing` and
`finished`. `load_values` takes one `ResultColumn` per column, has no perspective
filter and returns one float64 frame of every entry. This reads the run's parquet
files into one array, a batch of rows at a time, with the perspective filter applied
per entry and the array sized from the footers. A file too long to decode all its
columns at once is read a block of columns at a time, because pyarrow decodes a whole
row group whatever the batch size. No run id, feature version or wire model moves.

- An unpinned `Result` reads the run `current_run_id` names, as every unpinned
  reference does. Rows come in order of `(group, sequence)` whatever order the index
  lists them in.
- It refuses, with a message that says how to narrow the read, a read larger than the
  available memory (`MemoryError`), a run not marked finished, an output that the index
  lists and disk lacks, and a scope that names an entry the run lacks. `allow_partial`
  reads what the run holds instead. `finished` reports a run that lost entries or is
  still going, and `missing` the scope's entries that have no file. `load_values` skips
  an output that disk lacks and prints a note.
- It writes nothing.
- `mosaic.core.pipeline.parquet_reader` gains `iter_column_batches`.

**A step can compute several entries at once, and reports the memory it used.**
`mosaic run` and `mosaic pipeline run` take `--workers`, `--parallel-mode` and
`--min-free-memory-fraction`, and `submit_pipeline` takes `workers` and `parallel_mode`
within the limits `max_workers`, `allow_process_mode` and `min_free_memory_fraction` in the
server's configuration. The count is not part of a recipe or a run id, and nothing
recomputes. A run with several workers whose process worker is stopped raises
`WorkerProcessDied`, and the entries it wrote are kept.

- The run-log gains a `resources` event. `RunLogSnapshot`, `RunStatusWire` and
  `StepStatusWire` gain `workers`, `parallel_mode`, `peak_rss_bytes`,
  `min_available_bytes` and `total_memory_bytes`, which read 0 or `""` for a log
  without the event.
- `CatalogIndexEntry` and `StepTypeDetail` gain `parallelizable`. `PlannedStepWire`
  gains `parallelizable` and `workers`, and `PlanWire` gains `parallel`. All default, and
  `plan_fingerprint` leaves them out. `CatalogEntry` is unchanged.
- `start_detached_driver` and the `LocalBackend` `start_driver` seam take the
  parallelism as a last argument. mosaic-queue builds its own commands and does not pass
  the flags, so steps it dispatches run in turn.

**`xgboost` cross-validates by sequence, and the labeled sample and the fit are
bounded.** `xgboost` (0.2 to 0.3) takes `cv_folds` and `cv_seed`. With `cv_folds` set
to K, the training sequences of the templates are dealt into K folds by the sha256 of
`[cv_seed, group, sequence]`, K fold models are fitted beside the full model in the one
fit, and each training sequence is scored by the model that never saw it. Every other
entry, such as a test group, is scored by the full model. One `evaluate-labels` step
over the training groups is then the pooled out-of-fold score, the probabilities are
inputs a second stage can train on, and widening the same step to the test groups is
the same run, so its model is a cache hit. `extract-labeled-templates` (0.5 to 0.6)
writes the `group` and `sequence` of every template row, as text beside `label` and
`split`, for the folds to read. They are no features: `feature_columns` and
`lightning-action` read the same columns of a 0.6 table as of a 0.5 one.

- The folds are the sha256 rank of the train entries that the templates run's
  `template_provenance.parquet` lists, dealt out in turn, so they differ by at most one
  entry and do not move with `random_state`, `n_per_class` or an entry that drew no row.
  `cv_folds.parquet` beside the model gives each entry's fold, its rows and its rows per
  class (`rows_<class>`). The output has no `fold` column.
- `cv_folds` needs `templates`, is refused beside `model`, and `cv_seed` other than 0 is
  refused without `cv_folds`. A fold model is fitted on the classes its rows hold, and
  writes the full class order with probability 0 for an absent class. The fit refuses a
  fold whose training rows hold fewer than two classes, or with `use_smote` fewer than
  six rows of a class that SMOTE oversamples, and warns when a class has fewer
  sequences than folds or a fold's training rows hold under half of a class's rows. A
  table without `group` and `sequence` is refused by `apply` and never scored in sample.
- The bundle gains an optional `cv` entry, so a 0.2 bundle loads through `model`. A
  bundle with folds loaded through `model` scores every entry with the full model.
- The bundle is written atomically, after the files that belong to it, where
  `joblib.dump` wrote to the final path and `load_state` took any file there for a
  finished model. `xgboost` reports each fit as progress and stops between fits when a
  run is cancelled, with no bundle written.
- Training-set hygiene, shipped with the bumps so the run ids move once.
  `pool.allocation="exact"` gave each sequence its share of a class's count in
  proportion to the frames it holds: it gave the first sequences the whole count and
  the later ones nothing, so a sample drawn under it changes. A mapping value of `null`
  in `n_per_class` (or `"all"`) takes every labeled frame of a class. The reservoir is
  allocated as rows arrive, and the sample drawn from a capped class is unchanged. The
  template draw and the `xgboost` fit refuse a sample that would not fit in the
  available memory, naming what to lower. `xgboost` takes `n_jobs`, which bounds the
  threads of a fit and is left out of the run id, and `class_weight` takes a mapping
  from class to weight beside `"balanced"` and `null`.
- A two-class `xgboost` fit with a test split failed while reporting on the split,
  because `predict` of a two-class softprob model returns probabilities. It reads the
  class from `predict_proba`.
- Which run ids move. Every `extract-labeled-templates` run id changes its version
  segment and keeps its digest. Every run that
  pins one through `templates` moves with it: `xgboost` (new version and digest, because
  `cv_folds` and `cv_seed` enter the hash) and `lightning-action` (digest only, still
  0.3), then `evaluate-labels` and every run that reads their results. An existing
  dataset recomputes that supervised tail once, and its models are the same: an
  `xgboost` fit without `cv_folds` predicts as it did. The unlabeled chain
  (`extract-templates`, `global-scaler`, `global-kmeans`, `global-tsne`, `global-ward`)
  and every feature outside the tail keep their ids. The golden corpus moves one line,
  `xgboost/templates`. Old runs stay on disk.
- `mosaic reconcile` rebuilds an `xgboost` 0.2 run from its `params.json`, which names
  neither `cv_folds` nor `cv_seed`, and hashes the defaults. A run under the current
  identity scheme is reported `unresolvable_pre_provenance`, as is any run whose
  feature gained a hashed field, and the `evaluate-labels` run that reads it
  `identity_shift_recompute`. A run under an older scheme is re-addressed to a digest
  with the 0.2 prefix. Neither collides with a 0.3 run, and nothing is deleted.

**A template step writes only its sample.** `extract-templates` (0.3 to 0.4) and
`extract-labeled-templates` (0.4 to 0.5) wrote a copy of each entry's input as that
entry's table, beside the `templates.parquet` sample, and the labeled one added `split`
and `label`. Each entry's table is now empty, and its index row counts 0 rows. The
sample and `template_provenance.parquet` are unchanged.

- Every template run id moves with the version, and so does every run that pins one
  through `templates`: `global-scaler`, `global-kmeans`, `global-ward`, `global-tsne`,
  `xgboost` and `lightning-action`. An existing dataset recomputes those chains once,
  and their models are the same.
- A step that reads a template step through `inputs` is refused by
  `mosaic pipeline validate`, the plan and submission, beside another input too. The
  problem, at `inputs`, names the inputs of the template step to read instead.
  `run_feature` raises `InputWritesNoColumns` for such an input. A reader rewired to
  the template step's inputs loses the `extract-templates__from__` segment of its
  storage name and gets a new run id.
- A recipe stored in mosaic-api that reads a template step through `inputs` no longer
  validates.
- The editor catalog lists both features with `passthrough` false and no provided
  column. `Provides.is_empty` is true for a feature that declares an empty output.
- A labeled template run records each entry's `split` in
  `template_provenance.parquet`. Read it there instead of from the entry tables.
- Old template runs stay on disk. A superseded-run cleanup keeps an old run while a
  run that read its entry tables names it (`read_by`).

**A whole number in a recipe's `params` is an integer, so `5` and `5.0` name one
recipe.** A step's `params` are free JSON. A hand-written recipe file kept `5.0` while
an MCP client sent `5`, so one recipe had two digests: a CLI request and an MCP plan of
the same recipe did not see each other as duplicates, and a request's digest differed
from the plan's. Parsing now writes a finite whole-number float below 2**53 as an
integer (the RFC 8785 number rule), and `save_recipe` writes that form.

- Recipes with whole-number floats in `params` get a new digest. The next submission
  writes a second `pipelines/<digest>.json`, and the old file stays. Old requests keep
  their digest and still load, resume and cancel, because a request also accepts the
  digest of its saved file as written. The status wires and the `recipes/{digest}`
  resource show the old digest.
- A plan fingerprint taken by 0.17 for such a recipe is refused with `PlanChanged`;
  plan again.
- Run ids move only for whole-number floats that a recipe writes inside a free
  settings map: trex `convert_extra_settings` and `track_extra_settings`, sleap
  `sleap_extra_settings`, litpose and train-litpose `litpose_overrides`, train-pose and
  train-points `augmentation` and `train_overrides`, train-sleap `sleap_overrides`,
  overlay `draw_options` and nn-delta-bins `category_specs`. Recipes sent through MCP
  already carried integers. A direct `run_op`, `run_feature`, `Pipeline` or
  `mosaic track --set` call keeps the float, so for those settings it no longer shares
  a run with the same value written in a recipe.

**A feature storage name longer than 255 bytes is abbreviated, and its step runs.** A
storage name contains the whole input lineage, and a step over two multi-input parents
could pass the 255-byte limit on one path component. `validate_recipe` and
`plan_recipe` accepted it, and the step failed when it created its run directory, then
again writing its failure record. Such a name is now
`<slug>__from__<head>~<10 hex>`, at most 160 bytes, where the digest is of the full
input suffix. `run_feature`, `Pipeline`, the planner and the plan wire all derive it.
`params.json` `_inputs` lists the full lineage.

- Names of 255 bytes or fewer, which covers every name on disk, are unchanged. No
  directory, index row or run id moves. Only names that could not be created gain the
  `~` tail.
- A failure record under `.mosaic/claims` is filed under the percent-encoded storage
  name. When that passes 255 bytes, the directory is a head and a `~` digest of the
  full storage name instead. A step whose name fit on disk and overflowed once encoded
  failed when it cleared its records, and now finishes.
- Cleanup treats a run of a `~` storage whose params are unknown, including an attempt
  that has not named its run, as reading every run.

**mosaic needs mosaic-media 0.3.5, which accepts PyAV 19.** mosaic-media 0.3.4
required `av>=18,<19`, and conda-forge now ships `av` 19, so the documented conda
recipe followed by pip replaced conda's `av` with the PyPI wheel. That wheel bundles
its own ffmpeg, which printed the `AVFFrameReceiver is implemented in both` warning on
macOS. mosaic-media 0.3.5 requires `av>=18,<20`, and mosaic requires
`mosaic-media[io,cli]>=0.3.5,<0.4.0`, so the install lines in the README, the
installation page and the agent guide take `av` from conda-forge without a version.

**The MCP tools `search_step_types` and `describe_step_type` are one tool,
`describe_step_types`.** A search by words returns index rows as before. `names` (up
to 8) returns each step type's params as a flat table, nested fields as dotted paths
and a run reference typed as a recipe writes it, and `detail: "schema"` adds the JSON
Schema. The whole catalog entry it returned before ran to 27,600 characters
(`ultralytics`), and the largest table, `vame`'s, is about 15,700. The server now has 14
tools. A client that allow-lists tools by name
must allow `describe_step_types`; a call to an old name is refused with
`unknown_tool` and names the replacement in `detail.replacement`. An allow-list of the
whole server (`mcp__mosaic`) is unaffected. The `mosaic://catalog/{name}` resource
still returns the whole entry.

**A read tool's result is at most 40,000 characters.** A larger one is refused with
reason `result_too_large`, whose `detail.narrow_with` names the arguments that narrow
the call. `submit_pipeline` and `cancel_request` are never refused for their size. The
defaults shrink: `preview_output` returns 5 rows of at most 40 columns
(`max_columns`), the identity and bookkeeping columns first, and lists only the
columns read (`listed`); a `get_inventory` listing leaves out params, which a `ref`
returns, and names 5 missing entries per artifact; `plan_recipe` names 3 per step. A
successful call also returns its output as JSON text after the summary. The five
tools of the pipeline workflow carry `anthropic/alwaysLoad`, and the server
instructions are rewritten around `describe_step_types`.

**`mosaic preview` bounds a wide table and previews a labels variant.**
`--max-columns` reads at most that many columns, the identity and bookkeeping columns
first, and names the rest in `columns_omitted`. `--column` takes `fnmatch` patterns
(`W_*_f0`); a column of that exact name wins. `--listed read` lists only the columns
read. A `labels-variant/<kind>/<run_id>` ref previews the entry's `.npz` file: its
events as rows, and `labels` with each class's events, a pair event stored in both
orders counted once, and the frames labeled. The file loads without unpickling, and
`load_labels_auto` takes `allow_pickle` for that. `ArtifactPreview` gains
`n_columns`, `columns_omitted`, `columns_omitted_has_more` and `labels`, all
defaulted; the library defaults of `preview_artifact` are unchanged.

**`mosaic features describe` prints a step type's params as a table.** The `--json`
shape changes: it is a `StepTypeDetail`, whose `requires` and `provides` are labels
and whose `params` are rows, and `params_schema` is given only under `--detail
schema`. `mosaic pipeline catalog NAME` prints the same for any step type, ops and
`tracks` included; without a name its output is unchanged. In the library,
`step_type_detail` returns it, and `plan_wire(plan, missing_sample=)` and
`inventory_wire(..., with_params=, missing_sample=)` take smaller samples. Their
defaults are today's output, so `CatalogEntry`, `EditorCatalog`, `PlanWire` and the
plan fingerprint are unchanged for mosaic-api. Nothing on disk moves.

**A failed step ends only the branch below it.** `mosaic pipeline run --request`, the
detached driver that `submit_pipeline` starts, and `mosaic pipeline run --recipe`
stopped at the first step that failed. Steps on other branches did not run, and the
request closed `failed`. A mosaic-queue gate already ran them.

- Both drivers record each step below a failed one `failed`, with `error_json`
  `{"type": "ParentFailed", "message", "reason": "parent_failed", "parent",
  "parent_execution_id"}`, and run the steps that do not descend from it. A
  `version_moved`, `recipe_missing` or `digest_mismatch` refusal, which every step
  meets, and a cancel still end the run.
- `request_rollup` reads a failed request with an unstarted step `running` while its
  driver lease file exists. A poll, `open_requests_matching` and `mosaic cancel` then
  see the driver at work. A stale lease reads `orphaned`, and a resume runs the rest.
  `request_verdict` and `runlog.TERMINAL_STATUSES` are unchanged.
- `mosaic pipeline run --request` does not drive a request that has ended: it starts
  nothing, deletes a stale driver lease and reports the request's status.
  `RequestRun` gains `blocked`, and the `--json` output gains `blocked`, the steps
  the driver recorded `ParentFailed`.
- `run_pipeline` and `mosaic pipeline run --recipe` raise the first step error after
  the other branches ran, with the same exit codes. A step that raised before its
  run-log recorded an end, and a stall without `allow_partial`, leave the steps below
  them unrecorded and keep the lease. The request then resumes.
- No identifier moves.

**A request whose step died reads `orphaned`, even with no driver lease or on another
host.** A request run by `mosaic pipeline run --recipe` took no driver lease, so its
crash left it `running` for good, and a step on another host, such as a Docker
container that got a new host name, counted as running forever. Each job now
declares its liveness, and one rule (`mosaic.core.pipeline.graph.liveness`) reads
every attempt as `alive`, `unknown`, `dead` or `ended`.

- Run-log, additive. `started` records `boot_id`, `pid_ns` and `liveness_interval`
  (60 s). A thread appends an `alive` event after each interval without another line,
  and never after the terminal event. A fitted feature writes `phase` events (`fit`,
  then `apply`). `RunLogSnapshot` and `RunStatusWire` gain `boot_id`, `pid_ns`,
  `liveness_interval` and `phase`. A reader that judges an attempt by its silence
  needs a time-to-live of at least 120 s. `TERMINAL_STATUSES` is unchanged.
- A `KeyboardInterrupt` inside `job_context` records the attempt `cancelled`.
- An attempt is `dead` when this host rebooted since it started, its local pid exited,
  or it declared an interval and wrote nothing for ten of them. A request without a
  lease reads `orphaned` when every started, unended step is `dead`. A stale lease of
  another host names a live unstarted step for ten minutes, not forever. A run-log
  written by 0.17 or earlier on another host is `unknown` and keeps its request
  `running`, as before.
- `run_pipeline` takes an `in_process` driver lease (a new `DriverLease` key that
  older readers drop) and a `cancel_token`, and records its unended steps `cancelled`
  on a cancel. `mosaic cancel --request` cancels such a request step by step, and
  `mosaic pipeline run --recipe` exits 130 on SIGTERM or SIGINT.
- `mosaic cancel` records a `dead` attempt `cancelled`, also on another host.
  `--assume-exited` records an `unknown` one on the user's word, and is refused for a
  current heartbeat. A cancel no longer checks another host's lease step pid on this
  host. The MCP `cancel_request` takes no new argument.
- Wires, additive. `StepAttempt` gains `heartbeat_at`, `boot_id`, `pid_ns`,
  `liveness_interval` and `phase`. `StepStatusWire` gains `host`, `started_at`,
  `heartbeat_at`, `phase` and `liveness`, `RequestStatusWire` gains
  `poll_after_seconds` (10 to 300 s), and `PlanWire` gains `open_requests`, the
  recipe's `running` and `orphaned` requests (`requests_matching`), which the
  fingerprint leaves out. The MCP `RunSummary` gains `host`, `heartbeat_at`, `phase`
  and `liveness`.
- No identifier moves.

**`fit_scope.json` records what a fit was trained on, not where it was run.** A
scope-free fitter (`global-scaler`, `global-kmeans`, `xgboost`, ...) trains on the
templates it pins, but its record held the scope of the invocation that fitted it. Its
entries and its tracks and labels variants are now the union of the fit records of the
artifacts it pins, and a new `via` lists those artifacts. The entries are an upper
bound: `xgboost` fits only the `split == "train"` rows of its templates.

- The record gains `source` (`stream`, `artifacts` or `unknown`) and `via`.
- `entries`, `tracks_variants` and `labels_variants` are `null` when they are unknown:
  for a fitter that pins no artifact (`feral` reads a directory of videos), or one
  whose artifact has no record. `FitScope` holds `None` for them.
- An older record still reads. One from a scope-free run reads with unknown entries,
  because it held the invocation scope; one from a scope-dependent run keeps its
  entries. Nothing is rewritten.
- `write_fit_scope(run_root, scope)` takes a `FitScope`, which the new
  `derive_fit_scope` builds. No run id moves.

**The inventory measures a scope-dependent run over the scope it ran on.** A run whose
scope is in its run id, such as `extract-labeled-templates` over the training groups,
read `partial` for ever, because it was measured against every entry in the dataset
and no action could finish it. It now reads `complete` when it holds every entry of
its declared scope, and `partial` when it lost some. Its `coverage.target` counts the
declared entries. A selector that names none of its entries still reads `absent`.
`mosaic inventory`, `get_inventory` and a narrowed `inventory_wire` apply the same
rule through `feature_run_target`.

**The inventory measures every feature run over the entries it was asked for.** A
scope-free run applied to a subset, such as `xgboost` applied to the test groups
through a step scope, read `partial` against the whole dataset while `plan_recipe`
read it `complete`. `params.json` now records `_scope.asked`, the entries of every
invocation of the run, and `_scope.asked_all`, set when an invocation of a scope-free
run asked for every entry. A run reads `complete` when it has every entry it was asked
for and `partial` when it lost one, also after a later invocation over other entries. A
run invoked without a scope, directly or as a recipe step that neither the request nor
a step scope narrows, still reads `partial` once the dataset gains a sequence.
`run_feature` takes `asks_every_entry` for a caller that passes the entries it computes
and asks for every entry. A file written before these keys is measured over its latest
scope and its index rows. No run id moves.

**CalMS21 tracks no longer carry the ground-truth `label` column (`calms21_npy` and
`calms21_json` 0.4).** The converter copied each sequence's annotations into the
tracks, so every feature built on them carried the answer it was later scored on, and
a fitter that reads numeric columns by wildcard could train on it. Labels now come
only from `convert-labels`. Converting again writes a new tracks variant beside the
0.3 one; an existing dataset keeps resolving its 0.3 variant until it is reconverted.
After reconverting, pass `tracks_run_id=` or remove the old variant, since an entry
with two variants is refused.

**A frame with no label event is unlabeled (`-1`), not class 0.** The label loaders
filled every frame no event covered with `default_label=0`, which in CalMS21 is
`attack`, and in a BORIS file whose background sorted after a behavior was that
behavior. `mosaic.core.helpers.UNLABELED` (`-1`) now marks such a frame, unless the
file names a background class.

- `load_labels_auto`, `load_labels_for_feature_frames` and `expand_labels_to_dense`
  take `default_label=None`. For a sparse file it means the file's background class:
  its `background_id`, or the `background_label` its labels variant recorded, or a
  class named `none`, or `-1`. The last two warn with `LegacyLabelFileWarning`, which
  reconverting the labels silences. A dense file labels every frame it holds, so a
  frame past its end is `-1`.
- `load_labels_for_feature_frames(individual_filter=)` also takes one `(id1, id2)`
  per row, with `-1` as a wildcard on either side. An event labels the row whose
  individuals it names: a scene event every row, an individual event every row focal
  on that individual, a pair event only the row of its direction. **The tuple form is
  now directed**: `(0, 1)` no longer matches an event stored as `(1, 0)`.
- Without a filter, an individual or scene event is no longer dropped as the second
  direction of a symmetric pair, which left a BORIS focal-subject event unread.
- New `mosaic.core.pipeline.loading.labels_for_rows(path, df)` labels each row of a
  frame by its `frame` and its own ids (`row_individual_pairs`). Rows whose ids are
  not integers align by frame alone.

**Label converters record their background class (`calms21_npy` labels 0.3,
`boris_aggregated_csv` and `boris_pandas_pickle` 0.2).** Each file now carries
`background_id`, the class a frame without an event means. CalMS21 writes `-1`,
because every CalMS21 class is a behavior. BORIS puts its `background_label` at id 0
even when the background occurs in the data, where it used to take an alphabetical
id. A labels variant id moves only when the labels are reconverted. After
reconverting, the dataset holds two label variants, so pass `labels_run_id=` or
remove the old one; until then the old files still read correctly, through the
background the variant recorded. `convert_labels_custom` documents the key.

**Templates and `load_values` leave unlabeled rows out of class 0
(`extract-labeled-templates` 0.4).** `extract-labeled-templates` samples only rows
that a label event covers, and a pair row takes the label of its own direction. Its
apply writes `-1` for a row with no label. On CalMS21 the intruder-focal pair rows and
the intruder's individual rows become unlabeled, which halves the training rows of a
pair feature: a CalMS21 label describes the resident. Its run ids move, and so do the
ids of the runs downstream of it when they rerun.

- `load_values` returns `-1` for a row no event covers and for every row of an entry
  with no label file, where it returned 0. It raises when an entry has a label file
  but its rows have no `frame` column. `pair_filter` selects rows first, and labels
  then align to each surviving row.
- `xgboost` and `lightning-action` refuse templates with a negative label, which an
  older templates run can hold.

**Cluster scoring drops unlabeled rows, scores one perspective, and keys entries by
group and sequence.** `compute_cluster_label_agreement` pooled both perspectives of a
pair run, read unannotated frames as class 0, matched a run's files to label files by
sequence name alone (so two groups sharing a sequence name read each other's labels),
cut a sequence to the shorter of two arrays without saying so, and guessed a frame
source by a hardcoded feature name. The new module `mosaic.core.evaluation` holds the
alignment and the scorers, and `mosaic.core.analysis` calls it.

- `align_predictions_to_labels(ds, ResultColumn(...))` pairs each output row of a run
  with the label of that row through `load_values`, in one labels variant
  (`labels_run_id=`), filters a `perspective`, and drops and counts unlabeled rows and
  rows with no prediction (`AlignedLabels`). It reads the tracks variant the scored
  run read, so a dataset holding two variants of an entry after a reconversion is not
  refused; `tracks_run_id=` names another.
- `cluster_label_scores` (which `cluster_gt_agreement` now calls) drops rows labeled
  `-1` and reports `n_unlabeled`. It adds `majority_accuracy` (equal to `purity`),
  `majority_mapping` (cluster to class) and `hungarian_one_to_one`. With more clusters
  than classes, read `majority_accuracy`: the Hungarian pairing counts every cluster
  beyond it as wrong. `majority_mapping` and `perspective_consistency` are also
  public.
- `compute_cluster_label_agreement` takes `perspective=` (an int, or `"each"` for
  `metrics_by_perspective`), `scope=`, `labels_run_id=` and `tracks_run_id=`. It
  reports `n_unlabeled_dropped`, `n_missing_prediction` and, for a pair run,
  `perspective_consistency`, `n_perspective_pairs` and `n_perspectives`. `max_frames`
  subsamples after the perspective filter. Rows of `aligned_sequences` and
  `per_sequence` carry `group`, `sequence`, `sequence_safe` and `entry_key`, and no
  longer `cluster_path` or `label_path`. `frame_source_feature` is ignored with a
  `DeprecationWarning`; a run whose rows have no `frame` column is refused.

**`submit_pipeline` no longer asks to confirm a large or whole-dataset scope, and
an unanswered confirmation is not a decline.** A headless `claude -p` run answered
every confirmation at once, and the server reported "the user declined" for a CPU
recipe whose only condition was that it covered the dataset.

- The conditions `whole_dataset` and `large_scope` are removed. `plan_recipe` and
  `mosaic pipeline plan` report both as cautions, which refuse nothing: `PlanWire`
  gains `cautions` (additive) and `Plan` gains `covers_dataset`. Neither enters the
  fingerprint. `LARGE_SCOPE_ENTRIES` moved from `mosaic.agent.mcp.spec` to
  `mosaic.core.pipeline.graph`.
- The condition `cleanup` is declared for the superseded-run cleanup that
  `submit_pipeline` gains in this release.
- A cancelled elicitation, which a client answers when nobody can see the form, is
  the new reason `confirmation_unanswered`. A declined form, or one accepted with its
  box unticked, is `confirmation_declined`, whose message no longer says that a
  person declined. Both carry `detail.conditions`, and both tell the model to stop
  and report rather than run the same work through the CLI. The server instructions,
  the tool descriptions and the `build_pipeline` prompt say the same.
- The question's last line is `[mosaic-confirm tool=<tool> conditions=<a>,<b>]`,
  which `mosaic.agent.mcp.spec.read_confirmation_tag` reads. A finding is put on one
  line and a `bind` finding quotes each step id, so a step id cannot forge the tag. A
  2026-07-28 request state is `<call digest>.<conditions>`.
- New `mosaic agent confirm-hook --approve CONDITION --otherwise ask|cancel|decline`
  answers the confirmations of an unattended run from a Claude Code `Elicitation`
  hook (`mosaic.agent.confirm_hook.answer_elicitation`). It defaults to `decline`,
  which no other hook's accept overrides, and answers a confirmation whose tag it
  cannot read the same way. The agents page shows the settings.
- `CONFIRM_FIELD` moved from `mosaic.agent.mcp._binding` to `mosaic.agent.mcp.spec`,
  and `_binding` still exports it.
- An accepted form confirms only the conditions it named. The call is checked again
  before it runs, and one that meets another condition by then, such as an
  `open_duplicate` from a request started meanwhile, is asked about again: a
  2026-07-28 client gets a new `input_required`, an earlier one a second form. A state
  without the conditions suffix now confirms nothing and is asked again.


**Conversion, the train/test split and scoring are recipe steps.** One recipe and one
request can now convert a dataset's raw tracks and labels, fit on the training groups
and score on the test groups.

- New ops `convert-tracks` and `convert-labels` (category `convert`, domain
  `tracking`, cpu lane, `scope_takes="none"`) convert one source format. Each names
  the variant it writes from its params before it runs, through the new pure
  `Dataset.track_conversion_variant` and `label_conversion_variant`, which write
  nothing. A file that fails is an `entry_error` and fails the attempt, and a rerun
  resumes. The plan refuses a conversion whose format has no scanned row. 22 ops
  are registered; `mosaic tracking list` lists both.
- Additive on mosaic-api-visible types: `Op.writes_labels`, `OpIdentity.labels_variant`,
  `ProducerDecl.writes_labels`, `ReferenceKind` gains `"labels"` (so a labels field,
  such as `extract-labeled-templates`' `labels`, is listed in
  `CatalogEntry.reference_fields`), `ResolvedStep.labels_variant` and `labels_kind`,
  `StepSpec.labels_run_id`, `PlannedStep.labels_variant`, `labels_kind` and
  `status_parents`, `Plan.step_scopes`, and `PlannedStepWire.labels_variant` and
  `step_scope`.
- A `labels` field takes `{"step": <convert-labels step>}`: the field gets its label
  kind, and the run reads the variant that step writes. `resolve_labels_variants`
  takes a pinned `labels_run_id` as given, without reading the index, which names a
  run planned before its labels exist as it executes. Where the variant's rows
  exist, nothing moves.
- On a dataset with no tracks, a graph that converts its own leaves its
  scope-dependent steps and scoped ops unresolved, naming the conversion, rather
  than naming them over no entries. A step whose artifact reads complete after its
  attempt is no longer reported as stalled, which an op planned over no entries was.
- `Request.step_scopes` narrows single steps, keyed by step id and intersected with
  the request's scope. A step's identity, coverage, asked entries, stall and
  shortfall are measured over its narrowed target. The plan refuses a step scope
  naming no step, on an op that takes no scope or a bound step, or selecting
  nothing, and a reader narrowed wider than an `inputs` or `tracks` parent. A params
  reference or an `after` edge carries no entry rule, and a shortfall asks such a
  parent only to be complete. The request file leaves out `step_scopes` when it is empty, so such a
  request still reads in 0.17, and the plan fingerprint includes them only when
  there are any. **A request file with step scopes is unreadable by an older
  mosaic**: upgrade mosaic-queue workers and mosaic-api together before using them.
  `submit_request` and `run_pipeline` take `step_scopes=`; mosaic-api's `step_runs`
  should read `request.step_scope(id) or request.scope` if it ever submits them.
- CLI: `mosaic pipeline plan`, `run` and `submit` take `--step-scope STEP=SCOPE` and
  `--group`; `submit --json` reports `step_scopes`. `convert-tracks` takes
  `--source-format`, and its `--json` adds `variants`. `convert-labels --json`
  reports `variant`, `written` and `skipped` where it reported only a status.
- Library: `convert_all_tracks` takes `source_format`, `progress`, `cancel_check` and
  `on_failure`, and `ConversionOutcome` gains `variants`. `convert_all_labels` takes
  `progress` and `cancel_check`, returns `LabelConversionOutcome` where it returned
  `None`, and registers the conversion through `mutate_manifest`.
- MCP: `entries` takes `{"groups": [...]}` beside a list of entries (on
  `plan_recipe`, `submit_pipeline` and `get_inventory`), and `plan_recipe` and
  `submit_pipeline` take `step_entries`. A run's report is the new resource
  `mosaic://dataset/{id}/artifacts/feature/{name}/{run_id}/report`, read through
  `mosaic.core.pipeline.inventory.read_run_report`. The tool count is unchanged.
- New features `evaluate-labels` (summary, scope-dependent) and `fit-label-map`
  (global, scope-dependent). `evaluate-labels` scores a classifier, or a clustering
  through a label map, against labels read through the run's dependency lookup,
  choosing the perspective of pair rows; it writes `metrics.json` (an
  `EvaluationReport`) and `confusion.parquet`, and one row per entry.
  `fit-label-map` fits each cluster's majority class on its own entries and writes
  `label_map.parquet`. `mosaic.core.evaluation` gains `classification_scores`,
  `select_scored_rows`, `EvaluationReport` and `ClassScore`.
- No existing run id, op id, recipe digest or fingerprint moves.

**A pipeline removes the feature runs its new params superseded, when asked.** Changing
a step's params leaves the earlier runs of its storage on disk, and no verb reclaimed
them. `mosaic pipeline plan --cleanup superseded` and `plan_recipe` with
`cleanup: "superseded"` list every other run of the recipe's feature storages, each
removable or kept with its reason (`costly_fit`, `params_unknown`, `attempt_open`,
`held_by_request`, `wider_coverage`, `other_fit_scope`, `young`, `newest`, `read_by`
and others). Planning writes nothing. `mosaic pipeline submit` and `run --recipe` with
`--cleanup superseded --expect-plan <fingerprint>`, and `submit_pipeline` with
`cleanup: "superseded"`, remove the removable ones after every step has finished. Each
removal records the run's `params.json` in the cleanup's run-log before the index rows
and then the directory go, so the run can be computed again.

- The policy is `CleanupPolicy(keep_newest=1, min_age_hours=24)`, set by the CLI's
  `--keep-newest` and `--min-age-hours` or by the MCP server's configuration
  (`cleanup:`), never by a tool call. A request that ended holds its runs for at least
  an hour.
- The MCP server refuses `submit_pipeline` with a cleanup (`cleanup_not_allowed`)
  unless started with `--allow-cleanup feature-runs` or `allow_cleanup:
  [feature-runs]`, and then asks to confirm the `cleanup` condition. `submit_pipeline`
  is now annotated destructive. A managed dataset refuses a cleanup
  (`CleanupOnManagedDataset`), and a cleanup without a reviewed fingerprint is refused
  (`CleanupNeedsPlan`).
- A request with a cleanup reads `running` until the cleanup's run-log ends, and a
  failed or cancelled cleanup leaves the verdict to the steps. `request_verdict` is
  unchanged. A killed driver leaves the request `orphaned`, and
  `mosaic pipeline run --request` finishes the cleanup. A queue that dispatches the
  steps itself runs no cleanup.
- `plan_recipe` lists at most five superseded runs a step (`PLAN_SUPERSEDED_SAMPLE`,
  through `plan_wire(superseded_sample=)`), and `pipeline plan` fifty. The totals count
  every run.
- Every `global` and `media` feature declares `costly_fit`.
- New fields, all defaulted: `PlanWire.cleanup`, `PlannedStepWire.superseded` and
  `superseded_omitted`, `RequestStatusWire.cleanup`, `RequestRollup.cleanup`,
  `Request.cleanup`, `Plan.cleanup`, `Declaration.costly_fit`,
  `SubmittedPipeline.cleanup_runs` and `cleanup_bytes`, `PlanRecipeInput.cleanup`,
  `SubmitPipelineInput.cleanup`, `ServerConfig.allow_cleanup` and `cleanup`,
  `RequestRun.cleanup_status` and `PipelineRun.cleanup_status`. New run-log events
  `run_removing`, `run_removed` and `run_kept`, read by
  `mosaic.runlog.read_removal_records`; `TERMINAL_STATUSES` is unchanged.
- New library: `mosaic.core.pipeline.feature_run_removal` (`remove_feature_run`,
  `run_bytes`) and, in `mosaic.core.pipeline.graph`, `plan_with_cleanup`,
  `plan_cleanup`, `run_cleanup`, `CleanupPolicy`, `CleanupPlan`, `SupersededRun`,
  `CleanupOutcome` and `CleanupStatusWire`.
- No identifier moves, and a plan not asked for a cleanup fingerprints as before.
- An older mosaic cannot read a request file that carries a cleanup, so it cannot list
  the requests of a dataset that holds one. A request without one is written as
  before.

**An attempt ends at the last count it reported.** `JobContext.heartbeat` writes on
every tenth call or after 15 s, and the attempt ended without the count of a
throttled call. A `convert-tracks` or `convert-labels` over two raw files then
finished at 1 of 2, and `get_request_status` reported the step half done. Before its
`finished`, `failed` or `cancelled` record, an attempt now writes one `heartbeat` with
that count, unless the last `heartbeat`, `entry_end` or `epoch` line holds it or came
after the throttled call. A failed or cancelled attempt reports its last count too.

- Run-log, additive: at most one more `heartbeat` line before the terminal event.
  `TERMINAL_STATUSES` and the wires are unchanged.
- The progress of `convert-tracks` and `convert-labels` counts raw files, so
  CalMS21 reports 2 of 2 beside `entries_written` 89.
- `JsonlRunLog.progress_writes`, `JsonlRunLog.last_progress` and
  `JobContext.flush_progress` are new.
- No identifier moves.

**A cleanup keeps a run that a request of another recipe recorded.** A candidate in a
planned storage was judged whichever recipe wrote it. A sibling that another saved
recipe uses, such as a second `k` of `global-kmeans`, was therefore removable an hour
after that recipe's request ended. Recipes with the same non-empty `name` are now
versions of each other, and an unnamed recipe is a version only of itself. A run that a
request of any other recipe recorded or binds is kept as `recipe_uses` once that
request's hold lapses, and so is a run recorded by a request whose recipe file does not
read. A running request whose recipe file cannot be opened holds every run, where the
plan used to fail.

- Name a recipe and keep the name across its versions. An unnamed recipe is a version
  only of itself. A params edit of one keeps the runs that its earlier requests
  recorded.
- A run in a storage the recipe no longer names is not a candidate unless the
  submission retires the recipe that wrote it (the next entry), and a run written
  outside a request (`run_feature`, `Pipeline`) is judged as before.
- `plan_cleanup` takes a required `recipe_name`. `KeptReason` gains `recipe_uses`, and
  the wire's `reason` is a string. A fingerprint taken before the change for a plan
  with such a sibling is refused with `PlanChanged`; plan again.

**A submission can retire an earlier recipe, so a cleanup reaches the runs it wrote.**
A cleanup judged only the storages the planned recipe names. A run left in a storage the
recipe no longer names, because a step reads something else or was dropped, was outside
every later plan, and recipes iterated under new names kept each other's runs as
`recipe_uses`. `plan_recipe` and `submit_pipeline` take `retire`, and `mosaic pipeline
plan`, `submit` and `run --recipe` take `--retire`: digests of saved recipes. The runs
those recipes' requests wrote become candidates in any storage, and a request of a
retired recipe stops keeping them. It still keeps a run it only found already done, a
run it pinned, and a run that a feature call outside every request also used.

- A retirement belongs to one plan or submission. The request records it in
  `cleanup.retired`, and a later plan judges as if nothing was retired. It needs a
  cleanup. A digest that no saved recipe has, the planned recipe's own, and a recipe
  with a request that has not ended are refused (`retire_unknown_recipe`,
  `retire_own_recipe`, `retire_open_recipe`, `retire_needs_cleanup`).
- A plan asked for a cleanup lists the saved recipes whose requests wrote runs under
  `retirable`, and the digest to pass comes from there. The rest of the cleanup rules
  apply to a retired run: its hold, a costly feature, a reader, its age, and the
  `keep_newest` newest of its storage, so the default policy keeps the newest retired
  run of each abandoned storage. A step with no run id yet and the coverage rules do
  not apply to a run in a storage no step names.
- Retiring a recipe also reclaims the template runs that `extract-templates` 0.3 and
  `extract-labeled-templates` 0.4 wrote, which copied their input per entry.
- Additive on the wire: `PlanWire.retirable` and `retirable_omitted`,
  `CleanupPlanWire.retired`, `retired_runs` and `retired_omitted`,
  `SupersededRunWire.retired`, `CleanupRunWire.retired`, `SupersededRun.retired_by`,
  `CleanupPlan.retired` and `StepAttempt.target`. Each defaults empty.
- A request file without `retire` is unchanged byte for byte, and the fingerprint gains
  `cleanup.retire` only when a plan retires something. A mosaic 0.17 reader refuses a
  request file that holds `cleanup.retired`.
- A removed run's digest is recorded on the cleanup run-log's `run_removing` event, not
  on `run_removed`, which does not repeat the reason. The reason is `retired`, and the
  line of an ordinary removal is unchanged.
- New library: `retire=` on `plan_with_cleanup`, `plan_cleanup` and `submit_request`;
  `retirable_recipes`, `retired_recipe_names`, `RetirableRecipeWire`, `RETIRED_SAMPLE`,
  `RETIRABLE_REQUEST_IDS` and the errors `RetireNeedsCleanup`, `RetireUnknownRecipe`,
  `RetireOwnRecipe` and `RetireOpenRecipe` in `mosaic.core.pipeline.graph`;
  `current_digest` and `request_ids` public in `store`; `RemovalRecord.retired`, a new
  key of the published dict.
- `retirable` lists at most eight recipes over MCP, newest activity first, and only
  recipes with a run still on disk; a call retires at most eight, and
  `cleanup.retired_runs` lists five, removable first. Take a digest the list omits from
  `list_activity`. An earlier version of the planned recipe, one with the same name,
  never keeps a run, a retired one included. `retire` takes a recipe's digest in
  either canonical form.

## 0.17.0: a `vame` feature embeds keypoints, `kpms` fits and applies in one run, `mosaic agent serve` serves an MCP client, fits leave track ids out, a fit reads the columns it is given, and a TRex table is timed at its media's measured rate

**mosaic-behavior is on PyPI.** `pip install "mosaic-behavior[all]"` replaces the
clone and editable install, after the conda step that installs `ffmpeg`, `av` and
`py-opencv` (see the installation page). The Ultralytics, POLO, keypoint-MoSeq and
VAME environments are still built from files in the repository, which the wheel
does not carry. NOTICE now credits the file formats mosaic reads and the behavioral
map that follows Berman et al. (2014), and `CITATION.cff` and a citing page state
how to cite mosaic.

**A table that TRex tracks is timed at the measured rate of the media TRex
read.** TRex keeps a video's frame rate as an integer, so it timed a 29.97 fps
video at 29 fps. Its `time` ran 3.3% long, 124.0 s at the end of a 120.0 s
video, and every per-second column it exports was off by the same factor. Now
`time` is the frame divided by the measured rate, and `frame_rate` is that rate
on every row. Velocities, speeds and angular velocities are multiplied by the
measured rate over TRex's rate, accelerations and angular accelerations by its
square, and `timestamp` is divided by it. A video recorded at a whole number of
frames per second keeps its times and rates. A TRex run with
`track_enforce_frame_rate` turned off times its frames by their timestamps
instead, and its table should not be retimed.

**TRex tracking runs re-address from `0.2` to `0.3`, and the conversion cache
stays at `0.2`.** The version is a visible segment of an identifier and is not
hashed. A tracking run and its tracks variant move from `trex.0.2-<digest>` to
`trex.0.3-<digest>` with the same digest, and every cached conversion keeps its
`trex-convert.0.2-<digest>`. Existing TRex tables keep their identifier and
their timing. The next `mosaic track trex` with the same settings tracks each
entry again from its cached `.pv`, without detecting again, and publishes a
retimed table under the new identifier. An entry whose `.pv` is not in the
cache, because its media carries no content identity or the cache was swept, is
converted again. The entry then has two tracks variants, and a scope that
resolves both raises until `tracks_run_id=` names one or
`Dataset.drop_entries(..., run_id=)` retires the older. A feature computed from a TRex tracks variant
hashes that variant's identifier, so its run id moves with it.

A TRex export converted with `mosaic convert-tracks` keeps TRex's timing,
because mosaic does not know which media TRex read. The `trex_npz` converter
stays at `0.3`, and no `convert-trex_npz` identifier moves.

`mosaic.tracking.trex.version.TREX_VERSION` is replaced by `TREX_TRACK_VERSION`,
which names a tracking run, and `TREX_CONVERT_VERSION`, which names the
conversion cache.

**A TRex table with a numeric column that mosaic has not classified is refused
when the two rates differ**, as it already was when its `cm_per_pixel` is not 1.
Whether such a column is per second is unknown. Classify the field in
`mosaic.core.track_library.trex`.

`EntryHints` takes `fps`, the measured frame rate of the media a tool read, or
`None`.

**New feature `vame`.** It trains a recurrent variational autoencoder on windows
of egocentrically aligned keypoints and embeds each window in a continuous
latent space, at the window's center frame. It runs in a separate environment
you build, the same way keypoint-MoSeq does. See
[installation](docs/installation.md#vame). Mosaic's extras, dependency groups
and `uv.lock` do not install `vame-py`.

**`kpms` fits and applies in one run.** Its runner now uses the same wire as
vame's, sending requests and replies as JSON lines over standard input and
output instead of a Unix domain socket. The runner survives `save_state` instead
of shutting down before `apply` runs. After a fresh fit, every entry used to
fail at apply. The same run now applies the fitted model to every entry.

**A cancel of either runner is a hard cancel.** A fired cancel kills the
runner's whole process group at once, without a cooperative sentinel. A stopped
fit's weights are discarded either way. For every feature, an entry whose
`apply` raises after a cancel ends the run `cancelled` without recording an
`entry_error`.

**A `_CONDA_ENV` name runs the named environment's executables.** Mosaic looks
for the environment in each directory that `CONDA_ENVS_DIRS` lists, then in the
installation's `envs`, then in `~/.conda/envs`, in the Windows layout on
Windows. It reads the installation itself only for the name `base`. For an
environment found in neither `CONDA_ENVS_DIRS` nor the installation's `envs`,
every launch of the environment's `python` used to run the installation's
instead: SLEAP's probe and labels export, Lightning Pose, the Ultralytics and
POLO runners, and the decoder probe. They now run the environment's `python`, or
the bare name, which `conda run` resolves. `kpms` and `vame` refuse an
environment found in none of these directories. Add its directory to
`CONDA_ENVS_DIRS`, or set `MOSAIC_KPMS_PYTHON` or `MOSAIC_VAME_PYTHON` instead.

**External tools run without mosaic's `PYTHONPATH` and `PYTHONHOME`.** With
them, a tool's interpreter imported the packages of mosaic's environment,
`mosaic` included.

**`train-sleap` runs `sleap-nn train`.** sleap-nn 0.3.3 no longer installs the
`sleap-nn-train` script, so every `train-sleap` run against it exited at once
with code 127. The op now runs `sleap-nn train` with the same `--config-dir`
and `--config-name` flags, which sleap-nn 0.3.1 accepts as well.

**Three corrections to the features that read keypoints.**

- `pair-egocentric` used to read a negative `neck_idx` or `tail_base_idx` from
  the end of the keypoints without raising, and failed on an out-of-range one
  with a bare `IndexError`. It now refuses both before building a pair.
- `kpms` and `arhmm` now read a table with no `id` column in frame order. Their
  output changes only for such a table whose rows were not already sorted by
  frame.
- Extracting a keypoint's position now sets both of its coordinates to NaN
  when either one is not finite. `kpms` already treated such a keypoint as
  missing.

**A neighbor's track id is no measurement.** `nearest-neighbor` writes `nn_id`
and `attention-target` writes `attention_target_id`, each another individual's
track id. `feature_columns` returned both as payload, so every template,
scaler, embedding, clustering, `arhmm` fit, temporal stack and classifier over
either output fitted the id as a number, and a `farthest_first` template
selection compared rows on it. Both columns now join `BOOKKEEPING_COLS` beside
`fps` and `label`. The payload, the `Payload` requirement and recipe validation
leave them out. `temporal-stack`, `xgboost` and `lightning-action` drop them
from their output, as they drop `fps`. `global-tsne`, `global-kmeans` and
`global-ward` keep them unfitted beside `fps`. A reader of the neighbor reads
`nn_id` by name from `nearest-neighbor`'s output, as `nn-delta-response` and
`social-motion-summary` do.

**A merge keeps one copy of a bookkeeping column.** When two inputs both
contain a `BOOKKEEPING_COLS` column, the merge keeps the first input's and
drops the later one, as it drops a second identity column. It used to number
the later copy (`nn_id__1`, `fps__1`), and a numbered copy was read as payload.
Of two `nn_id` columns that name different neighbors, the later one is lost.

**A missing column names only the features that write it.** Recipe validation
and `input_candidates` no longer list a feature as a provider of a column that
it only copies from its input when the input has it.

**A fit reads the columns it is given.** `extract-templates`,
`extract-labeled-templates`, `arhmm` and `temporal-stack` take a `columns` param,
a list of payload column names. Unset, each reads every numeric payload column of
its input, as before. Set, each reads the named columns alone, and the scaler,
embeddings, clusterings and classifiers fitted on its templates fit those alone.
The list is sorted and each name kept once before it is hashed, and the order and
repeats of the names leave the run id unchanged. A name of an identity or
bookkeeping column, or of a column absent from the input, raises an error. The
error lists the input's payload columns. Recipe validation does not check the names,
because a column requirement on a list param is met by any one of its names.

**`global-scaler` writes only the columns it fitted.** Its output keeps the
identity and bookkeeping columns and the fitted columns, scaled, and drops every
other payload column. It used to keep every column of its input and scale only
the fitted ones. A `farthest_first` `extract-templates` over its output then
sampled the unfitted columns unscaled beside the scaled ones, and a templates
reference loaded with `ParquetLoadSpec(drop_columns=[...])` kept a column out of
the scaler's fit and left it in every later fit. Its declared output is no longer
a passthrough. It declares the identity and bookkeeping columns, kept when
present, and a family per payload column of its input.

**`nearest-neighbor` gives every individual a neighbor when another is missing.**
An individual without a position in a frame had a NaN distance to every other,
and `argmin` returns the first NaN it meets, so in any frame where one was
missing every row named it as the nearest and read NaN. Such frames were 16% of a
10-fish TRex recording's rows. A missing individual is now nobody's neighbor and
has none itself. `nearest-neighbor` moves to 0.3, the version segment only, and
every step reading its output moves its digest.

**A track conversion files a file's sequences under the group its source
declares.** `convert_all_tracks` and `mosaic convert-tracks` used `infile` when no
`group_from` was passed, so a source declared with `--group-from filename` had its
tracks filed under the group inside the file, such as CalMS21's `annotator-id_0`,
while `convert-labels` filed the same file's labels under the file's name. A label
lookup by group and sequence then found nothing, and every row read label 0. The
default is now `filename`, the label conversion's: the file-level group where the
scan recorded one, which it does only for a source that declares a grouping rule,
and the in-file group everywhere else. `--group-from infile` keeps the old naming.
The group is not part of a conversion's identity, so a dataset that declared a
rule and converts again keeps its run id and files its entries under the new
names.

**A plan refuses a tracker or inference step whose media awaits an analysis
transcode.** `plan_pipeline`, `mosaic pipeline plan` and the MCP tool
`plan_recipe` accepted a tracker or `infer-*` step over media that requires an
analysis transcode and lacks its analysis derivative, and the step failed when
it ran. The plan now reports a problem at that step's `after`,
naming the entries and the `transcode` step to add, unless a `transcode` step of
`"target": "analysis"` is above the step or the step names a media variant in
`media`. `submit` and `run` refuse the same recipe, and the step refuses itself
with `recipe_refused` when it starts. `Dataset.route_media_row` raises the new
`AnalysisDerivativeMissingError` in `mosaic.core.media.facts_columns`, a
`MediaProbeError`, for such an entry, and an attempt that fails on one records
that name as its error's `type`.

**Names moved or removed.**

- `mosaic.tracking.common.toolenv` is now `mosaic.core.pipeline.toolenv`.
  `mosaic.tracking.common` no longer re-exports `BinMode`, `ToolEnv`,
  `ToolExitError`, `ToolNotFoundError`, `conda_invocation`, `subprocess_env` or
  `tool_invocation`. Import them from `mosaic.core.pipeline.toolenv`.
- `kpms` declares `RunnerInterpreter(KPMS_ENV)` where it declared the removed
  prerequisite `KpmsEnvironment`. `vame` declares `RunnerInterpreter(VAME_ENV)`.
- `resolve_kpms_python` is removed. `locate_tool(KPMS_ENV, executable="python")`
  returns the invocation that starts the kpms runner's interpreter.
- The kpms runner's socket protocol is removed: the request and response models
  of `kpms_protocol`, its `encode_array`, `decode_array`, `send_message` and
  `receive_message`, and `kpms_server`'s `serve`, `recv_request` and
  `prctl_set_pdeathsig`. `kpms_protocol` now declares the payloads of the
  runner's commands, which mosaic sends in requests of `runner_wire`. The runner
  ships inside mosaic, and only mosaic builds its requests.
- `_process_apply_worker` in `mosaic.core.pipeline.run` is now
  `process_apply_worker`.

**Names added.**

- `MOSAIC_KPMS_CONDA_ENV` names a conda environment for the kpms runner,
  matching `MOSAIC_TREX_CONDA_ENV` and the rest.
- `MOSAIC_VAME_PYTHON` and `MOSAIC_VAME_CONDA_ENV` locate the vame runner's
  interpreter, matching `MOSAIC_KPMS_PYTHON` and `MOSAIC_KPMS_CONDA_ENV`.
- A feature may declare an optional `close()`, through the `ClosesResources`
  protocol. `run_feature` calls it once per attempt, in a `finally` around the
  run, to release a long-lived resource such as a subprocess.
- New API: `ClosesResources` in `mosaic.core.pipeline.types`; `locate_tool`,
  `ToolInvocation`, `ToolEnv.repo_venv`, `missing_interpreter` and
  `interpreter_refusal` in `mosaic.core.pipeline.toolenv`; `LineChild`,
  `SupervisedPopenKwargs` and `supervised_popen_kwargs` in
  `mosaic.core.pipeline.subprocess_util`; `CancelCheck` and `cancel_check` in
  `mosaic.core.pipeline.job`; `DatasetRoots` in `mosaic.core.pipeline.index`;
  `PoseConfig.names` and `PoseConfig.resolve_keypoints`; `KeypointArrays`,
  `keypoint_arrays`, `keypoint_suffixes`, `reindex_contiguous` and
  `resolve_keypoint_refs` in `mosaic.core.pose_columns`; the module
  `mosaic.core.individuals`, with `iter_individuals` and `refuse_repeated_rows`;
  `label_individuals`, `entry_identity` and `chosen_payload_columns` in
  `mosaic.behavior.feature_library.helpers`; `PayloadColumnNames` and
  `PAYLOAD_COLUMNS_DESCRIPTION` in `mosaic.behavior.feature_library.types`;
  `RunnerProcess`,
  `RunnerInterpreter`, `RunnerCommandError`, `RunnerVersionError` and `OnStart`
  in `mosaic.behavior.feature_library.runner_client`; `KPMS_ENV`,
  `KpmsExitError` and `KpmsFeature.close` in `kpms`; `VameFeature`, `VAME_ENV`,
  `VameNotFoundError` and `VameExitError` in `vame_feature`; the module
  `vame_sessions`; and the runner modules `runner_wire`, `vame_protocol` and
  `vame_runner` in `feature_library/external/`.

**Read verbs and dry runs leave the dataset unchanged.** `inventory`, `status`,
`runs`, `sequences`, `models provenance`, `pipeline plan`, `pipeline status`, the
`list` and `show` verbs of `sources`, `tags`, `notes` and `libraries`, and every
`--dry-run` used to create each declared root directory that was absent. A dry
run also took the index lock, which created a `.lock` sidecar and stamped the
index's modification time. Taking the lock no longer changes an existing index's
modification time. New in the library: `index_lock_unless_dry_run` in
`mosaic.core.pipeline.index_lock`.

**A failure under `--json` is one typed object.** It reports `kind` (`refused`,
`invalid`, `unavailable`, `not_found` or `conflict`), `reason`, `step`,
`message` and `detail`. `mosaic pipeline plan|run|submit|show`, `mosaic run` and
`mosaic track` used to write nothing to stdout on an invalid recipe, a refused
scope or model reference, an unbuildable step or a missing optional dependency.
They now write this object and still exit 1. A refused attempt's object, exit
65, keeps its keys and gains `kind`, `message` and `detail`. A refused plan
still prints the plan. New in the library: `ErrorKind` and `ClassifiedError` in
`mosaic.core.pipeline.error_kind`, and `ErrorEnvelope` and `error_envelope` in
`mosaic.core.pipeline.error_envelope`. `Refusal`, `RecipeInvalid`,
`StepBuildError`, `ScopeRefused`, `ManifestVersionError`,
`MissingOptionalDependency`, `ModelReferenceRefusedError` and
`ModelNotFoundError` subclass `ClassifiedError` and keep their other bases.
`Problem.as_json` returns a recipe problem as JSON.

**`mosaic inventory --json` prints the inventory wire.** It is
`InventoryWire`: `artifacts`, `unavailable_kinds`, `errors`, `total` and
`next_cursor`. Each artifact reports `kind`, `name`, `run_id`, `status`, a
`coverage` object (`covers_all`, `covered`, `target`, `missing_sample`,
`has_more`), `drift` as a count, `params_state`, the recorded `params`,
`tracks_variants`, `upstreams`, `execution_id`, `started_at`, `finished_at`,
`notes` and `ref`. The `dataset` key is removed. An artifact's `params` key used
to contain the params state and now contains the recorded params. `covered`,
`target`, `missing_sample` and `has_more_missing` moved into `coverage`, where
`has_more_missing` is `has_more` and each missing key is a list of its parts
instead of Python tuple text. `frame_axis_mismatch`, `frame_tail_short` and the
other per-kind sets are counted in `notes`, and their keys moved to `mosaic
inventory show`. The verb gains `--entry`, `--tracks-run-id`, `--status-not`,
`--limit` and `--cursor`, and `mosaic inventory show <ref>` reports one
artifact with its recorded params, orphaned rows and files, and drifted
entries. The plain listing prints the `ref` that `show` takes, in place of the
`kind`, `name` and `run_id` columns. A plan's JSON is unchanged.

The record of a feature run, a tracks variant or a labels variant lists its
index rows as orphaned only when at least one of its outputs matches an entry,
the rule that its status already followed. A plan measures such a run as the
inventory does, and reports a run whose outputs are all unmatched as `partial`
or `absent` instead of `inconsistent`. A variant whose tables are all gone
therefore lists no orphaned rows in `mosaic inventory show`.

New in the library: `InventoryWire`, `ArtifactWire`, `ArtifactDetailWire`,
`KeySampleWire`, `ResolvedWire`, `inventory_wire`, `coverage_wire`,
`key_sample`, `ref_address`, `InventoryQueryInvalid`, `ArtifactNotFound`,
`run_tracks_variants`, `reclassify`, `ARTIFACT_STATUSES` and
`is_artifact_status` in `mosaic.core.pipeline.inventory`, and
`dataset_inventory` and `register_inventory_contributors` in `mosaic.tracking`.
`CoverageWire` and `MISSING_SAMPLE_WIRE` moved from
`mosaic.core.pipeline.graph` to `mosaic.core.pipeline.inventory`, and
`CoverageWire.missing_sample` is typed as keys of any length.

**Importing `mosaic.tracking` leaves the trackers unloaded and the registries empty.** The
package and `tracking.common`, `tracking.frame_extraction` and `tracking.ops`
bind their public names on access, and `from mosaic.tracking import run_trex,
resolve_model, extract_frames` keeps working. Importing any tracking module used
to import every tracker, op module and frame extraction, and so registered every
tracking op, tracker index, tracks-axis reader and inventory contributor. Call
`register_ops` from `mosaic.tracking` before reading `OPS`, the reconcilable
indexes or those readers, as the CLI and mosaic-api do. `dataset_inventory`
reads the four tracking kinds without importing a tracker subpackage, a trainer
or frame extraction, and reads tracker runs from the `tracker` roots of
`TRACKING_ROOTS`. New in the library: `REGISTERING_MODULES` in
`mosaic.tracking.registration`; the module `mosaic.tracking.ops.trained_models`,
which defines `TrainedModelIndexRow`, `trained_model_index` and
`training_is_complete`, all still importable from `mosaic.tracking.ops.train`;
the module `mosaic.tracking.frame_extraction.frame_runs`, which defines the
frames index and `list_frame_runs`; `tracker_kinds` and `tracker_run_records` in
`mosaic.tracking.common.index`; and `mosaic.lazy_exports`. Removed:
`register_tracker_row_class`, `tracker_row_class`, `registered_tracker_kinds`
and `INVENTORY_CONTRIBUTOR_MODULES`. A submodule of `tracking.ops`, and
`tracking.ops` itself on `mosaic.tracking`, is bound only once it is imported
(`from mosaic.tracking.ops import train`). An unknown op's `KeyError` names
`register_ops`.

**`mosaic status --json` and `mosaic pipeline status --json` print the status
wires.** Both keep their keys. `status` prints `RunStatusWire` and adds
`outcome` (`partial` for a finished attempt that lost entries), `terminal`,
`progress_fraction`, `error` (the recorded `error_json` parsed, with a refusal as
an `ErrorEnvelope`), `failed_entries` (the first 20) and
`failed_entries_has_more`. `progress` is `null` without `--progress`. `pipeline
status` prints `RequestStatusWire` and adds `verdict` (`partial` for a finished
request with lost entries, and `orphaned` once a driver lease is recorded and
lapses), and per step `outcome`, `progress_done`, `progress_total`,
`progress_fraction`, `error`, `failed_entries` and `failed_entries_has_more`.
**One value changes:** a step with no run-log reported `status` and `run_id` as
`-`, and now reports both as `""`, with `outcome` `pending`. A reader that
matched `-` matches `""` or `outcome == "pending"` instead. The plain table
prints each step's outcome and the request's verdict, and plain `mosaic status`
prints the error's message and one line per failed entry. A progress event field
of the wrong type reads as 0, `""` or `{}`. Importing `mosaic.core.pipeline.graph` binds
its public names on access. A status read leaves pandas, cv2 and av unloaded.
New in the library: `RunStatusWire`, `RequestStatusWire`, `StepStatusWire`,
`FailedEntryWire`, `RecordedErrorWire`, `RequestVerdict`,
`FAILED_ENTRY_SAMPLE`, `run_status_wire`, `request_status_wire` and
`recorded_error` in `mosaic.core.pipeline.graph`; `AttemptOutcome`,
`attempt_outcome`, `EntryErrorRecord`, `ProgressEventRecord` and
`read_entry_errors` in `mosaic.runlog`; and `progress_done` and `progress_total`
on `StepAttempt`. `read_entry_errors` returns an `EntryErrorPage` (`items`,
`total`, `has_more`), each record gives the blob's `error_type` and `message`,
and a `limit` below 1 raises `ValueError`.

**`mosaic pipeline list` lists a dataset's pipeline requests, and `mosaic runs`
reads a page at a time.** `pipeline list` prints the requests newest first, each
with its recipe digest, owner, submission time, step count, status and verdict.
`--json` prints `RequestPageWire` (`items` and `next_after`). `mosaic runs
--limit N --after ID` reduces only the run-logs that one page reads. Under
`--json` a paged `runs` prints an object, `items` and `next_after`. Without
`--limit` and `--after`, `runs` prints the same array as before. In both verbs,
`--after` takes the previous page's `next_after`, and a request or attempt
created after that page was read leaves the next page unchanged. New in the
library: `list_requests`, `request_summary`, `rollup_verdict`,
`RequestSummaryWire` and `RequestPageWire` in `mosaic.core.pipeline.graph`, and
`list_runs` and `RunLogPage` in `mosaic.runlog`. `read_runs` keeps its signature
and its result. Importing `mosaic.core.pipeline.graph.store` leaves pandas, cv2
and av unloaded.

**`mosaic runs errors <execution_id>` lists the entities that one attempt
lost.** The report joins each entity with its failure record. It gives the
failures counted across requests, `not_before`, and a retry state of `ready`,
`waiting`, `quarantined` or `unrecorded`. `held_back_by_quarantine` is true when
any entity that the attempt lost is quarantined, listed or not, which keeps its
step back until a request with `allow_partial` proceeds without it. Every lost
entity also leaves the run short, and `allow_partial` answers that shortfall for
a `scope_dependent` step that reads the run. `--json` prints `EntryErrorsWire`,
and `--limit` lists more than the first 20. `mosaic runs` becomes a command
group, listed after the commands in `mosaic --help`. Its listing keeps its
options and its output. New in the library: `entry_errors_wire`,
`EntryErrorsWire`, `EntryErrorWire` and `RetryState` in
`mosaic.core.pipeline.graph`, and `error_summary`, `ErrorSummary`,
`EntryErrorPage`, `read_entry_error_keys` and `ERROR_MESSAGE_LIMIT` in
`mosaic.runlog`. A pipeline step records its attempt on each failure record, as
`last_execution_id`. `to_safe_name`, `from_safe_name`, `make_entry_key` and
`parse_entry_key` are defined in `mosaic.core.entry`, whose import leaves pandas
unloaded, and `mosaic.core.helpers` still exports all four.

**The step-type catalog has an index, and `kpms` is marked restricted.**
`catalog_index()` returns one row per step type of `editor_catalog()` without
its params schema, about 30 KB of JSON in place of about 480 KB. A row gives
`name`, `type`, `version`, `category`, `summary`, `lane`, `emits`, the labels of
`requires` and `provides`, `passthrough`, `payload_families`, `unavailable` and
`license_note`. `describe_step_type(name)` returns one `CatalogEntry`, and
raises `StepTypeNotFound`, a `not_found` error, for a name the catalog lacks.
`CatalogEntry` gains `license_note`, which is `None` unless a prerequisite
limits use. A prerequisite declares a limit by implementing `RestrictedUse`
(`mosaic.optional_dependency`), and `kpms` declares that keypoint-MoSeq's
license forbids commercial and fee-for-service use. The catalog lists the note
whether or not the license is accepted. `mosaic features list --json` prints
each feature's index row, keeping `name`, `version` and `category`, and the
plain table adds `lane`, `available` and `restricted`. `mosaic features describe
--json` keeps its keys and adds `summary`, `requires`, `provides`,
`unavailable`, `license_note` and `lane`. `mosaic pipeline catalog --json` adds
`license_note` to each entry.

**`mosaic preview` reads one entry's table of a feature run or a tracks
variant.** `preview_artifact(ds, ref, entry, *, columns, limit)` in
`mosaic.core.pipeline.preview` returns an `ArtifactPreview`: the parquet
footer's columns, `n_rows`, `frame_min` and `frame_max`, the first `limit` rows
(20 by default, at most 50), and the min, max, mean and NaN-or-null fraction of
each numeric column read. A column is typed `int`, `float`, `text` or `other`,
rows are positional in the order of `read_columns`, and a non-finite float is
`null`. `ref` is a `FeatureRunRef` or a `TracksVariantRef`, and `preview_ref`
reads one from the address that `mosaic inventory` prints. The preview takes no
lock, converts nothing and writes nothing. An unindexed entry or an absent file
raises `PreviewNotFound`, a `not_found` error, an indexed file that is not a
readable parquet raises `PreviewUnreadable`, a `conflict` error, and a malformed
ref, an unknown column or a limit out of range raises `PreviewInvalid`, an
`invalid` error. The statistics are read one column and one row group at a time,
and an integer column's min and max are exact.

**`read_parquet_column_names` and `output_n_rows` moved** from
`mosaic.core.pipeline.writers` to `mosaic.core.pipeline.parquet_reader`, which
holds every footer read.

**`mosaic describe` summarizes a dataset.** `dataset_summary(ds, *, found)` in
`mosaic.core.dataset_summary` returns a `DatasetSummary`: the manifest's name,
`uuid`, on-disk `manifest_version`, notes, tags, libraries and continuous
groups; the counts of sequences with a tracks table, indexed videos, tracks
variants, feature runs and trained models; the tracks tables per schema; and
the indexed videos per frame rate. A count is `null` for an artifact kind that
the inventory `found` did not report. Without `found` the summary reads an
inventory of `SUMMARY_KINDS` itself, and the CLI passes
`mosaic.tracking.dataset_inventory`, which reports models. The summary writes
nothing.

**A manifest's top-level `managed_by` key names the service that manages the
dataset.** `DatasetManifest.managed_by` returns its value, read from the
preserved keys, and `DatasetManifest.is_managed` whether it is non-empty. The
summary reports both, as `managed_by` and `api_managed`. The format version is
unchanged.

**`discover_datasets(root, *, max_depth=3)` in `mosaic.core.dataset_discovery`
finds the datasets below a directory** by their manifests and returns each as a
`DiscoveredDataset` with its manifest path, `uuid` and `name`, or the error of a
manifest that does not read. The walk follows symbolic links once and passes over
a directory it cannot read. It does not enter a hidden directory, or a directory
of a dataset named as one of its roots, such as `features` or `_tracking`.

**Opening a dataset and reading its inventory leave cv2 and av unloaded.**
`mosaic.core.media` and `mosaic.core.media.preprocess` bind their public names on
access, and `from mosaic.core.media import MultiVideoReader` keeps working.
Importing `mosaic.core.dataset`, `mosaic.core.pipeline.inventory` or a leaf of
`core.media` used to load both through the two package `__init__` files. Reading
any public name of `mosaic.core.media.preprocess` registers every built-in step in
`MEDIA_STEPS`. Importing `mosaic.core.media.preprocess.registry` alone no longer
does. An inventory read still loads pandas.

**A plan has a fingerprint, and a submission can require it.**
`plan_fingerprint(plan)` in `mosaic.core.pipeline.graph` digests the dataset's
manifest `uuid`, the recipe digest and, per step, its `run_id`, status, coverage
counts, drift count and asked entries. A new feature run or tracks entry
changes it. `PlanWire` gains `fingerprint`, which `mosaic pipeline plan --json`
prints, and the plain listing prints it on a first line, `plan <fingerprint>`.
`submit_request(..., expect_plan=)` and `mosaic pipeline submit --expect-plan`
raise `PlanChanged`, of kind `conflict`, before writing the recipe or the
request, when the plan resolved at submit has another fingerprint. `mosaic pipeline submit --json` gains
`plan_fingerprint`. `Plan` gains `dataset_uuid`. `asked_of` moved from
`mosaic.core.pipeline.graph.step` to `mosaic.core.pipeline.graph.plan`, and
`from mosaic.core.pipeline.graph import asked_of` keeps working.

**A submission reports the open requests of its recipe over its entries.**
`open_requests_matching(base_dir, recipe_digest, scope)` in
`mosaic.core.pipeline.graph` returns the ids of the requests of one recipe whose
scope overlaps *scope* (`Scope.overlaps`) and whose rollup is `running`, in
descending id order, which is creation order for ids that `submit_request` mints.
A request whose steps have not started counts as open. A feature runs without a
claim. Two such requests that run at once both compute it. A request file that
cannot be read is skipped with a warning. `submit_request` reports them as
`SubmittedRequest.duplicates`. `mosaic pipeline submit` and `mosaic pipeline run`
warn on stderr, and `submit` prints them under `duplicates` with `--json`.
`submit_request(..., refuse_duplicates=True)` and `mosaic pipeline submit
--refuse-duplicates` raise `DuplicateRequest`, of kind `conflict`, before writing
the recipe or the request. The check and the write of the request run under one
lock, `.mosaic/pipelines/requests/.submit.lock`, so two submissions on one mount
cannot both pass it.

**`mosaic pipeline run --request <id>` drives a submitted request, and
`--detach` runs the driver in the background.** The driver runs each unfinished
step as `mosaic run --graph-request` in a process of its own, in dependency
order, and submits nothing. Its steps write their output to
`.mosaic/drivers/<id>.log`, never to the command's own streams. A finished step
is skipped, and running the request again resumes it. A failed or refused step
ends the run, and the command exits 1. SIGTERM or SIGINT forwards SIGTERM to the
running step, records every step without a terminal record as `cancelled`, and
exits 130. `--detach` starts the driver in a new session, which outlives the
command, and `--json` prints `request_id`, `driver_pid` and `log_path`. The
driver holds a lease, `.mosaic/drivers/<id>.lease.json`, which it refreshes
every 10 s, which names the step whose process runs, and which it deletes when
the request ends. A running request whose lease names a process gone from this
host, or was not refreshed for 60 s, and none of whose step processes may still
run, reads `orphaned` in `mosaic pipeline status` and `pipeline list`, and is
not open to `--refuse-duplicates`. A step process counts on this host only when
it began by the start that its run-log records, so a pid reused after a reboot
does not. A second driver of a request with a live lease, or of a request with a
step process still running, is refused as a `conflict`, and so is a driver whose
lease another took over while it ran. A lease refresh that fails is reported on
standard error and retried, and a driver whose lease has gone unrefreshed for
30 s stops before its next step with `LeaseNotRefreshed`, a `conflict`. A run-log
that a resumed attempt appended a second `started` event to reports the
counters, the progress and the entry errors after that event, so the entities
that the dead process lost are not counted twice. `--recipe` is optional now, and exactly one of `--recipe` and
`--request` is given. New in the library: `run_request`,
`start_detached_driver`, `RequestRun`, `DetachedDriver`, `StepStillRunning`,
`record_step_ended`, `request_verdict_of`, `DriverLease`, `DriverRunning`,
`LeaseKeeper`, `LeaseLost`, `driver_alive`, `read_driver_lease`,
`refuse_live_driver`, `take_driver_lease`, `release_driver_lease`,
`LeaseNotRefreshed`, `live_step_process`, `StepProcess` and their paths in
`mosaic.core.pipeline.graph`, and `host`, `pid` and `started_at` on
`StepAttempt`; `record_exited_attempt` in `mosaic.runlog`; and
`create_exclusive`, `parse_instant`, `process_running` and
`process_running_since` in `mosaic.core.pipeline.markers`. `create_exclusive`, and so
`try_create_inflight`, publishes the file whole through a hard link, so a reader
never finds an in-flight marker or a lease created and still empty. `step_argv`
takes a command of several words as `program`.

**`mosaic cancel --request <id>` cancels a pipeline request.** A request whose
driver runs on this host receives SIGTERM through its lease, and the driver
stops its running step and records the others `cancelled`. Without a running
driver, each running step receives SIGTERM, a step whose process has exited is
recorded `cancelled`, and so is each unstarted step. A pid that names a process
begun after its attempt started, as after a reboot, is not signalled, and the
attempt is recorded `cancelled`. A request whose steps a queue dispatches is not
one this cancels: a step that the queue starts afterwards records its own ending
after the recorded `cancelled`. A request whose driver or a running step is on
another host is left as it is, and the command exits 1. Exactly one of
`--execution-id` and `--request` is given. Under `--json`, `mosaic cancel
--execution-id` adds `outcome` (`signalled`, `recorded`, `ended` or
`other_host`), `host` and `message` to its keys, and `pid` to an attempt that
had already ended. A failure to signal and an unknown attempt print the error
envelope. The refusal of a process on another host now reads "a cancel signals
processes on this host only". New in the library: `cancel_attempt`,
`cancel_request`, `AttemptCancel`, `RequestCancel`, `CancelOutcome`,
`AttemptNotFound`, `RequestNotFound` and `CannotSignal` in
`mosaic.core.pipeline.cancel`.

**`mosaic.agent.mcp` declares the tools an MCP client calls, and answers them
from the library.** `mosaic.agent.mcp.spec` declares fifteen tools, each with a
description for a model, an input and an output model, annotations and the
conditions under which it asks the user to confirm. It imports no MCP SDK and
neither pandas, cv2, av, the feature library nor `mosaic.tracking`.
`LocalBackend` in `mosaic.agent.mcp.local` serves the datasets of an allowlist
by manifest `uuid`, opened without creating roots, and returns every failure as
the error envelope. `submit_pipeline` requires the fingerprint of a current
plan, starts the request's detached driver, and refuses until confirmed when a
step runs on a GPU lane, trains, tracks or infers, or is asked for more than 100
entries, when `allow_partial` or `bind` is set, when the submission covers the
whole dataset, or when a request of the recipe over an overlapping scope is
open. `cancel_request` asks to confirm when a running step loses its work. A
dataset whose manifest names `managed_by` refuses both unless the backend was
built with `allow_managed`. `ArtifactKind`, `ArtifactStatus` and their value
tuples and guards are defined in `mosaic.core.pipeline.artifact_kinds`, which
imports the standard library only, and `mosaic.core.pipeline.inventory`
re-exports them. `count_cell` in `mosaic.core.pipeline.tracks_index` reads a
count cell of the tracks index, blank as `None`. `load_request` and
`list_requests` raise `RequestUnreadable`, a `ValueError` with reason
`request_unreadable` naming the request and its file, for a request file that
is not valid JSON or not a valid request, and `read_request` in
`mosaic.core.pipeline.cancel` reads a request or raises `RequestNotFound`.

**`mosaic agent serve` serves mosaic's tools to an MCP client over stdio.** It
needs the new `mcp` extra (`pip install "mosaic-behavior[mcp]"`), which `all`
does not include. The server lists the fifteen shared tools, each returning
structured content that validates against its output schema and a one-paragraph
summary, and reports a failure as an error result with the error envelope. A
tool refused with reason `confirmation_required` asks the user through form
elicitation when the client declares it, and then ignores a `confirm` that the
model passed. The answer confirms only a call with the arguments the user was
shown. Otherwise the tool refuses until the call is repeated with `confirm:
true`. A declined confirmation returns reason `confirmation_declined`.
Resources: `mosaic://guide`, `mosaic://catalog`, `mosaic://catalog/{name}`, and
per dataset `manifest`, `inventory{?kind,status}`, `recipes/{digest}`,
`requests/{rid}`, `runs/{eid}`, `runs/{eid}/log{?tail}` and
`artifacts/feature/{name}/{run_id}/params` under `mosaic://dataset/{uuid}/`.
Prompts: `build_pipeline`, `diagnose_dataset`, `explain_request`, `compare_runs`
and `summarize_dataset`. The server serves the datasets named by `--dataset` and
by a YAML `--config` file (`datasets`, `discover`, `allow_managed_writes`), and
`--allow-managed-writes` lets it change a dataset whose manifest names
`managed_by`. `mosaic agent install --mcp [--dataset PATH]` writes the `mosaic`
entry of the project's `.mcp.json` and keeps its other servers. New in the
library: `ToolSpec.input_schema` and `ToolSpec.output_schema`,
`MAX_SCHEMA_BYTES`, `CONFIRMATION_DECLINED` and `confirmation_declined` in
`mosaic.agent.mcp.spec`; `LocalBackend.dataset`, `LocalBackend.catalog`,
`ToolFailure`, `answer` and `discovered_manifests` in `mosaic.agent.mcp.local`;
the modules `config`, `prompts`, `resources`, `summaries` and `server` of
`mosaic.agent.mcp`; and `MCP_CONFIG`, `MCP_SERVER_NAME`, `mcp_server_entry`,
`with_mcp_server`, the `mcp_datasets` argument of `install_agent_files`,
`Installation.mosaic_command` and `Installation.interpreter_command` in
`mosaic.agent`.

**A step-type search ranks its matches.** `search_step_types` and the new
`mosaic features list --query TEXT` rank a step type first when its name is the
query. Next come the names whose words each query word equals or begins, then
the names that contain every query word, and last the step types matched partly
or only by their summary or category. Within one of these, a name ranks higher
with more words that equal a query word or its plural, so `track` lists `tracks`
before `track-subsample`. Case, spaces, hyphens and underscores are alike, so
`speed_angvel` finds `speed-angvel`. Each word of a hyphenated query now matches
on its own. `per-frame` used to need that text, and now needs `per` and `frame`
anywhere in the name, summary or category. `search_step_types` used to list its
matches by name, so `speed` listed `nn-delta-bins` before `speed-angvel`. A
search cursor records the ranking. Without a query, both list by name as before.
New in the library: `search_catalog` and `CatalogMatch` in
`mosaic.core.pipeline.graph`.

**[docs/agents.md](docs/agents.md#tools-for-an-mcp-client) documents the MCP
server**: its installation, its registration in Claude Code and Claude Desktop,
the datasets it serves, when it asks to confirm, the operations it leaves to
the user, and the values its tools send to the model provider. The
installation page lists the `mcp` extra.

**Identifiers that move.** `extract-templates` and `extract-labeled-templates`
move to 0.3, `arhmm` to 0.2, `temporal-stack` to 0.5, `xgboost` to 0.2,
`lightning-action` to 0.3 and `global-scaler` to 0.2. Their run ids move on every
dataset, with or without `nn_id`. The `columns` field enters the hashed params of
the first four even when unset, and their digest moves as well as their version.
The other two and `global-scaler` move the version segment only. `xgboost` and
`lightning-action` move because a templates reference that resolves to an
`extract-labeled-templates` 0.2 run would otherwise fit other columns under the
same run id. A step reading one of these outputs hashes its run id, and its
digest moves too: the t-SNE step of the plan golden moves from `0.4-9ef3a62a39`
to `0.4-3f5b267c0b`. TRex tracking runs move to `trex.0.3`, as the TRex entry above
describes, and a feature computed from one moves with it.

## 0.16.0: every feature declares its columns, an editor reads the pipeline graph, and global fits skip non-finite rows

**Every registered feature declares the columns that it reads and writes.**
`requires` names the columns that `fit` and `apply` read from the merged input,
and `provides` the columns of the output. Both are class attributes beside
`emits`, written with the references of `mosaic.core.pipeline.column_contract`: a
column by name, by a params field or by a template over the params, a prefix
family, `AnyOf`, `Keypoints`, `Payload`, `Derived` and `When`. `run_feature`
checks each entry's merged frame before `fit` and `apply`. An entry that lacks a
column fails with `MissingInputColumns` through the per-entry error path, in one
message form for every feature. A feature registered outside mosaic may declare
neither, and validation lists its steps as unchecked.

**Recipe validation checks each step's columns.** It propagates, with no
dataset, the columns that each step's output is guaranteed to contain and the
columns that it may contain. A required column absent from every input is a
problem naming the providers readable by the step. A column that an input may
contain is a caution, and a caution does not refuse a run.
`ValidationReport.unchecked` lists the steps whose feature declares no
`requires`, and the CLI prints them on one line.

**A pipeline editor reads the graph as JSON.** `mosaic.core.pipeline.graph.wire`
defines the shapes. The CLI's `--json` output and mosaic-api's responses are
these models dumped.

- `editor_catalog()`, and the new `mosaic pipeline catalog`, list every step type
  that a recipe may run: its declaration, its params JSON Schema, the params
  fields that accept a step reference, and `unavailable` when this installation
  cannot run it.
- `validation_report(document)` returns every problem, caution and unchecked
  step of a document that need not parse.
- `attach_candidates` returns the step types that may be added below a step.
  `input_candidates` returns the earlier steps that may become an input of a
  step. `insert_candidates` returns the step types that may be inserted between
  a step and the steps whose first input reads it. A refused candidate names its
  reason.
- `plan_wire(plan)`, which `mosaic pipeline plan --json` prints, tags each reason
  by kind and bounds the missing entries to a sample.
- `request_verdict` is the rule of `request_rollup`, for a control plane that
  ends an attempt before its run-log is written.

**A plan refuses a recipe that the dataset cannot run.** `plan_pipeline` raises
`RecipeRefused`, a `RecipeInvalid` that contains the plan and its problems
(`Plan.problems`, `PlanWire.problems`). Each problem is placed where the recipe
would change:

- a time filter on a dataset without `meta.fps_default`, at
  `run.filter_start_time` or `run.filter_end_time`, where a bare `ValueError` was
  raised;
- a required column that the tracks tables of a step lack, read from their
  parquet footers, as `ANGLE` on `mosaic_v1` tracks;
- two inputs of one step that resolve to one run only on the dataset.

A queued step refused when it re-plans at its start raises
`RecipeRefusedAtStep`, with the new `RefusalReason` `recipe_refused`, and exits
65. `mosaic pipeline plan`,
`submit` and `run` report a refusal and exit 1.

**A feature declares its prerequisites beyond the base install.** Its
`prerequisites` tuple of `OptionalModule`, `KpmsLicense` and `KpmsEnvironment`
is evaluated, without importing the packages, into `Declaration.unavailable`: a
sentence naming what to install or enable. Validation reports it at the step's
`feature`, and `attach_candidates` refuses the feature with it.
`movement-smooth`, `movement-filter-interpolate`, `feral`, `lightning-action`,
`kpms` and the three identity models declare theirs.

**The global fits skip non-finite rows.** A `speed-angvel` step with `step_size`
writes NaN on each sequence's edge rows, and `global-kmeans` raised
scikit-learn's "Input X contains NaN" on templates sampled from them.
`extract-templates` now samples only rows finite in every template column, and
`template_provenance.parquet` gains a `dropped` column. `global-kmeans`,
`global-ward` and `global-tsne` fit on their finite templates, the rows that
their apply reads, and the SMOTE path of `xgboost` synthesizes from the finite
rows. The farthest-point template selection compares two rows over the columns
finite in both, and takes each row once.

**Identifiers that move.** `extract-templates` and `extract-labeled-templates`
move to 0.2, the version segment only. A step reading their output hashes their
run id, and its digest moves too: the t-SNE step of the plan golden moves from
`0.4-d3058395ad` to `0.4-9ef3a62a39`.

**Features that read or write differently.**

- `approach-avoidance`, `pair-position` and `orientation-rel` accept a feature
  output beside the tracks, and read `heading`'s `ANGLE` from it.
- `ffgroups-metrics` declares `emits` `"individual"`, for the row per id and
  group size that it writes.
- `frame-aggregate` and `collective-motion-metrics` aggregate a table ordered by
  its time, where pandas raised "cannot insert time, already exists".
- The color path of `interaction-crop-pipeline` asks for NVENC, then SVT-AV1,
  then OpenCV's writer, where a build without `av1_nvenc` failed the feature.

**The toolkit does not own a params field.** The catalog lists every params
field, `filter_expr` and `egocentric-crop`'s `output_root` among them. A control
plane setting a field itself removes it from the schema that it serves, and
refuses it in a recipe, as mosaic-api does.

**New API.** `MissingInputColumns` and the reference types of `column_contract`;
the wire models and `editor_catalog`, `read_recipe`, `validation_report`,
`input_candidates`, `insert_candidates`, `resolved_columns`, `resolved_levels`,
`plan_wire`, `request_verdict`, `RecipeRefused` and `RecipeRefusedAtStep` in
`mosaic.core.pipeline.graph`; `OptionalModule`, `Prerequisite` and `unmet` in
`mosaic.optional_dependency`; `BOOKKEEPING_COLS` and `NON_PAYLOAD_COLS` in
`mosaic.core.pipeline.types`; `read_parquet_column_names` in
`mosaic.core.pipeline.writers`; and `mosaic.core.narrowing`, where
`is_str_mapping` moved from `mosaic.core.pipeline._utils`.

## 0.15.0: an H.264 copy of an entry needs no step, and a control plane can own a tracker's model

**A `preprocess` variant with no steps and `codec: "h264"` is an H.264 copy of its
source.** It holds every frame of the entry media, for a tool whose reader lacks
AV1, such as Lightning Pose's DALI reader. A step-less AV1 variant is still
refused, because it is the entry media itself. No identifier moves.

**A tracker's parameters can be narrowed by a control plane.** mosaic-api sets a
tracker's model, its `media` and its execution knobs itself, and removes those
fields from the subclass of the op's parameters that it exposes. `SleapParams`'
device check no longer requires its field, and `MediaInputParams`' frame-window
check passes a subclass without `media`.

**New API.** `TrainingProvenance.keypoint_count`, the keypoints a pose model
predicts per instance, read from the `kpt_shape` of its prepared `data.yaml`.
`as_json()`, and so `mosaic models provenance --json`, carries it as
`keypoint_count`.

## 0.14.0: the Ultralytics runner reads an entry's files, a caller can ask what an entry needs, and six extras are retired

This release carries every section below it down to 0.13.0.

**The Ultralytics runner reads an entry's files, and nothing is joined or
exported for it.** Ultralytics tracking, `infer-pose` and `infer-points` hand
their runner an entry's files in order, which it reads on one frame axis: the
clips, at any mix of frame rates, and the chunk files of an imgstore whose chunks
are video. `export-joined` no longer runs for these three. `export-store` runs
only for a store whose chunks are images, raw arrays, or Bayer or YUV data, or
whose chunks a probe finds disagreeing with the store's index. No run identifier
moves, and output tracked from a join or an export is reused.

**A tracks row from `infer-pose` or `infer-points` over a store names
`media_raw`.** `consumed_source_roots` names the store, as a tracker's row
already did, where it named the export under `media`.

**A caller can ask what an entry needs before a tool reads it.**
`required_media_ops(ds, *, kind, entries=None)` in
`mosaic.tracking.common.tool_input` returns one `MediaRequirement` for each
entry that `kind`'s run would refuse. It carries the entry, a `cause` from the
closed `MediaRequirementCause` set (`no_join`, `superseded_join`,
`several_joins`, `unidentified_clips`, `store_export`, `unjoinable`), the `op`
that meets it, `reencode` for a join, and `reason`, the run's own refusal text.
It makes the run's checks without probing a file. `TrackingRoot.reads`
(`one-file`, `entry-files`, `in-process`) declares how each tool reads an entry.

**Lightning Pose is refused an AV1 file at once.** `ToolDecoder.never_reads`
declares the codecs that a tool's reader decodes in no environment. Lightning Pose
declares AV1, which DALI's reader decodes on no GPU, so an AV1 file is refused
with the H.264 remedy before Lightning Pose's environment starts, where a DALI
decode test used to run first. `MOSAIC_ALLOW_TOOL_CODECS=av1` still hands it over.
A caller building Lightning Pose's input reads the set to make an H.264 variant.

**Names moved or added.**

- The runner's `TrackRequest` and `InferRequestBase` replace `video_path` and
  `media_facts` with `sources`, a list of `SourceFile`. The runner ships inside
  mosaic, so no other program builds these.
- New: `entry_runner_sources`, `ToolFile`, `request_sources`, `source_windows`,
  `readable_chunks`, `NativeStore.chunk_spans`, `required_media_ops`,
  `MediaRequirement`, `MediaRequirementCause` and `ToolDecoder.never_reads`.

**Six extras are retired.** `recommended`, `identity`, `localizer`, `gpu`, `pose`
and `polo` are no longer declared. pip warns about an unknown extra and installs
the base, with no torch, so replace each in a saved command:

- `recommended` with `all`;
- `identity`, `localizer`, `pose` and `polo` with `deep-learning`;
- `gpu` with `faiss`.

### A codec refusal exits 65, and a cancel is recorded as cancelled

**A tracker's codec refusal is a refusal.** When a tracker refuses to hand its
tool a file whose codec the tool's environment does not decode, `mosaic run`,
`mosaic track` and `mosaic pipeline run` exit 65 (`REFUSED_EXIT_CODE`) with the
reason in `error_json`, where they exited 1 with a traceback. The reason,
`undecodable_codec`, joins the closed `RefusalReason` set. The refusal comes
when the tracker reaches the entry. Earlier entries of the run may already be
published. `mosaic pipeline run` exits 65 for every refusal, a
`coverage_shortfall` included, where it exited 1, and prints the refusal JSON
under `--json`.

**A cancel ends an attempt `cancelled`.** A tool killed on a cancel was
recorded as a failed attempt, and a transcode or preprocess entry that a cancel
ended as a lost entry.

**Names moved or removed.**

- `REFUSED_EXIT_CODE` and `RefusalReason` are in
  `mosaic.core.pipeline.refusal`, and `mosaic.core.pipeline.graph` no longer
  exports them.
- `ToolCodecError` moved from `mosaic.tracking.common.tool_input` to
  `mosaic.core.pipeline.tracking_roots`.
- `TrackingRoot.joins_sources` is removed, because mosaic joins a multi-clip
  entry into one file for every tracker.

**New on disk.**

- `pose_id` and `pose_name` on the prepared-data index: the pose the annotation
  sets were narrowed to, as provenance.
- `observed.models` in a tracks variant's `params.json`: the models that made
  the variant, kept as a union across the runs that wrote it.
- `tracks/<variant>/params.json.lock`, the lock beside that record, which is
  created once and never removed, as every index lock is.

**New API.** The op declaration `model_reference`, and `resolve_op_model`,
`delete_trained_model`, `tracks_made_with`, `join_needs_reencode` and
`narrowed_pose`. `MissingJoin` gains `cause`, one of the closed
`MissingJoinCause` set (`no_join`, `superseded_join`, `several_joins`,
`unidentified_clips`). A caller can name the remedy from it without reading the
message. For `unidentified_clips` that remedy is `mosaic reprobe-media --apply`
before the join. The error behind it, `EntryJoinMissingError`, is a
`JoinedExportMissingError` with the same `cause`.

### The frame-axis check compares the frames each tool read

**The tracks index gains a `frames_read` cell, and the frame-axis comparison
reads it instead of a table's last frame.** A table's last frame is the last
frame an animal was seen in. A recording that ended with nobody in view read as
a short axis. `frame_axis_mismatches()`, the bridge's `frame_axis_mismatch`
run-log event and `mosaic measure-tracks` now compare how many frames the tool
read with `media_frames`, the frames it should have read. `media_frames` is now
recorded for every run that read its whole entry, one clip included, and for a
media variant that keeps every source frame. No identifier moves and no table
changes.

Names moved with the meaning: the run-log event's `tracked` field is `read`,
`FrameAxisMismatch.tracked` is `read`, and the `tracked_frames` key of `mosaic
measure-tracks --json` is `frames_read`. That command also reports
`frames_read_measured`.

The Ultralytics run index's `n_frames` is the frames the runner read on every
run. A run that reused its tracking recorded the frames with a detection
instead, and now reads the count from the response the runner left beside its
predictions, or keeps the count its row records when that response is gone.

**A TREx table short by its known tail loss is reported apart from a mismatch.**
TREx never reads the frames its decoder holds back to reorder at the end of a
file, and reads one fewer when the container omits a frame count. Measured
with TREx 4b4860187e on 26 files from 60 to 6,000 frames and on joins of three
clips, that is 2 frames of an H.264 or HEVC file with B-frames, 1 with one
B-frame, none of an AV1 file or of one without B-frames, and 1 more in Matroska.
The `trex` tracking root declares the loss as that rule of the file
(`TrackingRoot.tail_loss`). Each tracks row records in a new `known_tail_loss`
cell what the rule gives the file TREx read, from the header of the source its
`.pv` records. A `.pv` made from several files is allowed none, because TREx
loses frames at every boundary. So is a row of a `trex.0.1` run of several clips
whose `.pv` is swept. The TREx run index row of that run counts and lists the
clips it handed TREx. A row whose file's header was not read is allowed the most
TREx loses on any file, 3, and every report says so. A shortfall within the
allowance is a `frame_tail_short` run-log event, counted as
`entries_frame_tail_short` on the snapshot, named under
`extra["frame_tail_short"]` on the inventory record, and listed by
`frame_tail_shortfalls()` and under `frame_tail_short` in `mosaic measure-tracks
--json`, with the frames `allowed` and whether the allowance comes from the
file's header (`allowance_known`). A larger shortfall, an overshoot, and any
shortfall of another producer stay a `frame_axis_mismatch`. A count cannot show
that the missing frames are at the end, and each report says so. `mosaic
measure-tracks` fills `known_tail_loss` for older rows in a fourth pass,
`backfill_known_tail_loss`, and its JSON adds `known_tail_loss_measured`,
`known_tail_loss_cleared`, `known_tail_loss_not_established` and
`known_tail_loss_unregistered`. A row whose media has changed since its run
keeps its loss, because the file at the path its `.pv` records is then not the
one TREx read.

A row written before this change has no `frames_read`, and is not compared until
`mosaic measure-tracks --apply` fills it from what its run left on disk: the
`.pv` of a TREx conversion, the response the Ultralytics runner wrote for the
tracker and for `infer-pose` and `infer-points`, or a Lightning Pose table.
SLEAP records no `frames_read` at all, and its tables are not compared. Nor are
`infer-localizer` tables published before this change, whose runs left nothing
on disk that tells.

**`mosaic measure-tracks --apply` now rewrites `media_frames` and `frames_read`
to what the rule gives each row.** An earlier `--apply` filled `media_frames`
for runs under a frame window and for converted tables, which the rule leaves
blank. Such a cell beside a filled `frames_read` reads as a mismatch that is
not there. The pass clears those cells and rewrites a count that disagrees with
the rule. A row whose run cannot be established keeps its value: an unmounted or
moved media root, a lost variant record, media changed since the run, or files
the run left that are gone. So does a tracker row whose op is not registered,
because the process has not imported `mosaic.tracking`. That row is reported
apart as unregistered. `backfill_media_frames`, `backfill_frames_read`,
`Dataset.measure_media_frames` and `Dataset.measure_frames_read` return a
`CellBackfill` of the rows written, cleared, not established and unregistered,
in place of a frame of the rows filled, and `mosaic measure-tracks --json` adds
`media_frames_cleared`, `media_frames_not_established`,
`media_frames_unregistered`, `frames_read_cleared`,
`frames_read_not_established` and `frames_read_unregistered`. The
`media_frames` pass reads the media index, the sequence projection and each
variant's record once for all its rows, and the `known_tail_loss` pass reads the
sequence projection once. These three passes take the tracks-index lock only to
write. A producer publishing during a pass no longer waits for it, and a row
published while a pass runs keeps the values it was published with.

### Inference tables are timed in seconds and numbered by source frame

**`infer-pose` and `infer-points` re-address from `0.3` to `0.4`, and
`infer-localizer` from `0.2` to `0.3`.** The version is a visible segment of the
op run and tracks variant identifiers and is not hashed. Tables written under
the older versions keep the identifiers they have. Re-run such a table where its
`time` column is read, or its `frame` column after a run with a frame window.

Two columns changed meaning. No model runner reports a time, and the bridge
filled `time` with frame numbers. A table from one clip had frame numbers there,
while a table from several clips was retimed into seconds. Every table's `time`
is now in seconds, each frame timed at the rate of the clip it came from. Under
`start_frame` or `frame_step`, a row's `frame` was its place among the frames
that the model read. A run over frames 5, 7 and 9 of the video numbered its rows
0, 1 and 2. It is now the frame that the model read, as a tracker's is. A run
without a frame window numbered its rows by the source frame already.

### A table from several clips is timed by each clip's rate

**A SLEAP, Lightning Pose or Ultralytics entry of several clips is tracked again
on its next run, with no `--overwrite`.** A table of such an entry made before
this change may cover only its first clip. One that covers every clip times each
frame at the first clip's rate, which is wrong when the clips were recorded at
different frame rates. Their markers record the first clip's identity alone.
The reuse gate of these trackers now compares the whole clip set, the ordered
composition of the clips' identities, and the next run replaces the table. An
entry of several clips of which one lacks a content identity is refused
instead, until `mosaic reprobe-media --apply` mints one. TRex tables were
already timed by each clip, and the inference ops predict again on every run.

An entry of several clips that includes an imgstore recording is refused before
any tool runs, for the four trackers, `infer-pose` and `infer-points`. Each
hands its tool one file, and `export-joined` does not join stores.
`infer-localizer` reads stores itself and refuses them only at different frame
rates. Either refusal names a `preprocess` command that makes a media variant of
the entry, a trim over all of its frames, to name with the `media` parameter.
Two stores whose estimated rates differ by at most 5 parts in 10,000, such as
30.0 and 30.002 fps, are one rate measured twice, at any length. The store
reader reads them as one axis, and a table read from them, directly or through a
media variant, keeps the columns that one rate computes.

## Unreleased — every inference table carries a body centre, and three inference identifiers move

**`infer-pose`, `infer-points` and `infer-localizer` re-address: `0.2 → 0.3`,
`0.2 → 0.3` and `0.1 → 0.2`.** The version is a visible segment and not a hash
term, so nothing is re-derived and existing runs keep the names they have. But
**tables written under the older versions carry no `X`/`Y` at all and should be
re-run**: nothing that reads a body centre can use them, and the bump is what
keeps a variant directory from holding both shapes under one identifier.

**All three inference ops were writing `mosaic_v1` tables without the two
columns that schema requires.** Each declares `output_schema="mosaic_v1"`, which
requires `X`/`Y` and defines them as the individual's body centre; none of them
wrote the pair. `infer-pose` emitted keypoints and no centre, while
`infer-points` and `infer-localizer` emitted the centre under the lowercase
`x`/`y` their raw prediction tables use. The bridge validated with
`strict=False`, where a missing *required* column is printed rather than raised,
so the report went out under a line reading `completed` and the table was
written and indexed. Downstream that is not an incomplete table but a silently
useless one: the overlay's `centroid_cols` yields `None`, `nearest-neighbor` and
the social-force chain find no column, and `egocentric-crop` and
`interaction-crop-pipeline` fall back *to* the centre that is missing.

The bridge now derives it — the mean of the detected keypoints for a pose model,
which is what every tracker bridge already did and what a midline skeleton's
centre is by construction; a rename for the two producers that reported the
position already. The coercion stays at the bridge: the predictions parquet
beside each entry is an audit artifact showing what a detector emitted *before*
schema coercion, and the point columns are a wire contract crossing a subprocess
boundary, so neither had to move. **That one call site now validates with
`strict=True`**, so the shortfall raises instead of printing; every tracker write
path is unchanged, and whether a missing required column should refuse there too
remains a separate question.

**One `keypoint_centroid`, in `mosaic.core.pose_columns`.** It was written out
longhand in five converters and copied into two visualization features, and the
copies had drifted. `pose_column_pairs` moves there from
`core.pipeline.loading` — a converter takes no import from `core.pipeline`, and
routing four of them through it for two functions would have put the pipeline's
loading surface on every converter's import path. **No tracks variant moves**:
the shared rule is the one four of the five converters already applied.

**A CalMS21 conversion no longer loses a frame's body centre to one unlabelled
landmark.** It averaged with a plain `mean` where the others used `nanmean`, so
a single NaN landmark made `X`/`Y` NaN for that frame — indistinguishable from a
genuinely absent animal. Corrected rather than versioned: `nanmean` is what the
column always meant, and standard CalMS21 keypoints are dense, so no published
conversion changes. `interaction-crop-pipeline` gains the matching fix on its
own side, where two independently filtered column lists could average one
keypoint's x against another's y.

## Unreleased — the SLEAP and Lightning Pose training ops can be given a device, and a short run

**No run on disk is re-addressed.** `device` is `HASH_EXCLUDE` on both ops, and
Lightning Pose's newly derived epoch keys are computed inside the trainer, below
`Params`. The golden digests in `tests/data/op_identity_golden.json` do not move,
and a model already trained stays a cache hit.

**`train-sleap --params '{"device": ...}'` works, and means what it means
everywhere else.** Any value but `auto` used to die during Hydra config
composition before a single epoch, because the key was injected bare into a
document that does not carry it. It now takes `auto`, an accelerator family
(`cpu`, `gpu`, `mps`) or a comma-separated list of CUDA indices (`0`, `0,1`),
the spelling `train-pose` and `train-localizer` already use, and translates to
sleap-nn's `trainer_accelerator` plus `trainer_device_indices`. Selecting GPU 1
was not expressible before. An unusable value is refused when the run is
submitted, so mosaic-api answers it with a 422.

**A `sleap_overrides` key needs no `+` prefix.** `train_sleap` compares each
override against the config it just wrote and appends the ones that config does
not carry, leaving an explicit `+` or `~` as written. `data_config.preprocessing.scale`
and `data_config.preprocessing.crop_size` used to fail the same way `device`
did. So did resuming from a `base_model`, which injects
`trainer_config.resume_ckpt_path`.

**`train-litpose` completes below 250 epochs.** `max_epochs` scaled only itself,
while the config carries four keys tied to it, so every short run — every smoke
test — failed, either at `ModelConfig.validate` or, between three and four
epochs, after paying for every epoch with no checkpoint to show. `min_epochs`,
the multi-step `milestones`, `check_val_every_n_epoch` and `unfreezing_epoch`
are now derived from `max_epochs`, and at the template's own 300 they reproduce
the template's own values.

**`TrainLitposeParams.device` reaches the trainer, and its schema no longer
carries `x-mosaic-unwired`.** A client that hid the control because it changed
nothing should now offer it. It names CUDA devices, as a comma-separated list of
indices, through `CUDA_VISIBLE_DEVICES` and `training.num_gpus`. There is no
`cpu` setting and one is refused: Lightning Pose fixes its trainer's accelerator
to `gpu`.

**`train-sleap` refuses two runs it used to accept.** An environment holding
`sleap-nn-train` but not `sleap_nn` — which is what `pip install sleap` without
the `nn` extra leaves, since the console script belongs to the base
distribution. And a `multi_class_` head against a `.slp` whose instances carry
no track, which trained against no classes at all and produced a model that had
learned nothing. Both are decided from one probe of the SLEAP environment, run
after the reuse gate and before the run root is claimed.

**`metrics_path` on a `models/<kind>/index.csv` row holds metrics or holds
nothing.** `train-sleap` and `train-litpose` recorded their `config.yaml` there,
which exists, so the index advertised a metrics path with no metric in it. They
now record sleap-nn's `training_log.csv` and Lightning Pose's
`predictions_pixel_error.csv`, and the empty string when the run wrote neither.

**`mosaic cancel` on an attempt whose process has already exited succeeds.** It
used to exit non-zero having touched nothing, leaving the attempt `running`
forever — and a run-log that never goes terminal is the one state
`inflight_state` reads as neither live nor reclaimable, so the run root stayed
claimed until the marker expired. It now records the terminal `cancelled` event
and reports success. Scoped to that branch: the run-log has one writer, and in
the branch where SIGTERM was delivered that writer is alive.

**`mosaic release --execution-id <id>` is new.** It frees the run roots claimed
by an attempt with no terminal record anywhere to find — one that ran untracked,
or whose run-log never reached the dataset. A claim held from another host is
refused, and one whose process is still running here is refused without
`--force`.

## 0.13.0 — one selector model, a scope that leaves op params, and a request document's key is renamed

**No run on disk is re-addressed.** A selector says which entries a caller
wants and never enters a payload. One entry set asked for five ways therefore
mints one `run_id`, which `tests/test_hashing_rules.py` pins for a scope-free
feature and a scope-dependent one.

**`Request.entries` is now `Request.scope`, and a request written before this
does not load.** Request models forbid unknown fields and `load_request` has no
migration. A `.mosaic/pipelines/requests/*.json` holding the old key therefore
fails validation with pydantic's `extra_forbidden`, and that file is what
`mosaic run --graph-request` and `mosaic pipeline status` read. No migration is
provided, on the same reasoning `TranscodeParams.entry` was removed under. A 0.x
wire key moves in one step rather than growing an alias. A submission whose
steps have finished keeps its results, which are addressed by `run_id` on disk
and reported by the run-logs. Recovery for one still in flight is to resubmit
the recipe.

**One model replaces three loose keyword arguments everywhere.**
`mosaic.core.scope.Scope` holds `entries`, `groups` and `sequences`, and
`entries` excludes the other two rather than intersecting with them. Seventeen
public entry points take `scope=Scope(...)` where they took `groups=`,
`sequences=` and `entries=`: `run_feature`, `load_values`,
`Dataset.run_feature`, `Dataset.drop_entries`, `Dataset.load_id_labels`,
`extract_frames`, `inventory`, `build_manifest`, `IndexCSV.read`,
`IndexCSV.drop_entries`, `yield_sequences`, `narrow_target`, `delete_set`,
`plan_pipeline`, `run_pipeline`, `submit_request` and `intended_scope`.

**A selector that names nothing covers nothing, and only an unset one covers
everything.** `Scope()` is every indexed entry. `Scope(entries=[])`,
`Scope(groups=[])` and a group name that matches no row all resolve to none. A
misspelled group used to read as no restriction at all and measure coverage
against the whole dataset.

**A caller that cannot enumerate a `groups` selector refuses it by name.** Only
an index can list the entries a group covers. `resolve_feature_identity`,
`Dataset.drop_entries`, `delete_set`, `IndexCSV.drop_entries` and `asked_of`
each raise a `ValueError` naming themselves and the `Scope(entries=[...])` to
pass instead, rather than guessing at everything or at nothing.

**`mosaic track --groups X --entries Y` is refused where it used to intersect.**
The two spell one narrowing twice and the message says to give either alone. A
dataset with no media index and an `--entries` beside `--groups` both come back
as a message rather than a traceback.

**`mosaic pipeline plan --json` reports what each step will be asked for.** The
per-step `entries` value used to be the step's own narrowing, which was `[]` for
a step the plan did not narrow. It is now the entries the step will actually
compute, which for an unnarrowed step is the plan's whole scope.

**An op declares how much scope it takes.** `ScopeTakes` is one of `"none"`,
`"any"`, `"at-least-one"` or `"exactly-one"`, and `check_scope_takes` is the
only place a scope refusal is raised. An unset selector, an empty entry list and
a selector that named a group and missed resolve to zero entries and mean three
different things, and each gets its own message.

**No op params model publishes a coverage or a recompute flag, and a client
drawing controls from `Op.Params.model_json_schema()` sees neither.** The
schema held `entries` on eight ops, `entry` and `camera` on `export-store`, and
`overwrite` on six more. All are gone from all seventeen. What a run covers and
whether it redoes the work belong to the attempt, and two attempts differing
only in either are one recipe under one identifier.
`tests/test_op_scope_declaration.py` pins both halves for every registered op.

**No identifier moves for that removal.** Every deleted field was
`HASH_EXCLUDE`, which `Params.identity_dump()` pops before the payload is
hashed.

**Four op params models lose their selector and their `overwrite`.**
`TrackerOpParams`, `_InferParamsBase`, `ExtractFramesParams` and
`ResampleTracksParams` keep their names and base directly on `Params`.
`Op.scoped_params` is deleted. An op step's scope comes from the plan through
`_op_scope`, and `build_op_params` validates a recipe's params as the recipe
wrote them.

**`Op.target`, `Op.plan_identity` and `Op.run` take a `ResolvedScope`, and
`Op.run` also takes `overwrite`.** `run_op` gained keyword-only `scope=` and
`overwrite=`. Anything outside mosaic that subclasses `Op` or calls those
methods positionally must be updated.

**The `transcode` and `export-store` identifiers move, and nothing on disk is
renamed.** Both dropped the sorted source uuids they carried and are now the
recipe hash namespaced: `transcode-<recipe>` and `export-store-<recipe>`. A
derivative is addressed by its own filename and reuse is gated on that plus the
forward link, so neither identifier names a file and no encode is repeated.
Both golden corpora that record a transcode identifier land on
`transcode-49bf3aa578`: the op corpus moves from `transcode-03632a82d2` and
the worked plan from `transcode-816195ccbd`, which covered two entries and so
hashed two source uuids. Both ops now declare `scope_dependent = False`, which
is what the declaration always meant: whether coverage decides the output.
What a run covered still reaches the ledger through the `runs.target` column,
and `export-store`'s label now names the cameras the selector named, which is
the only place a one-camera export differs from a whole-entry one.

**A transcode entry's failure budget now accumulates across scopes.** Attempts
are counted under `(storage_name, run_id, group, sequence)` in
`.mosaic/claims/`, and an op step's `storage_name` is empty, so the run
identifier was what separated one submission's count from another's. Varying
the scope used to mint a fresh `transcode` identifier and start the count
over, which is how an entry could keep failing without ever reaching
`QUARANTINE_AFTER`. One recipe is one counter now: three failures of an entry
quarantine it whichever scope asked for it, and a success under any scope
clears it.

**`mosaic run --kind` takes the scope flags a feature run takes, and refuses a
selector inside `--params`.** `--entries`, `--groups` and `--sequences` are
declared on both arms. The first was refused with `--kind` and the other two
did not exist. `--overwrite` is accepted on `--kind` and on a graph op step,
where both refused it. A `--params` naming `entries`, `groups` or `sequences`
is refused by name. Those keys are fields on no feature and on no op, and a run
accepting one would take a narrowing its own model never validated. A caller
that spelled an op's scope into `--params` — mosaic-api and mosaic-queue both
did — passes the flags instead.

## Unreleased — every parameter says what it means, and ten identifiers move

**Ten identifiers move, and four of them name a directory on disk.** Six name a
tracker run root. The other four belong to `resample-tracks`, whose
`plan_identity` mints its tracks variant from the same dump: every
`resample-tracks.0.1-*` variant directory and tracks-index row on an existing
dataset is renamed. `mosaic reconcile --apply` re-addresses a moved artifact
instead of recomputing it, and registers tracks as one of its three reconcilers.

```
trex/defaults                            8b7a78f4d5 -> 790baf0eff
trex/max-individuals                     126b71ad3a -> 2fdfe5dd15
sleap/single-model                       206c842d1b -> 384a016537
sleap/top-down                           40cf71a844 -> 2fd813de91
litpose/single-model                     5e79836525 -> feac95ad89
litpose/with-overrides                   9d6c0fda6b -> d941098e09
resample-tracks/30fps                    a9d8b3c46d -> 82815cdde7
resample-tracks/30fps-prefiltered        8ba92b08a1 -> ed393a19d9
tracks/resample-variant                  5456f6d608 -> 730bd96918
tracks/resample-variant-other-upstream   69965f347c -> 2fd213e23e
```

**Which media a run covered used to decide what its outputs were called.** A
tracker's `run_id` is minted from its settings dictionary, which names no entry,
and `resample-tracks` minted both its `run_id` and its tracks variant from
`identity_dump()`. Running one recipe over a second group of sequences produced
a second identifier for the same recipe. `groups`, `sequences` and `entries` are
now `HASH_EXCLUDE` on `TrackerOpParams` and on `ResampleTracksParams`. That
exclusion moves the ten digests above.

**Every parameter field a client can set now publishes a description.** 766
fields across 90 parameter models, and 46 more across the seven nested
configuration models those point at, declare their prose through `Declared`, a
marker placed in the field's `Annotated` beside pydantic's own `Field`. `mosaic
features describe`, `mosaic tracking describe` and mosaic-api's `/features`
endpoint all serve `model_json_schema()`. A form that draws a control from the
schema now has a label for every one of those fields.

Three keys are new beside `description`. `x-mosaic-unit` states the quantity's
unit. `x-mosaic-hash-exclude` marks a field the run identity ignores.
`x-mosaic-unwired` states why a declared field reaches no code path, which lets
a client refuse to offer a control that changes nothing.

**A parameter model's schema description is its prose alone, without its field
list.** pydantic copies `__doc__` into the schema verbatim, and the rendered
`Attributes:` section that `help()` reads was landing there too, publishing every
description a second time inside one multi-kilobyte string. A model that
declares no prose of its own now publishes no description at all, where it used
to publish its parent's.

**Four tracker entry points take a parameter model instead of loose keyword
arguments.** `run_trex`, `run_sleap`, `run_litpose` and `run_ultralytics` each
take one model that both the identity and the work read. A setting can no longer
reach the tool while the `run_id` stays put. `run_trex_convert` and
`run_trex_track` take it too, alongside a placement object:
`TREX_ENV.placed(conda_env=..., bin_path=..., display=...)` overrides the
`MOSAIC_TREX_*` variables for one call, and naming one aspect states nothing
about the others. Placement describes a machine, not a result, and reaches no
`run_id`. SLEAP, Lightning Pose and Ultralytics keep `<tool>_conda_env=` and
`<tool>_bin=` keyword arguments.

Two consequences reach a direct call that a `mosaic run --kind ...` submission
never had. A model reference is a string on every tracker now: `run_sleap` and
`run_litpose` accepted a `Path` and take `str`, matching `run_trex` and
`run_ultralytics`. And a mistyped scalar -- `peak_threshold=1` where a float is
meant, `track_window=5.0` where an integer is -- mints the identifier the op
path already minted for that value. One setting used to name two runs depending
on which entry point submitted it.

**`TranscodeParams.entry` is removed, and `entries` is the one selector.**
Parameter models forbid unknown fields, so the singular spelling now raises at
construction. A repeated entry is collapsed, keeping the order the caller gave.

**Three leaf modules hold what every parameter model shares.** `Params`,
`HASH_EXCLUDE` and the declaration vocabulary are `mosaic.core.params`;
`StrictModel` is `mosaic.core.strict_model`; `Entry` and `CameraEntry` are
`mosaic.core.entry`. Two import paths are retired rather than aliased.
`from mosaic.core.pipeline.types import Params` raises, and so does `from
mosaic.core.pipeline.inventory import Entry` -- that module re-exported both
aliases, and every consumer now names the leaf. `Inputs`, `Result`,
`ArtifactSpec`, `InputStream`, `DependencyLookup` and the two labels sources
stay in `mosaic.core.pipeline.types`.

**The suite runs one worker per core.** `pytest` gains `-n auto --dist
worksteal`, and `pytest-xdist` joins the `test` dependency group beside
`imgstore`. `-n0` is the opt-out a debugger or `-s` needs. A whole run takes 43
seconds where it took 358.

**`uv.lock` is regenerated, not amended.** 68 packages in, 8 out. The committed
lock had drifted from `pyproject.toml` well before this work: it resolved
`mosaic-media` 0.3.0 against a `>=0.3.3` requirement, and it still carried
Ultralytics and `albumentations`, which belong to the environments outside the
package rather than to any extra. It gains the `movement` tree, `pytest-xdist`
and the pinned Typer the reference pages are generated from. No CI job reads the
lock, so this corrects a stale file rather than changing what any job installs.

## 0.12.0 — the install has a default worth having

**No identifier moves, and no run on disk is re-addressed.** What changes is what
`pip install` brings and what the extras are called.

**A bare `pip install -e .` is now a complete analysis install.** PyWavelets,
h5py and PyTables became base dependencies: each gates *reading a file you
already have* — a spectral feature, a SLEAP analysis export, a DeepLabCut HDF5 —
and the three are about 30 MB together, which is not worth a way to get the
install wrong. `psutil` joined them because `temporal-stack`'s memory-headroom
check used to inherit it from `ultralytics` and would otherwise have become a
silent no-op. `seaborn` and `networkx` left; nothing imported either.

**Thirteen extras became nine, and the choice became two.** Install nothing, or
`[all]`. `wavelets`, `sleap` and `hdf5` are base now. `localizer` and `identity`
were both, once h5py moved, essentially "torch", so they merged into
`deep-learning`, which `pose` and `polo` both self-reference — choosing the POLO
fork no longer costs you the identity models. `gpu` became `faiss`, being what it
installs. `imgstore` left the extras entirely for the `test` dependency group:
reading a store has been native for some time, and the package is needed only to
*write* the fixture stores the suite builds.

**`recommended` became `all`, and bundles are now self-referential.**
`all = ["mosaic-behavior[pose,faiss]"]` cannot drift from its parts, where a
copied list could. `recommended`, `identity`, `localizer` and `gpu` still resolve
as aliases and are removed in 0.13 — they are kept only because pip *warns* about
an unknown extra and carries on, so a saved `.[recommended]` would otherwise
produce a working install with no torch in it and nothing to say so.

**A new `movement` extra declares a dependency that was never declared.**
`movement-smooth` and `movement-filter-interpolate` are registered
unconditionally and import `movement` lazily, so the package had no entry in
`pyproject.toml` at all, and the error message pointed at
`pip install 'mosaic[movement]'` — the wrong distribution name and an extra that
has never existed.

**`lightning-action` is capped at `<1.1`.** 1.1.0 requires `nvidia-dali-cuda110`
unconditionally and PyPI serves that as an sdist only, so the extra could not
install anywhere without CUDA, for a reason nothing named.

**One place now decides what a missing dependency says.**
`mosaic.optional_dependency.require` replaces ten hand-written `ImportError`
messages in four shapes, and `tests/test_optional_dependency_messages.py` checks
every extra a message names against what `pyproject.toml` declares. Two guards
that never existed were added — `global-tsne`'s faiss import raised a bare
`ModuleNotFoundError`, and the DeepLabCut `read_hdf` path is now covered by
PyTables being a base dependency rather than by a guard. Three `try/except
ImportError` blocks around the movement, lightning-action and feral imports were
deleted: none of those modules imports its optional dependency at module scope,
so the blocks caught nothing they were written for and would have swallowed a
real error, dropping a feature from the registry.

**The two-OpenCV story was told wrong, and is now told as two.** Installing
`albumentations`, `lightning-action` or `movement` beside mosaic is safe on the
documented conda environment — one conda-forge `py-opencv` registers both
distribution names for its single build, so they resolve with no wheel at all.
That collision is a plain-pip hazard. The separate hazard, `av` and any `cv2`
wheel each vendoring a complete ffmpeg, is unaffected by which OpenCV flavor is
installed and is not fixed by any dependency edit. `yolo-augment` stays opt-in
for the reason that was always sufficient: it changes what a YOLO or POLO
training run does, and nothing records which way a run went.

**Known, and pre-existing: `uv lock` does not resolve.** `ultralytics` publishes
nothing for win32 on Python 3.14, which `requires-python` admits, so `uv.lock`
is stale and `NOTICE` cannot be regenerated with it. No CI job reads the lock.

## Unreleased — no install of mosaic carries Ultralytics

**No identifier moves, and no run on disk is re-addressed.** The golden corpus has
no diff, no params field is added and no op version is bumped. What changes is
where `train-pose` and `train-points` run, and what `pip install` brings.

**`pip install -e ".[all]"` now resolves no AGPL-licensed dependency.** Pose and
point *training* were the last two paths that imported Ultralytics inside mosaic's
own process; both now drive the same runner the tracker and both inference ops
already use, in the environment their model belongs to. Nothing under
`src/mosaic/` imports Ultralytics outside
`src/mosaic/tracking/external/runner/`, no extra declares it, and
`tests/test_ultralytics_separation.py` asserts both with empty sets and a witness
that the detector still finds it where it really is.

**`pose` and `polo` become aliases for `deep-learning`, removed in 0.14.** A
saved `pip install -e ".[pose]"` still produces a working environment and no
longer produces an Ultralytics: build
`src/mosaic/tracking/external/ultralytics-env/` or `.../polo-env/` and name it
with `MOSAIC_ULTRALYTICS_BIN` or `MOSAIC_POLO_BIN`. `all` reaches
`deep-learning` directly, so no live bundle points into a deprecated alias.

**`yolo-augment` is removed rather than aliased.** `albumentations` is read by
whichever process runs the trainer, and after this that process is the external
environment -- so it is declared there, opted into with `uv sync --extra augment`,
and no alias in mosaic's own `pyproject.toml` could have put it where it is now
needed. Both environments also declare `opencv-python-headless` and override the
GUI wheel away, because `ultralytics` wants one build and `albumentations` the
other, and two builds of one import package in a process is what pitfall 8 is
about.

**A cancelled training run still stops at an epoch boundary.** This is the
behavior the move had to preserve rather than a new feature: Ultralytics cannot be
interrupted inside an epoch, so a killed process loses whichever one was running,
where a flag it reads between them leaves `last.pt` and `results.csv` complete.
Mosaic writes a file the runner stats at each boundary, and falls back to the kill
every other tool gets only after a grace long enough for an epoch. On a substrate
that imposes its own termination grace -- a queue pod -- that grace has to exceed
one epoch too, or the runtime's SIGKILL arrives first.

**`n_epochs` in the trained-model index now records what ran, not what was
asked.** A run stopped early by `patience` at forty of three hundred was recorded
as a three-hundred-epoch model. Anything reading that column sees a value that
means something narrower than it did.

**Two things a training run now does that it did not before.** It reports each
epoch into the run-log, so a queued job's progress is visible where previously the
denominator was set and the numerator never advanced; and it refreshes its own
run-root claim from the tool's output, so a run longer than the claim's window is
no longer read as abandoned by the next execution along.

## Unreleased — pose and point inference leave mosaic's process, and land in source pixels

**`infer-pose` and `infer-points` now run their model in an environment mosaic
does not install**, reached as a subprocess, the way the `ultralytics` tracker
already did. Nothing in `src/mosaic/tracking/pose_training/inference.py` imports
Ultralytics any more, and the separation guard's allowance is down to
`train.py`. Model training is what is left, and the entry below is where it goes.

**Both ops move to version `0.2`, because their output moved.** They used to
resize every frame at decode time to fit `imgsz` (640 by default) and return
coordinates in that smaller space — which then reached `tracks/`, where every
spatial column is supposed to be video pixels. Frames are now fed at their native
size, as the tracker's always have been. A table written by `infer-pose.0.1-*` or
`infer-points.0.1-*` holds coordinates scaled by `min(640/width, 640/height)` and
should be re-run; the two versions write into separate directories, so nothing is
overwritten and nothing is silently reinterpreted. No digest moves: the version is
a visible segment, not a hash term, and `tests/data/op_identity_golden.json` is
unchanged.

**POLO has an environment of its own**, `src/mosaic/tracking/external/polo-env/`,
located by `MOSAIC_POLO_CONDA_ENV` / `MOSAIC_POLO_BIN`. It cannot share one with
upstream: both ship under the distribution name `ultralytics`. Both environments
install the same `yolo` console script, so the `$PATH` step of the location
ladder cannot tell them apart — name the fork's environment explicitly. Point
detection refuses an upstream build by name rather than running it, which is what
that step would otherwise do silently.

**A checkpoint from the wrong fork is refused rather than crashing.** POLO pickles
its weights under a class upstream does not define, so an upstream build failed
inside `torch.load` before the task the checkpoint declares could be read, and the
refusal that already routed `locate` weights to `infer-points` was unreachable.
The probe now reports a load failure instead of raising it, and mosaic names the
environment those weights belong to. This fixes `mosaic track ultralytics` too.

**An imgstore recording has to be exported first**, for these two ops as it
already was for the tracker: they are handed a video path, so
`mosaic run --kind export-store` comes first and the error message names the
command. `infer-localizer` is unaffected — it is mosaic's own PyTorch, still runs
in process, still reads a store natively, and stays at version `0.1`.

**Two fixes the boundary forced.** Predictions are converted per batch instead of
being accumulated, so peak memory no longer grows with the length of a recording.
And a long video no longer expires its own claim: the runner's progress lines
refresh it, where an in-process op had no line to hang that on.

**One defect found and fixed in the shared runner.** Its prefetch producer offered
the end-of-stream sentinel once, with a timeout, so a consumer that had not freed
a queue slot within half a second never received it and blocked forever. Whether
that happened was decided by how long one batch took against that timer — never on
a fast GPU, reliably on a busy machine or on CPU. `mosaic track ultralytics` was
exposed to it too.

## Unreleased — a graph step names itself, and says no before doing the work

**No identifier moves.** What changes is the surface another repository sees: a
new argv form, a reserved exit code, two new file layouts under `.mosaic/`, and
one field renamed in a document nothing outside mosaic had yet written.

**A step is addressed rather than spelled out.**
`mosaic run --manifest <path> --graph-request <rid> --step <id> --execution-id
<eid>` runs one step of one submitted pipeline. It is strictly more expressive
than the spelled-out form: `--groups`, `--sequences`, the four frame filters and
`overlap_frames` all reach a feature's identity and none of them has a flag, so a
step that re-plans itself reads what a caller could not pass. **The request is
found from the manifest's parent, and there is deliberately no second path
flag** — a path mosaic-queue does not know about is one it cannot rewrite for a
substrate that mounts the dataset somewhere else, which would break precisely on
the machine a GPU step lands on.

**A refusal is a reserved exit code, not a new terminal status.** A step that
declines before doing any work exits **65** with `error_json` carrying
`{"reason": …}` from a closed set — `coverage_shortfall`, `upstream_empty`,
`schema_family_mismatch`, `variant_mismatch`, `version_moved`,
`parent_unrecorded`, `recipe_missing`, `digest_mismatch`, and later
`undecodable_codec`, a tracker's refusal of a file's codec.
`terminal_status_for_exit` maps 65 to `failed`, the status of a refusal. Nothing
joins `runlog.TERMINAL_STATUSES`: three repositories read that set and
mosaic-api's sweeper reaps it, the same reason `partial` was kept out of it.

**Two new places under `.mosaic/`.** `pipelines/requests/<request-id>.json` is
one submission — its narrowing, its `bind` pins, `allow_partial`,
`max_concurrent_steps`, the `step_id → execution_id` map and the version every
step's producer declared, all assigned before anything runs. `claims/` holds what
has been *tried*: per-entry and per-step failure counts under `entries/` and
`steps/`, and per-request exclusion decisions under `requests/`. That last split
is load-bearing — attempts are global so a resubmit does not reset the only bound
on retrying a sequence that cannot succeed, while the decision to proceed without
an entry is a scientific one and must not leak from one request to another.

**`Request.feature_versions` is now `step_versions`**, and covers op steps too.
The old name described only half of what belongs in it, and nothing outside
mosaic had written a request file yet, so the rename costs nothing now and would
have been a wire break later.

**Two behaviours that were wrong and are now refused by name.** `mosaic run
--kind ... --overwrite` accepted the flag and dropped it — `run_op` has no
overwrite — so it promised a recompute that never happened; it now fails. And a
dataset whose tracks tables span two schema families is refused with the families
named, at submit and at each step's start, instead of raising out of the middle
of an identifier hash.

`mosaic pipeline` gains `submit` and `status`. `submit` records the pipeline
against the dataset and prints the command each step is run by, so a graph can be
driven by a shell loop or a job array with no queue involved; `status` reads the
steps' run-logs and says how far the submission got, without touching the feature
registry.

**The run-log carries three more facts, because it is the only channel that can.**
`entries_written`, `cache_hit` and `tracks_variant` join `entries_failed` on
`RunLogSnapshot`. All three were already known inside a run and reached nothing:
`cache_hit` rode a non-serialized `Result` field, the entry count lived in a local
variable, and which tracks recipe a run read was recorded nowhere at all. A queue
cannot recover any of them — it spawns `mosaic run` with stdout *and* stderr on
`DEVNULL`, deliberately, because an undrained pipe deadlocks a chatty child — so
the run-log is where they have to be.

Three new event kinds rather than three new columns on an existing one, because
their knowers differ: an op reusing a trained model has a `cache_hit` and no
entry count, a partial feature run has a count and no claim to make, and the
variant is known at the start while the count is only final at the end. Nothing
joins `runlog.TERMINAL_STATUSES`, and an older reader is unaffected — an `ev` it
does not recognise falls off the end of the fold having advanced liveness and
changed nothing, which is the same property that made `entry_failed` safe to add.

**`entries_written` counts what the scope holds, not what the attempt computed.**
Cache hits count, so a resumed run and a fresh one report the same number over the
same scope — the point being that one number can drive a coverage reading without
the reader knowing which kind of run produced it. Two consequences worth stating:
it is last-write-wins where `entries_failed` accumulates, and for a tracker it is
attempted-minus-lost rather than the index-row count, because a failed bridge
still writes a row (the tool output is durable and adoptable, so a re-run redoes
only the conversion) and the two numbers therefore differ on exactly the partial
run where it matters.

`tracks_variant` is what a run **read**, never what an op produced. The queue
cannot derive it from the job spec: a step-addressed argv carries no
`--tracks-run-id`, because the step resolves its own variant out of the recipe.

`mosaic run --json` reports `entries_written` on the feature path, and the op path
stops reporting `cache_hit: null` — it now reads both back from its own log, which
is why `entry_failure_status` is now `attempt_facts`.

**Ultralytics tracking runs in an environment you build, and an upgraded worker
that has not built one fails every `mosaic track ultralytics` job.** That is the
operational fact this entry exists for, and mosaic-queue and mosaic-api deploy
this. The refusal is at the probe, before anything is minted, and it is
`UltralyticsNotFoundError` naming the two variables and the build command — so it
is loud rather than silent, and it costs nothing already computed. But it is
every job on the machine, not the first one to need something unusual.

The environment is built with `uv sync --python 3.12` in
`src/mosaic/tracking/external/ultralytics-env/`, and located by
`MOSAIC_ULTRALYTICS_CONDA_ENV` (a conda environment) or `MOSAIC_ULTRALYTICS_BIN`
(that environment's `yolo` script), the same ladder TRex, SLEAP and Lightning
Pose already use. With neither set mosaic looks for `yolo` on `$PATH`. Where the
tool sits is a property of the machine, so none of it reaches a `run_id`.

Ultralytics is AGPL-3.0, and a program that imports it is one work with it.
Mosaic now imports it nowhere on the tracking path: it spawns a program in that
environment and exchanges a JSON request file, a JSON response file and progress
lines on standard output.

**No identifier moves**, and no run on disk is re-addressed. The tracker's
settings, its version and its digest are what they were; a run recorded before
this change reads as current and reuses.

**The `pose` and `polo` extras are unchanged, and still install Ultralytics.**
The separation covers tracking only — `train-pose`, `train-points`, `infer-pose`
and `infer-points` still import Ultralytics inside mosaic's own process — so an
install that asked for one of those extras has an AGPL dependency in it exactly
as before, and a tracking run still ignores it and uses the built environment.

**An imgstore recording has to be exported first.** The tracker is handed a video
path like every other external tool, and a store is a directory of chunk files,
so `mosaic run --kind export-store` comes first — the same requirement TRex,
SLEAP and Lightning Pose already carry, and the error message names the command.
In-process tracking could open a store directly; that is the one capability this
costs.

## Unreleased — a table may declare centimetres, and three TREx readers say which

**mosaic refused data it could analyse perfectly well, over a number nobody
needed.** TRex has scaled its positional output by `cm_per_pixel` since long
before it began *recording* the factor (2025-02-18, TRex 2.0.0), so every older
export is centimetres with no record of by how much. Nothing can divide that back
out. "Tracks are pixels" therefore made a whole population of real data
unconvertible — and the workaround it invited, `cm_per_pixel = 1.0`, would have
written centimetres into a table whose schema promised pixels, which is the exact
silent lie the pixels rule exists to remove.

**New schema `mosaic_cm_v1`.** The same contract as `trex_v2` — same required
columns, same allowance for what TRex genuinely measures, `X`/`Y` the body
centre — in centimetres. It is deliberately **its own schema family**, extending
nothing: these columns mean the same *things* as `mosaic_v1`'s and not the same
numbers, so a scope resolving both is refused by `_refuse_mixed_schemas`, naming
both families and their entries. The required set is now shared through
`STANDARD_COLUMNS`, because the second family cannot inherit it — extending would
put it in the pixel family and make the two mix, which is the one thing they must
not do.

Pixels remain the default and what every modern tracker emits. `scale-to-cm`
converts px → cm as a recorded step; nothing converts cm → px without a factor,
because nothing can.

**New converter `trex_npz_cm`**, and TRex now has three readers with one recipe
each — `output_schema` is declared once per class, so a converter choosing its
schema per file would make that declaration a guess:

| the file | reader | emits |
| --- | --- | --- |
| records `cm_per_pixel` | `trex_npz` | `trex_v2`, pixels |
| does not, factor known | `trex_npz_scaled` | `trex_v2`, pixels |
| does not, factor gone | `trex_npz_cm` | `mosaic_cm_v1`, centimetres |

`trex_npz_cm` takes no parameters and converts nothing. It does still run
`name_the_body_centre`: the head-versus-centre defect is not a unit question and
does not deserve to ride along with one. `MissingTrexCalibrationError` now names
all three routes instead of one that did not exist.

**Three TREx 1.x field names were unclassified, and all of them mattered.** TRex
renamed them on the way to 2.x, and mosaic knew only the later spellings:

- `frame_segments` → `tracklets` and `segment_vxys` → `tracklet_vxys` are
  per-*tracklet*, and both are now in `OFF_AXIS_FIELDS`. Before this they were
  padded onto the frame axis — a value on a row that denies it — and, once
  `unscale_to_pixels` existed, refused the whole table as unclassified. Every
  file of a 720-file archive failed on exactly this.
- `segment_length` → `midline_segment_length` is a length in centimetres
  (`length(seg[1].pos - seg[0].pos) * cm_per_pixel`, verified in TRex's
  `OutputLibrary.cpp` at v1.1.9) and is now in `_LENGTH_FIELDS`, and in
  `scale-to-cm`'s classifier so the two stay in step.

**On disk:** nothing existing moves. `mosaic_cm_v1` is a new name on the
`std_format` column, `trex_npz_cm` writes its own
`tracks/convert-trex_npz_cm.<version>-<digest>/`, and a dataset holding both a
centimetre and a pixel conversion of one entry has two labelled variants —
`select_variant_rows` refuses to choose, and `Dataset.drop_entries(..., run_id=)`
retires one.

## Unreleased — `scale-to-cm` can be chained, and a TREx reader can be told the factor

**`scale-to-cm` could not be put in a pipeline, which is the one thing it is for.**
It returned only the scaled columns joined to the five metadata ones, so `ANGLE`,
`X#head`, the keypoint confidences and everything else non-length were dropped —
and `X`/`Y` came back as `X_cm`/`Y_cm`. A track feature chained onto that output
does not fail: `trajectory-smooth` reads `X`/`Y` literally and every positional
step is guarded on their presence, so it emits its input unchanged and reports
success. Nothing in the tree had ever chained it, and nothing had noticed.

A new `mode` decides. `"derive"` is the old behaviour and stays the default.
`"convert"` returns the **whole** table with every length column converted in
place under its own name, so the result is track-shaped and a whole pipeline can
run downstream of the conversion rather than around it. Emitting both spellings
at once — `X` in pixels beside `X_cm` — is the one thing neither mode does; that
is one table holding two coordinate systems, which is the failure the feature
exists to remove. `suffix` names nothing in `convert` mode and is refused there
rather than hashed, since two spellings would otherwise mint two identifiers for
one byte-identical table.

The invariant does not move. It is about *tracks*: the tables under `tracks/`,
which this feature never writes and which stay pixels in either mode. Its own
output is a derived table, and a derived table has always carried whatever unit
its feature computed.

**Its length classifier disagreed with the converter's, in both directions.**
`_LENGTH_NAMES` was missing `SPEED_SMOOTH`, `SPEED_OLD`, `ACCELERATION`,
`ACCELERATION_SMOOTH`, `BORDER_DISTANCE` and `NEIGHBOR_DISTANCE` — six columns the
TREx converter divides out into pixels and this never multiplied back, so a border
distance in pixels would be compared against a threshold in centimetres and keep
every frame while saying nothing. And it scaled `midline_length`, which TREx never
scales (its conversion is commented out in `OutputLibrary.cpp`), because that name
shares the `midline_` prefix with three genuine lengths. Both are fixed and two
tests now pin the correspondence in each direction; the second fails on the old
code.

**`scale-to-cm` 0.1 → 0.2.** The classifier is a module function, not a `Params`
field, so no digest can see that a default-params run now emits a different column
set. `"scale-to-cm/default"` in the golden corpus moves, and it is the only line
that does. No stored run is re-addressed: nothing in the corpus had run it.

**New `trex_npz_scaled` converter.** `MissingTrexCalibrationError` has always
ended by naming a remedy — "an older file has to be re-exported from its
`.results`, or **converted by a reader that is told the factor**" — and that
reader did not exist. It does now: the same conversion, schema and per-individual
merge as `trex_npz`, with a **required** `cm_per_pixel` param instead of a value
read off the table. Required rather than optional so a missing factor raises once,
before any file is opened, rather than being collected by the conversion loop and
reported as one skipped sequence per entry. A file that *does* record a factor and
disagrees raises `TrexCalibrationConflictError` rather than either value winning
silently.

A second `src_format`, not a flag on the first: a tracks variant identity names
exactly one producer and `converter_op` puts the format in the directory name, so
tables whose factor a human reconstructed stay addressable apart from tables whose
factor the exporter measured. Same reason `calms21_json` is a class rather than a
branch.

**On disk:** nothing existing moves. `trex_npz_scaled` writes to its own
`tracks/convert-trex_npz_scaled.<version>-<digest>/`, and two factors are two
variants. A dataset converting the same entries under both readers holds two
labelled variants, which `select_variant_rows` refuses to choose between —
retire one with `Dataset.drop_entries(..., run_id=...)`.

**For a caller with pre-2025 exports:** the factor is recoverable from the file
even though TRex did not write it down. TRex exports `tracklet_vxys` in px/s while
`SPEED#wcentroid` beside it is cm/s, so their ratio is the applied `cm_per_pixel`.
The converter deliberately does not do that division itself — it is noisy, and two
individuals of one recording would scale their halves of a merged table by subtly
different numbers. Recover it once, round it, state it; `params.json` records what
was used.

## Unreleased — `overlap_frames` reads across a continuous recording, or refuses

**`overlap_frames` did not do what it said, and said nothing about it.** It
concatenated the neighbouring sequences onto a run's input and then trimmed the
output by *row offsets measured on the input* — sound only for a feature returning
one row per input row in input order, which the `Feature` protocol has never
required and about half the library breaks by sorting, filtering or reducing. The
trim returned the right row *count* and the wrong rows. It also counted rows rather
than frames, so three individuals turned a request for three frames of context into
one; and its `core_start == 0` fast path skipped the trim outright for the first
sequence of every group whenever the feature dropped rows, writing the next
segment's rows into that entry's parquet. Two features documented a prohibition
against it; they were the only honest statements about the facility.

**The frame axis it needed did not exist.** Every converter numbers frames per file
from zero, so the three segments carried the same frame numbers: concatenating them
handed `apply` three rows for frame 7, and every feature that sorts or groups by
frame interleaved or merged three recordings. No trim can repair numbers computed
from that, so fixing only the trim would have made the result *look* correct.

**A group now declares that its sequences divide one recording**, with
`continuous_groups:` in the manifest, and mosaic verifies the claim against
`frame_min`/`frame_max` — two columns the tracks index now measures from each
parquet as it is written, the way `n_keypoints` is, blank meaning unknown. Within a
continuous group, neighbours are ordered by recorded frame extent rather than by
sequence name (which sorted `seg1, seg10, seg2` and closed silently over a missing
sequence), context is a window of N *frames*, the output is trimmed on the frame
interval the entry covers, and media resolves as one shared timeline so `frame`
still addresses the right clip. Anything else raises and names the two sequences and
their ranges. Features declare `accepts_overlap`; the two prohibitions are gone, and
both collective features now support it.

**Feature identity now covers the context width.** `compute_run_id` gains an
`_overlap_frames` term and `FEATURE_IDENTITY_SCHEME` moves 5 → 6. Before this,
`overlap_frames=300` and `overlap_frames=0` minted one identifier and one directory,
and the second run was served the first's parquet — the same shape of hole `_tracks`
and `_labels` closed, but for an *argument* that changes the numbers rather than an
input the digest failed to name. The term is omitted when zero, which every existing
run is, so the golden corpus moved zero lines and no directory is re-addressed;
`params.json` records it unconditionally so `mosaic reconcile` can still reproduce
an address. `Pipeline` step-cache prediction reads it too, where a missed term would
have reported "cached" over a directory built with different edge handling.

**On disk:** `tracks/index.csv` gains `frame_min` and `frame_max` (blank on existing
rows; `ds.measure_frame_extents()` fills them). `dataset.yaml` gains an optional
`continuous_groups`. `yield_sequences_with_overlap` is removed — a second
implementation of the same slicing with the same defects, reachable only from its
own tests, whose worked example taught the positional trim.

## Unreleased — tracks are pixels, and every tracks variant re-mints

**TREx tracks a session, not its first clip.** An entry whose media index holds
several videos — a recording a device split into clips — was tracked from
`video_order` 0 and the rest were dropped with a line on stderr. TREx now
receives all of them as one `PathArray`, converts them into a single `.pv` whose
frame index is continuous, and produces one set of identities across what used to
be an artificial boundary at every clip. SLEAP, Lightning Pose and Ultralytics
are unchanged: they still read the first clip and still say so, which is now
declared as `joins_sources` on each tracker's `TrackingRoot` rather than
assumed. Both changed later. mosaic joins a multi-clip entry into one file for
every tracker, TREx included, and `joins_sources` is removed.

Three observable consequences.

**`time` in `tracks/` is mosaic's for a joined entry, not TREx's.** TREx reads
one frame rate from the first clip and never checks the others, and it has no
per-frame timestamps for an `.mp4` at all — its timestamp path for video files is
compiled out. A real session measuring 30, then 29.95, then 31 fps was therefore
timed as if it were 30 throughout: about 3% wrong for most of the recording, and
accumulating. `time` is now reconstructed per clip from the measured rates
(`mosaic.core.media.timeline`), `frame_rate` names the rate in force at each
frame rather than one value, and the synthesised `timestamp` column is dropped
rather than re-minted from numbers mosaic never measured. `frame` is untouched.
When the clips *disagree* on rate, the per-second columns TREx derived against
the single rate — `SPEED`, `VX`, `ANGULAR_V` and their kin — are dropped rather
than rescaled; `speed-angvel` derives them from `X`/`Y` and the corrected `time`
with its method in a run identifier. A uniform-rate session keeps all of them.
The time axis assumes the clips are gapless, which mosaic cannot verify: the
probe records no creation timestamp, so a recorder that stopped between clips is
timed as though it had not.

**Four columns on `_tracking/trex/index.csv`.** `video_sources` (a JSON array of
root-relative paths, in `video_order`), `video_uuids` (comma-joined, never
sorted), `media_composition` (the digest of that arrangement) and
`n_source_videos`. `video_abs_path` still names the first clip, as every
tracker's row does. Older indexes gain the columns empty on the next write.

**A joined entry's markers record a composition digest in `source_uid`.** For a
single video it is still that video's `video_uuid`, so no existing run is
invalidated; for several it is the ordered digest, which is what notices a clip
being added, removed or reordered. A joined entry is also never adopted from a
pre-marker directory — that directory cannot say how many clips it covered.

Nothing else moves: no settings key was added, so every `run_id` and tracks
variant is unchanged, and `consumed_composition` on the tracks row stops
over-claiming, since the entry's whole media composition is now what was actually
tracked.

`mosaic sources add --kind media --layout per_sequence` is how several files
become one sequence; no new ingestion code was needed.

**Index locking moved to a sidecar, and every index directory gains one
zero-byte file.** `index_lock` held its lock on the index inode itself.
`atomic_write` renames a *new* inode over that path, which POSIX permits and
Windows does not — and WSL's `/mnt/*` mounts carry Windows semantics, so on a
dataset under `/mnt/c` every index write failed, reporting a missing temp file
that `atomic_write`'s own cleanup had already removed. The lock now lives on
`<index>.lock` beside the index — `media_raw/index.csv.lock`,
`tracks/index.csv.lock`, one per index — created on the first locked write,
never deleted, and never renamed over. Anything enumerating a dataset root will
see it. Nothing reads it, no identifier moves, and `index.csv` is no longer held
open at any point.

Two things travel with the move. The rule that a locked block may perform at
most one `atomic_write`, as its last act, is no longer load-bearing: it existed
because the first write dropped the block's grip on the inode it had locked, and
a sidecar is never renamed over. Where that shape survives in the code it is now
about throughput — not holding a lock tuned for a CSV rewrite across an ffprobe
pass. And the Windows branch, which kept its lock in `%TEMP%` keyed by a hash of
the index path, is gone: `%TEMP%` is per user, as `$TMPDIR` is per SLURM job and
per container, so a temp-directory lock silently failed to serialize the very
cases the lock exists for. Both platforms now lock the same file.

**Standardized tracks are now in video pixels, on every tracker, and `X`/`Y`
name the body centre.** Neither held before. TREx reports centimetres scaled by
`cm_per_pixel` and puts the *head* in its bare `X`; every other converter wrote
pixels and a keypoint mean. A feature reading `X` across trackers was comparing
a head to a centroid in two unit systems, and nothing on disk recorded either
fact. It went unnoticed because `cm_per_pixel` defaults to 1, where the two
units are the same number — the error appears the first time somebody calibrates.

**Every tracks variant re-mints, and every feature run built on tracks moves with
it.** All five converters bump: `trex_npz` 0.1 → 0.2, `sleap_analysis_h5`,
`deeplabcut` and `ultralytics_tracks` 0.1 → 0.2, `calms21_npy`/`calms21_json`
0.2 → 0.3. A tracks variant names the directory its tables live in, and the
resolved variants enter every feature identifier as the `_tracks` term, so
existing feature outputs become orphans rather than silently-reused caches.
Reconvert with `mosaic convert-tracks`.

**Three schemas, declared by the producer.** `mosaic_v1` is the tracker-neutral
standard; `trex_v2` is that plus what TREx genuinely measures, also in pixels;
`trex_v1` stays registered permanently because a real archived dataset is in it,
and its spatial columns are centimetres. A converter declares which it emits
through `TrackConverter.output_schema`, a tracker through
`TrackingRoot.output_schema`, and the tracks index records it in `std_format` —
a column that existed with no reader and now has one. `build_manifest` refuses a
scope resolving tables from two schema families, which is the mixture
`select_variant_rows` structurally could not see.

**Columns that were never measurements are gone.** `VX`, `VY`, `SPEED`, `ANGLE`
and a duplicated `X#wcentroid` were computed *by the converters* and presented
as tracker output. `mosaic_v1` forbids them. Heading is now the `heading`
feature (the method is a parameter, so the arbitrary-sign principal-component
fit is a choice rather than a silent fallback) and velocity is `speed-angvel`,
which gains `vx`/`vy`. CalMS21 also drops eighteen fabricated placeholder
columns, fifteen of them all-NaN floats that `feature_columns()` was pulling
into every matrix built from it.

**Three feature identifiers move.** `speed-angvel` 0.1 → 0.2 and
`nearest-neighbor` 0.1 → 0.2 move their version segment only, digests unchanged.
`nn-delta-response` 0.2 → 0.3 moves its digest too: its `speed_col` default
changes from `SPEED#wcentroid` to `SPEED`, and it now raises instead of
returning an empty frame — it was silently producing nothing on three of the
four trackers. `nearest-neighbor` gains an `nn_ego_unrotated` column recording
when its `_ego` offsets are world-frame because no heading was available.

**The media index gains a `cm_per_pixel` column.** Text, not numeric, so empty
means *uncalibrated* rather than `0.0`; set with
`Dataset.set_media_calibration(...)` and preserved across every rescan. Physical
units come from the new `scale-to-cm` feature, which refuses an uncalibrated
sequence rather than assuming 1.0. The media-index header moves, so a reader
pinning its column list sees one more.

**New: `mosaic upgrade-tracks`.** Rescales centimetre-era TREx tables whose raw
export has been reclaimed by `sweep-tracking`, reading the factor TREx wrote
into the file and refusing a table that does not record one. Dry-run by default.
Reconverting is still the better route where the `.npz` survives.

**For mosaic-api:** `parse_pose_columns` reads these tables, and
`scripts/conversion.py` globs `*.parquet` without consulting `tracks/index.csv`
— with two variants under `tracks/`, that can select the wrong recipe. Existing
`.pose` files are never regenerated (bound by filename co-location, with
`pose_frame_count` frozen at import), so they keep serving the old conversion.
A stored pipeline chain naming `"SPEED#wcentroid"` or `"X#wcentroid"` in a
free-string column parameter will start raising.

**The guppies archive stays on `trex_v1` and is deliberately not migrated.**

## Unreleased — mosaic-media 0.3.0 moves every media identifier

**Every `video_uuid` and `content_digest` re-mints.** `mosaic-media` advances its
identity scheme to 2, and the scheme is the first element hashed into both, so a
value stored under 0.2.x will not match what a re-probe now mints for the same
unchanged file. Run `mosaic reprobe-media --apply` once per dataset. It rewrites
the identity columns and re-points each derivative's `source_video_uuid` at its
source's new value, resolving the link from `source_path` rather than carrying
the old uuid, so derivative links survive. A derivative whose source no longer
resolves is reported under `derivative_links_unresolved` rather than silently
mislinked.

**Every transcode derivative is renamed.** The release changes what the command
builder emits — a stream copy that would drop frames now re-encodes, and a source
stating no frame rate raises rather than letting the muxer invent one — so
`TranscodeOp.version` moves to 0.2 and `recipe_hash` and the transcode run
identifier move with it. No dataset holds a transcode derivative, so nothing on
disk is orphaned.

**A `media_facts` cell written before this release no longer reconstructs.**
`MediaFacts` drops `timing_measured` and gains `timing_source`,
`coded_reordering_depth`, `discard_flagged_packets`,
`leading_non_keyframe_frames` and `max_timestamp_gap_frame_periods`. The same
re-probe rewrites the cells. The media-index header does not move: none of the
new fields is a flat column.

**An analysis read refuses a codec outside the measured frame-exact set**
(`h264`, `hevc`, `av1`, `vp9`, `vp8`), reporting
`unverified_frame_correspondence`. Such a source needs an analysis transcode
before tracking or frame extraction can read it, and that transcode emits AV1,
which satisfies the gate. A raw read still warns and proceeds.

### 0.11.0

**`global-identity-model` no longer builds a CNN from scratch.** It trained one
from raw crops with no prior, and individual animal identity is exactly the
regime where that loses: a few thousand egocentric crops per animal is far too
little to learn general visual features from nothing, and the features it needs —
markings, shape, texture — are ones an ImageNet-scale backbone already has. It
now puts a linear classification head on a pretrained timm backbone and trains
that instead, defaulting to the MIT-licensed
`timm/swin_large_patch4_window12_384.ms_in22k_ft_in1k` — the same starting point
`global-identity-embedding` was already using to good effect without training at
all.

The backbone is frozen by default, so a fit is fast and cannot damage the
pretrained representation. `freeze_backbone=False` fine-tunes end to end for
datasets large enough to earn it. That choice also decides what a checkpoint
holds: a frozen run stores the head alone and refetches the backbone by name, so
the file is kilobytes rather than hundreds of megabytes.

**The `V200` and `V118_3` architectures are deleted, and with them the ability to
exchange identity checkpoints with T-Rex in either direction.** Mosaic can no
longer export weights for `visual_identification_model_path`, nor read a
checkpoint T-Rex saved. That interop was never safe to rely on: T-Rex picks its
architecture from its own `visual_identification_version` setting rather than
from the checkpoint, and loads with `strict=False` and merely warns, so every way
of getting it wrong produced a randomly-initialised network and a log line
instead of an error. Nothing else about the T-Rex integration changes —
`mosaic track trex` still drives the binary, and the track converters still read
its exports.

**`global-identity-model` keeps its slug and is at `0.3`.** `predict()` still
returns `(N, num_classes)` probabilities and the training history keeps its four
keys, so anything reading either is unaffected. Gone from its params:
`input_normalization`, `export_trex_weights` and `trex_weights_name`. New:
`model_name`, `freeze_backbone`, and a pre-fitted `model` reference, which this
was the only identity feature to lack — pinning one lets an inference run carry
its training set by reference instead of retraining. `image_size` now defaults to
`None`, following whatever the backbone declares, and `channels` to 3.

**Existing `global-identity-model` runs do not carry forward.** The network
changed outright, so a checkpoint written by `0.2` cannot be read by `0.3` at
all; the version bump moves the `run_id` so a stale one is never adopted in
place of a refit. Refit. The exported checkpoint is also deliberately no longer
named `identity_model.pth`: that filename resolves against the `train-identity`
model reference a T-Rex run reads, so under the old name a file this feature
wrote could still be handed to T-Rex and fail the silent way described above. It
is `identity_classifier.pth` now, which that reference cannot match.

Shared backbone plumbing — model-id resolution, preprocessing, device selection —
moved to `model_library/timm_backbone.py`, where the classifier, the embedding
model and the DINOv2 temporal model all read it from one place, replacing three
copies. The classification head's weights are now drawn from a seeded generator:
`nn.Linear` initializes from torch's global RNG, which is unseeded, so two runs
with identical params started from different weights and ended at different
predictions while the `run_id` matched and the cache hit.

**The MABe22 converters are gone, and with them the `mabe22_npy` format name.**
Both the track converter and the behavior label converter are removed, along with
the mouse-triplets notebook and the script that generated it. Neither converter
was ever exercised against real data beyond its own fixtures, and an untested
reader of a benchmark format is a claim mosaic could not stand behind. A dataset
holding `convert-mabe22_npy.*` tracks variants keeps its tables and its index
rows — nothing on disk is rewritten — but the format can no longer be converted,
and `get_track_converter("mabe22_npy")` now raises and names the formats that do
exist. CalMS21 is unaffected and remains the reference dataset the template
notebook is built on.

Two test files used `Mabe22Converter` as their vehicle for the converter-identity
seam rather than as their subject, and now use the SLEAP converter, which carries
`fps` and keeps the underscore in `sleap_analysis_h5` that the run-identifier
parsing test depends on. One MABe22 test was the only cover anywhere for a
converter refusing to guess among several sequences in one file; CalMS21 has the
same guard and had no test for it, so that test moved across rather than being
deleted with the format.

###  The manifest says where the data comes from

**`dataset.yaml` is at version 2, and declares its scan sources.** Roots were
pinned inside the dataset so that every `index.csv` travels with it; the
replacement for an outside root -- a *search directory* whose files are recorded
by absolute `abs_path` -- was an argument typed at the command line and
remembered nowhere. It is now `sources:` in the manifest, one entry per place the
dataset draws from, each carrying its whole recipe. `mosaic scan` with no
arguments rescans exactly that set, across media, tracks and labels.

A source may claim a directory to glob or an explicit list of files. The second
is what an import that selects some of a folder's contents needs, and no glob
expresses it.

**A scan now replaces what it claims and preserves everything else.** It used to
rewrite the index from whatever it had just walked, which meant scanning
directory A and then directory B kept only B, any scan destroyed rows pointing at
files outside the dataset, and one dataset could not hold two source formats at
once. All three are fixed by the same change. `--prune-unsourced` asks for the
old whole-file rebuild. A scan also no longer overwrites an identity a caller
*assigned*: it refreshes the measured cells and keeps the identity ones, so
declaring `media_raw` as a source cannot silently repartition a project the
control plane manages.

**Observable from another repository.** Newly created manifests are version 2.
Existing ones stay version 1 on disk until something saves; reading never writes.
`format`, `index_format`, `dataset_type`, `segment_duration` and `time_column`
are no longer written -- nothing read them -- but they are not deleted either:
unknown top-level keys are now preserved through a load-and-save round trip,
where `save()` previously wrote a fixed key list and annihilated everything else.
A manifest declaring a *newer* version raises rather than being read under the
wrong rules.

`mosaic index-media` and `mosaic index-tracks` are replaced by `mosaic scan`,
with `mosaic sources` to declare what it reads. New alongside them: `mosaic init`
(no command could create a dataset before), and `mosaic notes` / `mosaic tags`
for the dataset's own description. Tags are typed, carrying the same
`type` / `type_constraints` / `value` shape as mosaic-api's sequence and
individual tags. The library entry points `index_media`, `index_tracks_raw` and
`index_labels_raw` keep their signatures.

mosaic-api and mosaic-queue need no change: the whole `Dataset` surface either
uses is methods, and all of them are unchanged.

### A sequence stops resolving another sequence's media

**`resolve_media` matched a request against the media index's *filenames*, so a
sequence with no row of its own answered with another entry's video.** The last
matching tier tested containment against a row's `name` cell: an index holding
one row named `clip_a.mp4` resolved the sequence `clip` to it, registering one
sequence's extracted frames against another's recording. The test was also
regex-enabled -- `clip.a` matched `clipXa.mp4`, and an unbalanced bracket raised
`re.PatternError`.

That tier now compares the request against each row's own `sequence` cell,
case-insensitively, and tolerates the request carrying a media extension the
entry's own name lacks. Only a real one is stripped, from `VIDEO_EXTENSIONS`, so
`trial.1` no longer answers with entry `trial` -- entry names carry dots
routinely, and `cam1.left` names a recording rather than a suffixed `cam1`. A
dataset holding files outside that set no longer bridges a request written as
such a filename; it reports no match instead of the wrong entry. Matching
identity rather than filenames also matches an entry whole: a request landing on
a multi-file recording resolves every file in `video_order` rather than the one
chunk whose name fitted, and naming a chunk's filename resolves nothing.

**Where it used to guess, it now raises `AmbiguousMediaMatchError`.** Two groups
holding a sequence of the same name, asked for without a group, previously
concatenated both groups' media into one timeline; passing the group resolves it
as before. The exception subclasses `MediaProbeError`, so a caller that already
reports resolution faults per entry keeps going; one that re-resolves inside its
own handler must catch it there.

### A blank group stops being the word "nan"

**A dataset with no group converted its tables under one.** `convert_all_tracks`
read `tracks_raw/index.csv` with a bare `pd.read_csv`, so an empty `group` cell
arrived as a float NaN, and each `str()` of it downstream spelled the word:
`nan__seq.parquet` on disk, `group=nan` in `tracks/index.csv`, and a composition
lookup under a key nothing had recorded. `group` is empty on every dataset the
control plane creates, so this was the common path rather than an edge; only the
per-sequence merge normalized, and only TRex reached it.

**What to do about a dataset already holding one.** Re-converting writes the
correct `seq.parquet` beside the stale `nan__seq.parquet` and leaves the old
index row in place, because `("nan", seq)` and `("", seq)` are different
entries. `convert_all_tracks` already reports that: it names the entries this
conversion did not rewrite and gives the remedy, `ds.drop_entries([...],
delete_files=True)`. Nothing is repaired automatically — after the fact a group
spelled `nan` is indistinguishable from one a user genuinely named that, and
deleting tables a call did not write is what the migration rule forbids.

**`tracks_raw/index.csv` now reads like every other index.** Its frame reader
pins its text columns as strings, so a sequence named `001` reads back as
`"001"` rather than as the integer `1` — the failure `IndexCSV` describes, and
the numeric names are the CalMS21 and MABe convention. An index written before a
column existed still reads.

**`source_md5` carried the same word.** With `compute_md5=False` the empty
column reached `tracks/index.csv` as the literal `nan`; it is now empty.

**`index_labels_raw` refuses a format no converter claims.** It wrote any string
verbatim, and `convert_all_labels` then skipped those rows forever without ever
naming them. It now checks the format half of the label registry and lists what
exists. Register a custom converter before indexing under its format — the
order every doc already gives.

**The label converters load on demand.** `LABEL_CONVERTERS` filled only as a
side effect of `import mosaic.behavior.label_library`, which nothing in `core`
does — so a caller who reached a Dataset through `mosaic.core` alone was told
`Available: []`, and `migrate_labels_raw` matched no row and reported zero
migrated. The registry now fills itself when it is empty. A caller who
registered converters of their own keeps exactly those.

**One exception type for a format no converter claims.** `get_track_converter`
raised `KeyError`, whose repr adds quotes when the CLI interpolates it into a
message; both resolvers now raise `ValueError`, which `convert_all_labels`
already did.

**`convert_id_tags_from_csv` wrote nothing for a sequence with no group.** Its
`"category"` and `"multi"` branches group the CSV by `(group, sequence)`, and
`groupby` drops a row whose key is missing — so with `group` blank, which is
what most datasets have, every row was removed before the loop body ran. The
only symptom was a lower `Created N id_tags files` count. Nothing was written,
so re-running the conversion is the whole remedy. The same read now keeps a
sequence named `001` from arriving as the integer `1`; the rest of the CSV is
deliberately still inferred, because `id` keys the `.npz` that a tracks table's
integer `id` column is looked up in. A row naming no sequence is refused rather
than silently dropped.

**`write_labels_row` spelled a blank group `nan`.** The labels index writer
carried the same `str(group) if group is not None else ""` the tracks one did,
and the `is not None` guard does not catch a float NaN either.

## 0.10.0 — one tracker driver, and a model that may be a directory

**`mosaic trex` is gone; `mosaic track <kind>` replaces it.** It was 211
hand-wired lines mirroring params it could drift from, and it had no equivalent
for SLEAP or Lightning Pose. The new command reads a tracker's own parameter
schema, so scope and execution are flags and everything tool-specific is
`--set key=value`, validated against the schema rather than against a second
copy of it. `mosaic run --kind <tracker>` is unchanged and is still what the
executor shells out to, so nothing queued or scripted against it moves.

**The three trackers now run through one loop.** Everything a run does around
the tool — locating it, minting the run, scoping to work items, claiming an
entry, reusing a finished phase, bridging into `tracks/` — moved into
`tracking/common/`, and each tracker supplies only what is genuinely its own.
SLEAP and Lightning Pose picked up T-Rex's content-based reuse gate on the way,
so a video replaced in place now forces a recompute for all three rather than
one. What each leaves on disk is unchanged, pinned as a normalized snapshot.

**One count is renamed.** The tracker run indexes carried `n_tracks` for SLEAP
and `n_individuals` for Lightning Pose, which were not the same quantity; both
are now `n_ids`. An index written before this reads back under the new name
without being rewritten.

**A model reference may name a directory.** The resolver was shaped around a
single `best.pt`, so SLEAP and Lightning Pose — whose models are directories,
and whose top-down form is an ordered *pair* of them — each carried a private
resolver and could not be registered as a training run at all. A reference is
now an artifact described by a per-kind spec: what shape it points at, how many,
and which files inside it identity is allowed to read. Nothing a tool writes
back into its own model directory can move that identity, which is what makes
Lightning Pose's `video_preds/` harmless. Every identifier is preserved exactly;
no run is re-derived.

**Two observable consequences.** A trained-model row can record a directory
artifact, so a future framework-native training run has somewhere to say so.
And the `models/` root was registered under the wrong index shape — naming a
file nothing has ever written — so it was invisible to `make_portable`,
`rewrite_index_paths` and `reconcile`. It is reachable now, which means
`reconcile` will prune trained-model and converted-dataset rows whose artifact
is gone. `Dataset.reindex` still defaults to a dry run.

## 0.9.0 — identity backbone, generalized

**The MegaDescriptor identity feature was a generic backbone loader wearing one
backbone's name.** `MegaDescriptorNetwork` never contained anything specific to
MegaDescriptor: it loaded whatever `model_name` named through
`timm.create_model`, froze it, probed the embedding width, and decided identity
by cosine k-NN against per-identity prototypes. The name is now the mechanism —
`global-identity-embedding`, `EmbeddingIdentityNetwork`,
`identity_embedding_model.joblib` — and the backbone is a parameter, which is
what it always was. `model_name` now takes a bare timm architecture tag as well
as a Hugging Face hub id, so one feature reaches both catalogs.

**Preprocessing follows the backbone instead of being asserted.** Normalization
statistics and input size are read from the loaded model's own `pretrained_cfg`
through `timm.data.resolve_model_data_config`, rather than hardcoded to
ImageNet's triple and 384x384. A backbone that declares nothing falls back to
exactly the old constants, so the no-information path is the previous behaviour
rather than a third one. Interpolation and crop ratio are deliberately *not*
adopted: those describe timm's evaluation transform for a full image being
centre-cropped, and this feature's input is already a tight egocentric crop, so
honouring a 0.9 crop ratio would discard the border a discriminative marking may
sit in. `image_size` stays a parameter but defaults to `None`, meaning *follow
the backbone*; a value pins an override. The resolved configuration is written
into the exported checkpoint (`format_version` 1 → 2), so reloading a fitted
model reproduces the preprocessing it was fitted with even if the upstream
repository changes underneath it.

**The default weights are permissively licensed.** `model_name` defaults to
`timm/swin_large_patch4_window12_384.ms_in22k_ft_in1k` (MIT) — the same Swin
architecture MegaDescriptor fine-tuned, carrying ImageNet-22k weights instead of
wildlife ones. `BVRA/MegaDescriptor-L-384` stays documented and is one parameter
away; it is CC-BY-NC-4.0 and remains the right choice for academic wildlife
re-identification, where it substantially outperforms an ImageNet backbone at
telling individual animals apart. Mosaic distributes no weights: whichever
backbone is named is fetched at run time under its own license. `docs/licensing.md`
gains the backbone table and says plainly that the default is the shippable
option, not the measured one. Unlike `kpms`, there is no acceptance gate — the
restricted component here is a value the user types, and the default is
permissive.

**A clean break, and an identity-neutral one.** `global-identity-megadescriptor`
resolves to nothing. The feature registry has no alias mechanism, and `mosaic
reconcile` categorically cannot carry a slug rename — it enumerates directories
under `features/`, and a run whose slug no longer resolves is reported
`unresolvable_pre_provenance` with nothing moved. But the rename moves no
digest: a feature's own slug is not in its hash payload, and every `Params`
field name survived, so a run that pins the three defaults that did change —
`model_name`, `image_size`, `weights_name` — mints byte-identical `0.1-8aebe700d2`
under the new name. A golden case pins exactly that. The feature therefore stays
at version `0.1`, and `FEATURE_IDENTITY_SCHEME` stays `5`: the shape of the
hashed payload is unchanged, only default values inside it. A dataset holding
runs under the old slug keeps them, unreachable by name; re-run under the new
slug, pinning `model_name` if the analysis used MegaDescriptor.

**Contract surface: nothing moved.** No sibling repository references any
identity slug — mosaic-api, mosaic-app, mosaic-queue and trex reference none of
the three. The `mosaic-behavior>=0.7.0` floor owed since M7 stands.

## 0.8.0 — T-Rex checkpoint interop

**The identity checkpoints mosaic wrote were not loadable by T-Rex, and the ones
T-Rex wrote were not loadable by mosaic.** Both directions failed on the module
tree. mosaic built the V200 as an `nn.Sequential`, so its state_dict keys were
positional (`0.weight`) where T-Rex's are named (`model.conv1.weight`). Reading a
real T-Rex checkpoint raised. Writing one was worse and quieter: T-Rex loads with
`load_state_dict(strict=False)` and only *warns* on a key mismatch, so a
mosaic-exported `.pth` passed to `visual_identification_model_path` produced a
**randomly-initialised network and a log line**. `GlobalIdentityModel` has
documented that export as T-Rex-loadable since it was introduced; it was not.
Both networks now mirror T-Rex's tree — a wrapper whose children are `normalize`
and `model` — so the keys agree by construction rather than by string surgery.

**`V118_3`'s `bn4` was the wrong normalization layer.** T-Rex uses
`nn.LayerNorm`; mosaic used `nn.BatchNorm1d(track_running_stats=False)`. The two
expose an identical state_dict — `weight` and `bias`, no running statistics — so
a checkpoint cannot distinguish them and the wrong one loaded clean while
computing different math. Measured against a real 4-mouse checkpoint, using
T-Rex's own TorchScript as the oracle: `max|Δlogit| = 10.36` and 12% argmax
agreement, plus a hard crash at batch size 1 and predictions that changed
depending on which other crops shared the batch. With `LayerNorm` the same
checkpoint reproduces T-Rex exactly. Anything inferred from that class's
predictions before 0.8 should be recomputed.

**Input normalization is now a stated contract, not an assumption.** T-Rex's
`Normalize.forward` differs across builds: some compute `(x / 255 - mean) / std`,
some pass raw `[0, 255]` through, and some ship the statistics in the checkpoint
as `normalize.*` buffers. mosaic assumed the first, silently. It is now the
`input_normalization` parameter (`"imagenet_scaled"` | `"raw255"`), recorded in
exported metadata and detected on load: buffers in the file win and their values
are used verbatim, metadata is consulted next, and a checkpoint that states
neither is genuinely ambiguous — mosaic keeps its previous behaviour and warns,
naming the override. Existing mosaic exports therefore keep their meaning.

**What moved, for a reader downstream:**

- `global-identity-model` is at `0.2`. Its `run_id` moves and every existing run
  recomputes. Network numerics are not part of the `run_id` payload, so without
  the bump `load_state` would have adopted a checkpoint the previous code wrote.
  One golden line moved; one was added, closing a `scope-a`/`scope-ab` pair the
  corpus claimed to keep but did not.
- A new `input_normalization` param on that feature.
- **The exported `.pth` changed shape**: named `model.*` keys, optional
  `normalize.*` buffers, and `input_normalization` / `architecture_version` /
  `model_type` / `class_labels` / `mosaic_checkpoint_version` metadata. Metadata
  stays primitive because T-Rex reads these files with `weights_only=True`.
- A TREx run that passes such a file to `visual_identification_model_path` **as a
  bare path** gets a new `run_id`: an unregistered path is identified by its
  digest, and re-exporting changes every byte. A run that passes a training
  `run_id` instead is unaffected. Same narrow population as the 0.5.0 note below.
- `input_shape` is `(W, H, C)` in both exporters. T-Rex compares it exactly, so
  the V118_3 exporter's previous `(H, W, C)` was a hard load failure there for
  any non-square crop. Files already written the other way still read correctly:
  the old exporter's `"architecture": "v200-native"` marker identifies them.
- `TRexNativeIdentityNetwork` is now `TRexV118_3IdentityNetwork`, in
  `model_library/trex_v118_3_identity.py`. **Renamed without an alias.** It was
  never a V200 — it is T-Rex's `V118_3`, as its own checkpoints say. Checkpoints
  written by mosaic ≤ 0.7 still load, through a positional-key shim that warns
  and is removed at 0.9.
- `V118_3` gained the three `Dropout2d(0.05)` layers T-Rex has and mosaic
  omitted. Inference is unaffected (dropout is identity in eval mode); training
  now regularizes as T-Rex does.

**Tests, where there were none.** Nothing previously constructed either network,
ran a forward pass, or exercised a checkpoint round trip — the whole suite stayed
green through all of the above. `tests/test_trex_checkpoint_interop.py` pins the
forward output against T-Rex's own classes, the normalization contract, batch
invariance, the key layout, the `(W, H, C)` orientation, and the legacy shim;
`tests/test_trex_checkpoint_real_weights.py` (slow, opt-in via
`MOSAIC_TREX_MODELS_DIR`) pins agreement with real deployed checkpoints using
T-Rex's TorchScript sidecar as the oracle — the only test that covers a build
whose preprocessing the current source no longer represents. torch runs in its
own CI job.

**A hazard these tests uncovered, which is not fixed here.** torch and xgboost
each bundle an OpenMP runtime, and a process holding both segfaults on macOS —
in either import order, inside whichever is first asked to do real work. xgboost
is a core dependency and torch the optional `identity` extra, so **a session that
trains an identity model and then an XGBoost classifier can crash**, with no
Python traceback. Nothing imported torch before these tests, so the suite had
never met it. `tests/conftest.py` now pins `OMP_NUM_THREADS=1`, which holds for
the suite; the usual `KMP_DUPLICATE_LIB_OK=TRUE` does *not* stop it here and is
documented as able to produce silently wrong results. The real fix is an
environment with one OpenMP runtime, which is outside this change.

**Owed.** mosaic still does not write the TorchScript `*_model.pth` sidecar that
T-Rex writes beside every checkpoint and falls back to when a state_dict load
fails. Reading one is supported; writing one needs a TorchScript-clean forward.

## 0.7.0 — M7, reconcile

**A dataset can now be brought forward after an identity change, in place.** Every
milestone up to here makes a change loud rather than silent -- a new scheme marker,
a moved digest -- but leaves the actual migration to a full recompute. `mosaic
reconcile` (and `Dataset.reconcile`) is the pass that recomputes each feature,
tracks, and label identifier from the current code, compares it against the one on
disk, and -- where the recorded provenance confirms the recipe is unchanged --
re-addresses the artifact under its new identifier rather than recomputing it: the
directory moves, the index rows and `params.json` are restamped, the scheme marker
is refreshed, and the index is backed up first. It runs bottom-up, so a moved
tracks or label variant carries its feature consumers to their new identifiers in
the same pass.

**It never guesses.** A run whose recipe cannot be confirmed unchanged -- one that
predates the scheme marker, whose upstream was never pinned, or whose digest moved
under the *current* scheme with nothing to explain it -- is reported and left where
it is, to be recomputed by an ordinary run. A version bump is a new recipe, not a
re-address: the recomputed identifier keeps the run's recorded version, so bumping a
feature or converter version leaves existing runs `ok`. The pass reads the
`.identity_scheme` marker each run was minted under, so it is idempotent and
resumable -- a re-run over an already-migrated dataset reports every run `ok`.

**Dry-run by default.** `mosaic reconcile --manifest <ds>.yaml` reports what would
move as a classified list (`ok`, `scheme_stale`, `identity_shift_relocatable`,
`identity_shift_recompute`, `unresolvable_pre_provenance`); `--apply` performs the
confirmed re-addresses and marker refreshes; `--only <kind>` narrows to one artifact
kind; `--json` emits the report. A full run also folds in the two cheap index-hygiene
passes -- dropping dangling rows (`reindex`) and rewriting non-portable `abs_path`
cells (`make_portable`). The heavier media and tracking passes stay their own
commands: `reprobe-media` (source drift), `prune-media` (stranded transcodes), and
`sweep-tracking` (expired working directories) probe or delete and carry their own
reports. `--force` is reserved for a future destructive path; the forward pass
itself produces nothing to delete.

**Contract surface: nothing moved.** M7 is mosaic-library-only. `Dataset.reconcile`
and the reconcile engine are imported by no sibling repo, and none of the five
`mosaic` symbols `mosaic-api` imports changed. The `mosaic-behavior>=0.6.0` floor
owed since M6 becomes `>=0.7.0`.

## 0.6.0 — M6, labels

**Converted labels now have the provenance and identity tracks already had.** A
converted label set used to live at `labels/<kind>/<group>__<seq>.npz`, flat, with
nothing recording which recipe produced it or what it was made from. It now lives
under `labels/<kind>/<run_id>/<group>__<seq>.npz` behind a single typed
`labels/<kind>/index.csv`, one index per kind, mirroring `tracks/`. The row carries
the converter identity, the op run behind it, and `consumed_source_roots` — which
distinguishes a **scored** set converted from an upload (`labels_raw`), a
**derived** set (the seam exists; no producer does this yet), and an **authored**
set minted in-process (id-tag columns, empty `run_id`, still flat).

**New source root: `labels_raw`.** It joins `media_raw` and `tracks_raw` as a
place that holds only what a person uploaded, with its own composition hash over
the raw-file checksums, so a label upload moves the identity of everything
converted from it exactly the way a track upload does. A dataset created before
this gains the root on load; nothing on disk moves for it.

**The label-converter extension point changed.** A `LabelConverter` now returns
`list[LabelEntry]` — data — and the `Dataset` writes the `.npz` and the typed row,
the same split `tracks` made. Converters carry a version and typed `Params`, are
keyed by `(source_format, label_kind)`, and register through
`core/label_converter.py` rather than `dataset.py`. A custom label converter
written against the old protocol must move to returning entries; the four built-in
converters and the templates already have. `convert_all_labels()` re-converts once
on a dataset converted before this release, because the output path changed.

**Feature identity now covers which label set a run read.** `compute_run_id` gains
a `_labels` term and `FEATURE_IDENTITY_SCHEME` moves 4 → 5. As with `_tracks`, the
term is omitted when there is nothing to say, so a run that reads no labels keeps
its identifier and the golden corpus moved zero lines — the shift is confined to
features that consume labels. `labels_run_id` is the additive selector, keyword-only
on `run_feature` and `Dataset.run_feature`, defaulting to today's behaviour.

**Migration both ways.** `migrate_labels_raw` copies label rows out of
`tracks_raw` into `labels_raw` (files stay where they are); `revert_labels`
flattens the variant directories back to the old flat layout and restores the
untyped index. Rearranging a sequence that carries labels is still refused — the
frame-index remap that would make it safe is not built.

**Contract surface: nothing moved.** M6 is mosaic-library only. The label-converter
registry, `LabelEntry` and the labels index are imported by no sibling repo, and
none of the five `mosaic` symbols `mosaic-api` imports changed. The
`mosaic-behavior>=0.5.0` floor owed since M5 is now `>=0.6.0`, and
`MINIMUM_MOSAIC_VERSION` in the contract test — still `"0.1.0"`, still passing
vacuously — is owed the same fix. Authoring internal scoring in Dolt and
projecting it into `labels_raw` on commit stays future work.

## 0.5.0 — M5, consolidation

**Tracker intermediates moved to `_tracking/`, and inference lost its root.**
A TREx, SLEAP or Lightning Pose run now writes under `_tracking/<tool>/<run_id>/`
instead of `tracks_raw/trex/…`, and model inference writes under
`_tracking/<infer-kind>/<run_id>/` instead of a top-level `predictions/`. So
`tracks_raw` holds only what a person uploaded, which is what lets a raw-track
scan tell source from byproduct.

**A dataset created before this keeps its own layout, deliberately.** Loading
one adds the `_tracking` roots it never declared — otherwise anything keyed on
them raises — but a `trex` root already reading `tracks_raw/trex` is **left
exactly where it is**. Repointing it would orphan every run on disk and strand
the index naming them. The consequence to know: on such a dataset the tracker
keeps writing inside `tracks_raw`, where a `*.npz` scan of that root will index
its per-individual intermediates as user raw tracks and fold them into the
sequence's composition. If that matters to you, move the directory and update
`roots.trex` in `dataset.yaml` by hand; nothing does it for you, and the sweeper
refuses to run at all while a tracker root sits inside a source root.

**New: `mosaic sweep-tracking`.** Deletes tracker working directories that are
finished and past their retention window — 14 days for tracker output, 3 for
inference audit parquets — dry-run by default. It never touches work in
progress: a directory a live execution holds, one this dataset's index does not
yet name, or one carrying no mosaic marker is reported and left alone. Rows go
before files, so an interrupted sweep leaves rows naming absent directories,
which `mosaic reindex` repairs.

**`mosaic reindex --root` covers every root, not just `features/`.** The
`_tracking` indexes were reached by no reindex, prune or portability pass at
all, so a working directory removed by hand left a row naming it forever.

**New: `promote_correction`.** A corrected track set copies into
`tracks_raw/<entry>/` as `corrected.rev<N>`, an append-only series — nothing is
overwritten, and each revision moves that sequence's composition, which is what
invalidates the artifacts built from it. Blocked while derivatives exist; forcing
promotes and deletes nothing.

**Roots must resolve inside the dataset.** `set_root` and `new_dataset_manifest`
refuse one that does not; a dataset already holding one still loads. **`abs_path`
is unchanged and stays able to point outside** — that is how a second dataset
references a video living inside a first without copying it, and it is the
mechanism that replaced shared-video membership.

**Contract surface: two additions, no removals.** `index_media` gains
`media_layout="per_sequence"`, which reads `(group, sequence)` from the entry
directory the control plane already writes — the default is unchanged, so no
existing dataset is re-identified. `Dataset.sweep_tracking` and
`Dataset.reindex` are new. `InferenceIndexRow`, `inference_index` and
`prediction_index_path` are **gone**; nothing outside mosaic imported them, and
every column of that row survives on the tracks row or in
`tracks/<variant>/params.json`.

Identity moved for one narrow population: a TREx run that sets
`visual_identification_model_path`, which is now resolved to the model's
identity rather than carried as a path. Both golden corpora otherwise gained
lines and moved none.

Owed to `mosaic-api`: raise the floor to `mosaic-behavior>=0.5.0`, and fix
`MINIMUM_MOSAIC_VERSION`, still `"0.1.0"` and so passing vacuously against the
`>=0.4.0` already declared.

## 0.4.0 — M3, source identity

**Every transcode derivative was renamed and relocated.** A derivative now lives
at `media/transcode/<video_uuid>.<recipe_hash>.<target>.mp4`, named for the video
it came from and the recipe that produced it. It used to be named for the video's
*position* within its sequence, directly under the media root — so reordering two
videos renamed both and re-encoded both, in place and without a transaction, and
a crash mid-loop left an index row pointing at another video's frames. The suffix
was additionally empty for a single-source sequence, so adding a second video
renamed the first one's derivative. Both are gone: a reorder now touches no
derivative file at all, and the transcode job is idempotent and skippable.

This is the most observable thing in the release. **A dataset transcoded before
it holds files no current name resolves to**, and clearing them is the whole
migration — `scripts/clear_transcode_derivatives.py`, dry-run by default, then a
re-run of the transcode job rebuilds whatever is wanted. Nothing is lost by
waiting; the old files are simply unreachable.

`media/index.csv` gained `recipe_hash`, additively, and reverting the release is
the reverse migration for the rows: reverted code reads the index through a
schema without that column, drops that cell and no other, and every forward link
still resolves. The *files* are the half a revert does not undo, and a revert
also reintroduces the path-keyed derivative matching this release replaced with
uuid-keyed matching — a known defect, which is the one way this differs from M2's
purely additive break.

**New: `mosaic prune-media`.** Deletes transcode derivatives that no forward link
reaches — the ones a retuned recipe leaves stranded. Dry-run by default, with an
age window so it cannot race a running encode, and it refuses to delete a
derivative whose source is no longer indexed, since that may be the last copy of
an archived video. `--relink` repairs instead of deleting where a current recipe
would reproduce the file. It does not replace the sweep script above: pre-rename
derivatives sit outside its blast radius, and the two reaches are disjoint.

**Transcoding is now refused on a dataset with no `media_raw` root.** There,
`media/index.csv` *is* the originals index, so the job was appending derivative
rows into it and writing links that routing then ignored — wasted work, and an
originals index left holding rows only `recipe_hash` distinguished from
originals.

**A new file per source root: `<root>/sequences.csv`.** One row per sequence,
holding the composition hash of what that sequence is made of — the ordered video
uids for `media_raw`, the raw-file checksums for `tracks_raw`. Written by the
four index writers as a projection of the index they just committed, and read
through `read_sequence_index`. Absent reads as empty, so a dataset that has never
been re-indexed behaves exactly as before.

**And one per dataset: `<base_dir>/sequences.csv`.** A sequence's *label*, as
distinct from its token. `Dataset.display_name` / `set_display_name` /
`display_names` are the surface; relabelling touches this file and nothing else,
so it cannot move a directory or invalidate a run. `(group, sequence)` remains
what every filename, directory and index join key is built from.

**Identifiers move for one population.** A `scope_dependent` feature that
declares it reads a source root now carries that root's per-entry composition in
its identifier (`FEATURE_IDENTITY_SCHEME` 3 → 4). No feature in the toolkit is in
that population today — the eight scope-dependent features all read tables — so
in practice nothing on disk re-derives. The golden corpus moved zero lines.

Separately, `train` and `infer` identifiers move **only** where a model was
handed in as a bare filesystem path. A path is a mutable key: swapping the
weights reused the identifier, and moving unchanged weights minted a new one.
Both are now named by the weights' content digest instead. A model referenced by
its training `run_id` is unaffected. `TRACKS_IDENTITY_SCHEME` 1 → 2 for the same
reason, on inference variants only.

**New columns, all additive.** `assignment_source` on the media index records how
each row learned its `(group, sequence)`. `consumed_roots` and
`consumed_composition` on the feature index record what each entry was made from.
`base_digest` on the trained-model index. Every one reads back `""` on a row that
predates it.

**Checksums are on by default.** `Dataset.index_tracks_raw` and
`write_tracks_raw_index` now hash each source file (`compute_md5=True`), because
the `tracks_raw` composition is over those checksums and an off-by-default column
left every sequence's composition unestablishable. A digest is carried forward
when path, size and mtime all match, so a re-index re-hashes only what changed;
`mosaic index-tracks --no-md5` opts out and accepts an unestablished composition.

**Imgstores now carry an identity.** A store's `video_uuid` is its
`__store.uuid`, marked `identity_scheme = "imgstore/1"` so a reader can tell a
declared identity from a measured one. It is a mint, not a derivation: it cannot
be re-derived, so a re-probe cannot audit it, and chunks edited in place go
undetected. Existing indexes pick it up through `index_media` /
`write_media_index`, not through `reprobe-media`. Transcoding a store is now
refused by name rather than by accident.

**Contract surface.** `MEDIA_INDEX_COLUMNS` gained `assignment_source`, and
mosaic-api imports that list in six test modules. `resolve_model` now returns a
`ResolvedModel` record rather than a `(path, run_id)` tuple; mosaic-api does not
import it. Nothing else on the five-import contract surface moved.

## 0.3.0 — M2, versioned tracks

**Tracks tables moved.** A standardized table now lives at
`tracks/<op>.<version>-<digest>/<group>__<seq>.parquet` instead of
`tracks/<group>__<seq>.parquet`. The directory names the recipe that produced
it, and is the same identity already recorded in the row's `run_id` and
described in that directory's `params.json`.

This closes a defect rather than only tidying a layout. All five producers — the
three converter branches, the TREx bridge, the inference bridge — used to target
one flat path behind an `exists() and not overwrite` skip, so a second producer
for a sequence was **discarded with a success return**. Two tracker runs with
different settings each built a complete run-addressed tree under `trex/`, and
only the first reached `tracks/`.

**Read paths are unaffected.** Every reader resolves `abs_path` out of
`tracks/index.csv`, and no glob in the package walks the tracks root. Nothing on
disk is moved or deleted: tables written before this release stay where they are
and their rows keep resolving, so reverting the release resolves both layouts.

**`convert_all_tracks()` re-converts once, on a dataset converted before this
release.** The output path changed, so the overwrite skips no longer find
anything. That call is cell one of the CalMS21 and MABe22 notebooks and of the
getting-started guide. It is not destructive — the old tables and rows stay — but
it is not free either, and it then moves every downstream identifier for
features that read tracks, because of the next item.

**Feature identity now covers which tracks recipe a run read.** A run consuming
`tracks` used to record the bare literal in its digest, so two tracker settings —
which produce different numbers in the tables — shared one identifier, one
directory and one cache entry. `compute_run_id` gains a `_tracks` term, and
`FEATURE_IDENTITY_SCHEME` moves 2 → 3.

The term is **omitted when there is nothing to say**, which is what protects
existing work: rows written before tracks carried an identity have an empty
`run_id` and contribute nothing, and an absent key digests differently from an
empty one. A dataset that is not re-converted keeps every identifier it has.
Verified against the archived guppies analysis, whose identifiers are unchanged
and are now pinned in the golden corpus so the check needs no drive.

**`tracks/index.csv` may hold several rows per entry.** Its dedup key is the
`(run_id, group, sequence)` triple its sibling indexes use. Which row an entry
*resolves* to is decided in one place: an unlabelled row loses to a labelled
one, and two genuinely different recipes for one entry raise rather than guess.

**New selector, additive.** `tracks_run_id` is keyword-only on `run_feature`,
`Dataset.run_feature` and `load_values`; `run_id` on `Dataset.load_tracks`,
`Dataset.drop_entries`, and both sequence iterators; `--tracks-run-id` on
`mosaic run` for feature runs. All default to today's behaviour.

**Contract surface: nothing moved.** The five `mosaic` symbols `mosaic-api`
imports — `Dataset`, `MediaIndexScope`, `new_dataset_manifest`, `from_safe_name`,
`FEATURES`, plus `core.pipeline.media_index` and `write_media_index` — are
untouched, and mosaic-api, mosaic-app and mosaic-queue reference neither the
`tracks` root nor its index. `mosaic-api` still declares
`mosaic-behavior>=0.1.0`; the floor is two releases stale and is doing nothing.
Bump it to `>=0.3.0`.
