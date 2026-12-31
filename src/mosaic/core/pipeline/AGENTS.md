# mosaic.core.pipeline

This package owns feature execution, data loading, output writing, dependency
resolution and the typed indexes of a dataset. Features own computation only.

Layering, the one parquet writer and `run_feature` as the only path to feature outputs
are in the root `AGENTS.md`. The upward imports are in `core/AGENTS.md`. Source-space
publication and codec refusal are in `tracking/AGENTS.md`. Rules for the pipeline graph
are in `graph/AGENTS.md`.

## Cross-package rules

- **A run reports its coverage in its run-log.** `RunLogSnapshot` (`runlog.py`) folds
  `entries_written`, `cache_hit` and `tracks_variant`. Emit them before the terminal
  event (`tests/core/pipeline/test_job_contract.py`).
- **An uneven time axis is a run-log event.** A method that reads its rows as evenly
  spaced warns through `core/timebase.py`, and `run_feature` collects each warning per
  entry (`apply_noting_irregular_time`, also in a process worker) into a
  `time_irregular` event. `entries_time_irregular` counts them, `read_time_irregular`
  lists them, and the request and run status wires carry both. The event is neither a
  status nor terminal, and a reader that predates it folds the log as before
  (`tests/core/test_irregular_time_notices.py`).
- **Frames without a partner are a run-log event.** An entry whose feature notes its
  camera pairs writes one `views_unpaired` event, also when every frame has a partner.
  `entries_views_unpaired` counts the events that have an unpaired frame, and
  `read_views_unpaired` lists those with their pairs. The request and run status wires
  carry `entries_views_unpaired`, `views_unpaired` and `views_unpaired_has_more` beside
  the `time_irregular` fields, and so do `StepAttempt` and `mosaic status`
  (`tests/core/test_views_unpaired_status.py`).
- **Rows that the labels never covered are a warning.** A conversion that places events
  on tracks records `tracks_variant` in its labels variant and labels the frames of that
  table alone. `labeled_frames` (`labels_source.py`) gives each such file its extent,
  `labels_for_rows` notes the rows outside it that read a class
  (`core/_uncovered_labels.py`), and `load_values` and `run_feature` warn once
  (`UncoveredRowsWarning`), a process worker's rows included through `EntryReport`. No
  run-log event, id or row changes (`tests/core/pipeline/test_uncovered_label_rows.py`).
  A collector counts each row once, by its frame and individuals, so calls per
  individual add up and a second pass does not. Only what a run computes is counted: a
  run served from its finished result does not warn.
- **A behavior revision's losses are a run-log event.** `run_feature` counts the events
  and frames a run leaves out of each entry that reads a revision, from the resolutions
  its identity came from. It writes one `labels_left_out` event for each entry that
  loses any, cached or computed, after the attempt's `started` event and before any
  entry runs (`_report_labels_left_out`, `JobContext.labels_left_out`). The event
  records `key`, `revision_key`, `revision`, `unlinked_events`, `self_partner_events`,
  `overlap_frames` and `message`. `entries_labels_left_out` counts the events and
  `read_labels_left_out` lists them. The status wires, `StepAttempt` and `mosaic status`
  report both beside `time_irregular`. The event is neither a status nor terminal, and
  the run is not partial. A source whose read events are all unlinked in the tracks
  variant is refused instead, before any entry runs and before the run root is made,
  as is one whose revisions hold no sequence of the run's entries.
  `load_values` refuses the first through the same check and reads the second as
  unlabeled (`ResolvedLabelsSource.refuse_unlinked_events`, `refuse_empty_lookup`,
  `tests/core/test_labels_left_out_notices.py`).
- **A merge reports the rows and entries it leaves out as run-log events.** The merge of
  an entry collects an `UnmatchedRows` for each position that dropped rows, the entry's
  `EntryReport.unmatched` returns them from the worker, and `run_feature` writes one
  `rows_unmatched` event before the entry's `entry_end`. `build_manifest` records the
  entries of a run with a scope that the intersection leaves out
  (`ResolvedScope.entries_left_out`), and `run_feature` writes one `entries_unmatched`
  event. Under every scope those entries include the ones an unpinned `tracks` input
  loses to an unknown camera (`ResolvedScope.unknown_camera`). The event then carries the
  reason as `message`, and `run_feature` warns with it. `build_manifest` itself does not
  warn. A `resample-tracks` or `assign-arenas` run with a scope, which every recipe step
  is, writes the same event, with a `message`, for the entries of its scope that its
  source variant lacks, and a direct run without a scope writes none
  (`chained_tracks.check_source_rows`). `RunLogSnapshot` folds them as
  `entries_rows_unmatched` (the distinct entries with a `rows_unmatched` event) and
  `entries_unmatched` (the last event's count). The status wires and the `mosaic run`
  payload report both counts. Neither event is a status or terminal, and neither marks
  the run `partial` (`tests/core/test_unmatched_rows_events.py`).
- **A feature run with files ahead of its rows is `inconsistent` once it has ended.**
  `process_liveness.py` is the one rule for whether an attempt's process may still run.
  The inventory reads it over the run-logs (`IndexReader.run_ended`) for an unfinished
  run that holds a file without a row, and a plan asks such a run for those entries
  (`ArtifactView.unrecorded`). A run no log names has not ended
  (`tests/core/pipeline/inventory/test_inventory_scan.py`,
  `tests/core/pipeline/graph/test_pipeline_plan.py`).
- **A read site uses a per-kind lookup, and a write site an own-address function.** A
  dataset reads linked data through `tracks_rows`, `feature_rows`, `feature_run_roots`,
  `feature_run_file`, `feature_run_file_location`, `fit_state_root`,
  `readable_feature_storages`, `frame_rows`, `frame_run_file`, `label_series_rows`,
  `labels_rows`, `readable_label_kinds` and `run_coverage`, which walk
  `Dataset.lookup_order(kind)`. A site that writes, removes or reconciles stays on
  `feature_run_root`, `feature_index_path`, `read_tracks_index`, `tracks_table_path`,
  `frames_run_root`, `list_frame_runs`, `model_index_path`, `read_label_series` and
  `read_labels_index`. A linked dataset is then not written
  (`tests/meta/test_link_reads.py` names both sets).
- **A lookup passes `merge_linked_rows` the path columns it makes absolute.** A linked
  row's cell names a file of its own dataset, and an own cell stays as stored. The
  tracks lookup passes `TRACKS_ROWS_PATH_COLUMNS` (`abs_path` and the columns the
  portability passes rewrite), the converted labels lookup `LABELS_ROWS_PATH_COLUMNS`
  (`abs_path` and `source_abs_path`), the feature and label series lookups `abs_path`,
  and the frames lookup `abs_path` and `video_abs_path`. A new indexed path column joins
  its lookup's tuple (`tests/core/pipeline/test_linked_rows.py`).
- **One rule says whether a step needs too much memory.** `exceeds_memory_share`
  (`memory_limit.py`, `MEMORY_SHARE`) is used by the run's check
  (`check_memory_headroom`) and by the caution of a plan estimate. A memory
  threshold of a step is not written a second time
  (`tests/core/pipeline/test_memory_limit.py`).
- **`link_unreachable` is a refusal reason** (`LinkUnreachableError`). A plan problem at
  that `where` refuses a submission, and a step planned again at its start refuses
  itself alone (`graph/AGENTS.md`, "Planning"). It is raised where an offline link
  decides whether data is computed again, and an answer that a reachable dataset already
  gives does not raise it.
- **`track_universe.current_run_id` is the one rule for an unpinned `Result`**
  (`tests/core/pipeline/test_unpinned_result_rule.py`). A `DefinitionModel` is the
  exception: an unpinned one is refused, naming the candidate fits
  (`definitions/fit_run.py`), since an apply reads one fit. A built-in's unpinned model
  reference is refused first when the storage holds more than one fit, or when the run
  the rule would give applied a model and holds none (`applied_model.py`), so the rule
  pins it only where there is one fit and no later apply. A plan and a `Pipeline` do
  not check a reference that names the run of a fit they are still to run. A
  definition's run reference (a top-level `Result | None` field) is the second
  exception: `refuse_unpinned_reference` (`definitions/fit_run.py`) refuses an unpinned
  one at the start of `resolve_references`, naming the runs it could name. A definition
  that takes no inputs names no run at all (`refuse_reference_without_inputs`): its fit
  would record no referred table, whether or not the class declares `fits`.
- **A lock the filesystem refuses raises `IndexLockUnsupported`**
  (`core/pipeline/index_lock.py`) and is not degraded to an unlocked write
  (`tests/core/pipeline/test_index_lock_capability.py`). The lock is a POSIX record lock
  (`fcntl.lockf`) over the whole sidecar. It serializes writers across machines where
  the filesystem sends locks to its server, and GPFS did so for 20 hosts in a test. It
  does not make an NFS client read the latest index: a client can read an index another
  host replaced as its older version and drop that host's rows, without an error on an
  untracked index, so concurrent shared-mode writers on several NFS clients are not safe
  (attempt mode, below, is the path for several hosts). A shared-mode index on a network
  mount is tracked at its first write (below). A CIFS client that caches loses what
  other machines wrote in the same way, so every write under `index_lock` on a Linux
  CIFS mount without `actimeo=0,closetimeo=0` raises `IndexLockUnsupported`. The check
  is `refuse_caching_mount`, called at the top of `index_lock`, so the manifest, the
  selections, the definitions store, graph submit, the driver-lease takeover, the
  select-frames params, the arena layout files and the camera files refuse as an index
  write does, and a
  refusal creates no lock file and no directory (a writer that makes a directory or
  takes another lock first leaves that to `index_lock` or calls the check before, as
  `Dataset.mutate_manifest` does before the dataset lock). The one exemption is
  `index_lock(..., fenced=True)`, which the generation fence and the select-frames
  params rebuild of a commit pass, because every read under those is checked by a
  generation digest: attempt mode, the commit and `--accept-current` run on such a
  mount, except a producer that updates the manifest after its work, which calls
  `refuse_caching_mount` before the work (`convert_all_labels` does, and a division
  write refuses at its first manifest update, which precedes its rows;
  `test_caching_mount_producers.py`). A new writer that takes `index_lock` and reads
  without a digest passes no exemption. `MOSAIC_ALLOW_CACHING_MOUNT=1`
  (`ALLOW_CACHING_MOUNT_VARIABLE`), read at each write and stored nowhere, turns the
  refusal into a `CachingMountWarning` once for each mount in a process, for a dataset
  that one machine alone writes; any other value refuses. The message names `closetimeo`
  in the remount only when the mount shows that option
  (`tests/core/pipeline/test_index_lock_caching_mount.py`,
  `test_caching_mount_writers.py`). A CIFS client that caches also fails the open of a
  replaced file with `EINVAL`. `read_visible` and `stat_visible` (`visibility.py`) raise
  that as `OpenRefused`, a `FileNotFoundError`, so the fence and the verified readers
  retry it within the visibility limit as they do an absent file. Code that decides from
  an absence catches `OpenRefused` first: the fence takes a refused index for no base, not
  for an empty one, `index_is_foreign` looks again, and `VerifiedView` matches it with
  no record and returns the frame it holds, or waits. `read_sidecar` waits for a refused
  sidecar in the same way, and a commit takes a refused sidecar of the latest record for
  a refused look (`_Refused.sidecar`), not for damage to repair. A repair, an accepting
  commit and `sidecars_differ` read a sidecar through `_Observer.sidecar_bytes`, which
  tells a refused open from a file that is gone, and wait for it too. A cache keyed on the
  file's stamp reads inside `refused_opens()` and holds no answer when the block
  collected a path, because the stamp does not describe that answer:
  `cached_arena_lookup`, `cached_series_revision`, `overlaid_index`,
  `_cached_multi_camera_entries`, `cached_clock_rows`, `Dataset.media_rows_of` and
  `Dataset._rate_media_read`.
  `InventoryCache` holds the view with an unknown stamp for each such index, so the
  next `revalidate()` reads it again. A
  shared-mode writer of an untracked index reads it without a digest to check against
  and does not retry it. The errors of `read_declared_records`, `read_arena_layout` and
  `read_calibration_file` advise to set the file again, except where `is_refused_open`
  holds: the content may be good, so they give `refused_open_cause`. A new message that
  advises a repair does the same (`tests/core/pipeline/test_refused_open_retry.py`,
  `test_display_read_caches.py`, `test_refused_open_messages.py`).
- **A record lock belongs to the process.** Closing any descriptor of a lock file drops
  the process's lock, so code never opens a `*.lock` file of an index or of the dataset
  lock, and `sidecar_inode_key` reads a sidecar's `(st_dev, st_ino)` by `os.stat`. The
  in-process state is keyed by that pair, a per-sidecar `RLock` serializes the threads
  of one process, and an `os.register_at_fork` hook clears the state in a forked child
  (`tests/core/pipeline/test_index_lock_serialization.py`, `test_lock_fork_guard.py`).
- **Entries computed at once go through `EntryPool`** (`entry_pool.py`): `run_feature`
  and each op that sets `parallelizable` (`convert-tracks`, `resample-tracks`), which
  reads its workers from `ctx.parallel`. A worker stages a tracks table under a hidden
  `.stage-<execution_id>-<uuid>.staged` name beside its final one (`staged_tables.py`;
  a conversion outside an attempt names no attempt) and returns it with
  its index row (`TracksRowDraft`). The calling process, through `OrderedResults`, in
  submission order, publishes the tables in batches (`TableCommitter`: the tables of a
  batch move into place, then one write of the index records their rows, so a run is not
  quadratic in the index; a batch is due after `max_batch` tables, or after the longer
  of 10 s and four times the duration of the last write; a batch with a key collision is
  refused before any table moves), reports the failures and the progress, so the outputs
  do not depend on the worker count. The caller flushes the committer at the end of the
  run and when it stops early. Of two files naming one entry the first keeps it, or the
  last when overwriting. At its start the op removes the staged files of its own attempt,
  of an attempt whose last process, read from the last `started` of its run-log, has
  ended or is dead (`last_process_liveness`), and of no attempt, and leaves those of a shard that runs or whose run-log is not
  visible. A table with no row is made again, not skipped. A process worker reopens the
  dataset from its manifest path (`dataset_ref`, `worker_dataset`). An op that ends on
  an exception settles the pool first and publishes what its workers finished
  (`tests/core/pipeline/test_op_parallelism.py`). A cancel signals the run's process
  group, and an op's process workers, which keep the default dispositions, die of it. A
  pool that breaks while a cancel is requested ends the run `cancelled`, not `failed`
  with `WorkerProcessDied`, which `run_cost.stopped_for_memory` reads as a memory stop.
  A feature run's pool breaks on a cancel only through a second signal or a worker's
  death. A pool takes the caller's `cancel_check` and polls it for
  `CANCEL_ARRIVAL_SECONDS`, because the caller's SIGTERM handler can run after the pool
  sees the break (`tests/core/pipeline/test_parallel_run.py`).

## Public types and imports

- The public typed API is in `types/` (`Inputs`, `Result`, `ArtifactSpec`,
  `InputStream`, `DependencyLookup`, the labels sources).
- `__init__.py` binds every public name on access through `mosaic.lazy_exports`,
  which imports the standard library only (`tests/meta/test_pipeline_lazy_exports.py`).
  The media ops and the conversion ops (`convert_ops.py`: `convert-tracks` and
  `convert-labels`, domain `tracking`) register through `ensure_core_ops_registered`
  (`ops.py`, `CORE_OP_MODULES`), which every reader of `OPS` in `ops.py` and
  `mosaic.tracking.register_ops` call.
  `reconcilable_index` imports the modules that register the core indexes.
- `register_op` refuses an op class that omits `scope_takes`, `scope_dependent` or
  `scope_camera`, and `check_scope_takes` (`ops.py`) alone refuses an op's scope.
  `scope_camera` (`mosaic.core.scope.ScopeCameraRule`) is `"narrows"` for
  `export-store`, which reads `Scope.cameras`, and `"refuses"` for every other op
  (`tests/core/pipeline/test_op_scope_declaration.py`).
- `types/__init__.py` binds on access too, and `types/feature.py`, `_utils.py` and
  `preprocess_layout.py` load no pandas (`tests/meta/test_params_cheap_import.py`). A
  module that a params model's consumer reaches imports `JsonValue` from
  `mosaic.core.json_value` and every other name from its defining module. No test
  guards this.
- `inventory/` imports nothing from `tracking` or `behavior`
  (`tests/core/pipeline/inventory/test_inventory_contributors.py`). Tracking facts
  arrive through the seams the root guide lists, plus the reader registries in
  `tracks_axis.py` (`register_frames_read_reader`, `register_tail_loss_reader`).

## Identifiers

- `compute_run_id` (`run.py`) names a feature run `<version>-<10 hex>` over `_params`
  (`identity_dump()`), `_inputs` and `_frame_range`, plus `_scope_entries`, `_tracks`,
  `_labels`, `_labels_content` (the sorted digests of the authored label files read: an
  authored row has no variant for `_labels` to name; recorded as
  `_scope.labels_content`), `_label_revisions` (the sorted `[key, digest]` of each
  label series revision read, never its origin, number or payload digest; a tag read's
  digest covers the definitions of the named tags, each name and its type, and no
  value; a behavior read's digest covers the categories read, and for a
  scope-dependent reader each of the run's entries' parts as well; the events of an
  entry affect a scope-free reader's cache check through the `behavior` root and not
  its id, `revision_digest`), `_overlap_frames`, `_join` (`InputJoin.identity_dump()`,
  the declared merge) and `_definition` (a feature definition's digest) only when
  present. A new term is omitted when absent, which leaves existing identifiers unchanged
  (`tests/core/pipeline/test_feature_run_id_golden.py`). The neighbors an overlapped
  entry read are recorded on its row and left out of the identifier. `params.json`
  records `_join` always, `null` when unset, as it does `_overlap_frames`, because
  `mosaic reconcile` replays an identifier from it alone (`RunParams.join`,
  `reconcile_features.py`). A field added to `InputJoin` joins `LATER_FIELDS`, and the
  dump leaves it out while it equals its default.
- `_definition` is the digest that names the version, from `definition_digest`
  (`definitions/store.py`): the SHA-256 of the source, or with helper files the SHA-256
  of a JSON text that names the SHA-256 of the source and of each helper under its
  module name. The declaration, the writer and the loader all call it. A change to it
  moves run ids.
- A definition's sidecar is written at the version of the newest field it records
  (`sidecar_format_version`, `definitions/sidecar.py`), so an older toolkit refuses
  only what it cannot read: 1 none of the following, 2 `run_tables`, 3
  `multi_label_reader`, 4 a parameter's `descriptive_name` or `examples`, 5 `helpers`,
  6 a param that names another run. 7 is the next free one.
- `id_tags.read_id_tags` is the one reader of the `id_tags_v1` format, shared by
  `Dataset.load_id_labels` and `id-tag-columns`.
- `resolve_labels_source` (`labels_source.py`) resolves each labels source once, to its
  lookup, its `_labels` variants and its `_labels_content` digest from one selection of
  the kind's rows, and `run_feature`, `resolve_feature_identity`, `verify.py` and
  `_resolve_dependencies` take the identity terms and the lookup from that one
  resolution. It takes a pinned `labels_run_id` as given, as a pinned `tracks_run_id`
  is, so a run planned before its labels are converted is named as it executes
  (`tests/core/pipeline/test_labels_identity.py`). `load_values` keys its lookups by the
  source's position among its labels sources, not by kind.
- The tracks variants a run read enter `_tracks`, and the storage directory name
  (`derive_storage_name`) leaves them out. `features/<name>__from__tracks/` stays one
  directory and one index whatever the number of variants in a dataset.
- A storage name over 255 UTF-8 bytes becomes `<slug>__from__<head>~<10 hex>` within
  160 bytes (`derive_storage_name`). Names that fit are unchanged. No slug or literal
  input name contains `~` (`tests/meta/test_storage_name_marker.py`). An encoded claims
  component over 255 bytes becomes a head and a `~` digest of the whole storage name
  (`graph/claims.py`). Cleanup treats a `~` storage of unknown params as reading every
  run (`tests/core/pipeline/graph/test_pipeline_recipe.py`,
  `tests/core/pipeline/graph/test_pipeline_cleanup.py`). The rule lives in
  `storage_names.py`, which imports only the standard library, because the status reads
  reach it through the claims store (`tests/meta/test_status_imports.py`).
- Tracking ops and tracks variants are `<kind>.<version>-<10 hex>` (`op_identity.py`).
  The version is a visible segment and is not hashed. `extract-frames` is carved out
  and frozen, because mosaic-api stores its identifier in annotation paths. Transcode
  folds its version into the digest instead, because its output is a filename with no
  directory level (`tests/core/pipeline/test_op_identity.py`,
  `tests/core/pipeline/test_op_identity_golden.py`).

## Index files and locks

- Every index file is written by `write_index_file` (`index_commit.py`), and it
  writes the file in one of three ways. In shared mode on an untracked index it
  takes `index_lock` (`index_lock.py`), reads the rows as text, calls the
  caller's `build` callback and writes its frame atomically, unless the index
  sits on a network mount (below). On a tracked index, one that has generation
  records, the write is one generation of the fence below, which takes the lock
  itself and hands `build` the verified base. In attempt mode it writes no
  index: the process records the change in its rows file, and a commit writes
  it. `build` is pure: it returns the new frame (or `None` for no write) and a
  value for the caller. An index absent before the call stays absent when
  `build` raises or writes nothing. Most indexes are typed `IndexCSV`s
  (`index_csv.py`), whose mutators call it. The media index is written by
  `write_media_index_rows` (`media_index.py`), which writes `media_index_frame`
  (`media_frame.py`), and by `write_media_index_backed_up`, which also backs up
  what it replaces. It keeps `build` pure and writes the backup after the
  commit, from the base of the build that wrote. Another call that writes or
  replaces a file, or takes an index lock, fails
  `tests/meta/test_index_writes_go_through_commit.py` until it is listed there,
  and none of the listed locks guards an index. A caller never holds an index's
  lock around the call: `write_index_file` raises `RuntimeError` for a thread
  that already holds it (`index_lock_held_by_this_thread`), because the lock
  nests within a thread and the fence releases it for every wait. The
  `dataset_dir` argument takes the dataset lock shared before the index's lock.
- A process in attempt mode (`MOSAIC_ROWS_BATCH` names a batch) applies no index write.
  `job_context` creates the attempt's `AttemptRecorder` (`index_commit.py`) before the
  `started` event, which names the batch and the rows file (`rows_batch`, `rows_file`);
  the recorder writes each mutation that `write_index_file` is given to the rows file,
  `fsync`s it, and then logs a `rows` event, which it `fsync`s too and which, like each
  `alive` line, names its process (`host`, `pid`, `boot_id`, `pid_ns`, as `started`
  does). `fold_run_records` and `last_process_liveness` leave out such a line of
  another process, and the commit's wait ends at the writer's last line plus two
  intervals, `APPEND_VISIBILITY_SECONDS` and the visibility limit when that is sooner
  than its other deadlines. The attempt's terminal event carries `rows_final` after
  the trailer. A write that changes the index without naming a change it can record,
  or that a context other than the recorder's makes, raises `DirectIndexWriteRefused`,
  and `ensure` and an attempt-mode write take no `index_lock`, which would create an
  absent index. A dataset on a mount outside NFS, GPFS and a local disk warns
  `UnprobedMountWarning` at the start
  (`tests/core/pipeline/test_attempt_mode.py`). The recorder is registered
  in the context of the thread that opened the attempt (a `ContextVar`), so two jobs in
  two threads of one process record into their own files, and an index write from a
  thread a job starts is refused as one from a process with no recorder is. A producer
  writes every index record and every sidecar of an index from the thread of its job. A
  pool worker, a thread or a process, writes none: it computes, and it returns what the
  job's thread writes from the pool's result callback, as a conversion worker returns its
  variant's record on `TrackFileOutcome.variant_record` and the job's thread calls
  `Dataset.record_tracks_variant`. The same holds for `entry_ended` and `entry_rowed`
  (`tests/core/pipeline/test_attempt_mode_producers.py` runs each producer with two
  workers in both modes). `job_context` runs the commit of an attempt that is its own
  batch through its `commit_own` argument, which `run_feature`, `run_op` and the tracker
  driver pass as `commit_own_attempt`: `commit.py` runs its own attempt through
  `job_context`, so `job.py` imports no commit module
  (`tests/meta/test_job_commit_layering.py`).
- **A rows file is one process's record of its index changes** (`rows_file.py`,
  a leaf over `mosaic.runlog` and `raw_companions.py`). It is
  `.mosaic/rows/<batch>/<execution_id>.<process>.jsonl`, where `<process>` is a
  ULID that `job_context` mints once for the attempt, and a shared-mode writer
  of a tracked index records to `.mosaic/rows/direct/<process>.jsonl`. The
  directory lies outside every index root. `RowsWriter` creates the file with
  `O_EXCL` and `fsync`s its header (`rows_format`, `batch`, `execution_id`,
  `process`, `task`, `host`, `boot_id`, `pid`, `mosaic_version`) before the
  `started` event names it. `task` is `MOSAIC_ROWS_TASK`, else
  `SLURM_ARRAY_TASK_ID`, else empty. Each later line is a numbered record
  (`append`, `drop_entries`, `update_cells`, `finish`, `media_rows`,
  `media_link`, `feature_params`, `variant_params`, `variant_correction`,
  `raw_digests`, `replace`), and a process that ends normally writes
  `{"op": "end", "count": n}` and `fsync`s it before its terminal event. A
  record is acknowledged once a `rows` event covers its sequence number, after
  the `fsync`. `parse_rows_file` reports the first sequence number it cannot
  vouch for, which a hole, a NUL run, an undecodable line or a torn tail
  leaves, and the commit decides what it means. A process with its own terminal
  event must show the counts of its `rows_final` with no gap below them, and a
  count that stays invisible past the visibility limit raises `RowsFileCorrupt`
  and drops nothing. After any other end (a terminal written by the gate or the
  launcher, or a dead heartbeat) the commit waits until the attempt's deadline, at
  most the limit, and then takes the records up to the first gap and reports the
  entries past it. A newer `rows_format` and a record kind the commit does not know
  raise `RowsFileCorrupt`. The local exception to `rw-safe-concurrency` is here: a
  rows-file append is not atomic, as a run-log append is not. Each file has one
  writer, each append is `fsync`ed before a `rows` event acknowledges it, and
  holes and torn tails are read by rule. Every other index write stays locked
  and atomic (`tests/core/pipeline/test_rows_file.py`).
- **A tracked index is rewritten through the generation fence** (`generations.py`,
  `commit_generation`). `.mosaic/index-generations/<key>/<N>.json` is a write-once
  record of generation N. It holds the digest the writer read (`base`), the digest it
  publishes (`digest`), the rows-file ranges that turn one into the other (`applied`),
  the sidecars it writes with their digests (`sidecars`), `pending_finishes`, `left_out`
  and the writer's `token`. A writer observes the highest record M and reads the index,
  and the base is current when its digest equals M's. It builds over that base into a
  temp file, creates `<M+1>.json` by `os.link` of a complete temp record (an exclusive
  create that leaves no unparsable record when the creator dies), writes the sidecars,
  and renames the temp file over the index. A writer that loses the link removes its
  files, observes again and builds again, so `build` runs once per lost link. Every wait
  releases `index_lock` and counts against the visibility limit (`visibility.py`, 1800 s
  or `MOSAIC_VISIBILITY_LIMIT_SECONDS`), which restarts when a newer record becomes
  visible and starts the backoff again. `wait_until` is the one wait: the commit's
  passes and its wait for the tasks of an array use it too, with `not_before` for the
  time an attempt that just ended or showed its `started` has still to be given. Past
  it a writer raises `IndexGenerationStale` and writes nothing. A mount
  that refuses hard links raises `IndexFenceUnsupported`. An index with no record is
  untracked, and its first commit makes record 0 with `base` equal to `digest`, so a
  dataset that has seen one attempt-mode commit has tracked indexes and every writer of
  them, shared mode included, commits generations
  (`tests/core/pipeline/test_generation_fence.py`).
- **A wait changes directories only for a writer.** On an NFS mount served by two
  servers, a file written through one can stay unseen through the other until its
  directory changes, past any limit. Inside `directory_changes_allowed(base_dir)`,
  `wait_until` creates and removes a `.visibility-*.tmp` file (`change_directories`) in
  `directories` and in those `also_changed` returns, first after 120 s or half the limit
  when that is sooner, and again at that interval. A limit of 0 disables the changes. A
  caller whose look refreshes directories itself names them in `also_changed`. A
  directory that this host does not see is changed in its nearest existing parent. The
  wait does not create directories, and a refused change does not fail it. Changes stay
  at or below `base_dir`, which excludes a linked dataset. The permission is off by
  default. A new writer that waits outside an attempt enters
  `directory_changes_allowed(base_dir)`. A reader does not: read-only verbs, dry runs
  and sizing calls, `step_input_size` and its parent waits included, must not write.
  These enter it: a tracked attempt (`job_context`, and `run_op` for the scope and
  target it reads before the attempt opens), the commit (`commit_batch`,
  `commit_tasks`), an index write or repair through the fence (`generations._settled`),
  the re-read of an expected-entries record whose name is taken, the waits of a pipeline
  step before its attempt opens (`graph/step.py`, which includes the call of `pipeline
  settle` that records a step), the body of `mosaic run`, and
  `Dataset.reconcile(apply=True)`. A thread started inside the context and a pool worker
  do not have it. Code that empties a run root unlinks with `missing_ok=True`, because a
  waiter may remove its file under it (`tests/core/pipeline/test_visibility.py`,
  `test_verified_view.py`,
  `test_view_sidecars.py`, `graph/test_parent_commits.py`, `test_claim_liveness.py`,
  `tests/cli/test_cli_read_only.py`; the hidden file is `hidden_until_changed` in
  `tests/helpers/shared_fs.py`, checked by `tests/meta/test_shared_fs.py`).
- **A commit placed late changes the batch's directories before it accepts a loss.** A
  commit of attempts other than its own changes `.mosaic/rows/<batch>/` and the run-log
  directory once at its start. A change settles after 15 s, or a quarter of the limit
  when that is sooner. When a look first finds an attempt's deadline passed, the attempt
  is held until the latest change at that moment has settled. Later changes do not move
  the hold, so slow looks cannot postpone a commit without end. During the hold the
  commit does not take a rows file that is missing, short or without a reported count.
  A process dead on this host is still taken at once. `commit_tasks` does not resolve the
  tasks of an array before the opening change has settled, which lets it see a hidden
  rerun of a failed task. A batch of one with no record is taken to have none only from
  a look that began once the opening change had settled, so it can wait up to 15 s for
  a hidden record. A record that is found ends the wait at once. A limit of 0 skips the
  change and the hold
  (`tests/core/pipeline/test_commit_wait.py`, `test_commit_tasks.py`).
- **A shared-mode index on a network mount is tracked at its first write.**
  `_dataset_of_shared_index` (`index_commit.py`) tracks an untracked index when
  `_mount_is_shared` reads the mount of its directory (`mount_of`) as any type
  but a local disk (`_LOCAL_DISKS`, `SILENT_FILESYSTEMS` without `nfs`, `nfs4`
  and `gpfs`), so `nfs`, `nfs4`, `gpfs`, `cifs`, `smb3`, `smbfs`, `lustre` and
  a type nothing is known about. The write is then a generation of the fence,
  whose first record is record 0 with `base` equal to `digest`, found by the
  nearest `.mosaic` directory when `dataset_dir` does not hold the path. A
  local disk and a mount `mount_of` cannot report, as off Linux, stay
  untracked. A mount that refuses the hard link of a record raises
  `IndexFenceUnsupported` out of `commit_generation`, and `write_index_file`
  then re-checks, under the index's lock, that the index still has no record,
  warns once for each dataset in a process (`_warn_unfenced`, a `UserWarning`)
  and writes untracked. An index that already has records re-raises. An earlier
  release's later write to a tracked index is a foreign write: every writer
  stops and every verified reader waits the visibility limit and refuses
  `IndexGenerationStale` until `--accept-current`, and mixed releases on one
  network dataset are unsupported. `tests/conftest.py` reads every mount as local,
  so a test reads a mount table only where it patches one
  (`tests/core/pipeline/test_tracked_index_writes.py`).
- **A generation is incomplete, regressed or foreign, and only a writer repairs
  it.** A generation is incomplete when its record exists and the file holds
  its `base`, which a writer killed between the link and the rename leaves, or
  holds its `digest` while a sidecar the record names does not match. It is
  regressed when the file holds an older generation's digest, which a late
  rename leaves. A writer repairs either after it has observed the state for
  the visibility limit by its own boot clock and the record's writer is no
  longer live (`_writer_is_live`: `last_process_liveness` reads its run-log
  `ended` or `dead`, the one liveness rule, so a writer on another host stays
  live until its declared liveness window of silence has passed; a writer whose
  run-log reads `unknown` or does not exist is judged by its record's age, live
  while under two liveness intervals old): it replays the record's ranges over
  the base, checks the digest, writes nothing on a mismatch, and creates no run
  folder that is absent. `mosaic runs commit --repair INDEX` is the one verb
  that repairs a file no writer is about to rewrite (`repair_index`, over
  `repair_generation`): it replays the latest record and creates no generation,
  and a child that reads a regressed index refuses `parent_uncommitted` with
  the state `regressed` and names it. A reader waits
  (`verified_index_read(path, at_least=G)`, also the base of every commit),
  raises `IndexGenerationStale` after the limit and writes nothing. A file
  whose digest matches no record past the limit, or that is absent or empty
  while records exist and no kept temporary holds the latest generation, is a
  foreign write: commits to it raise
  `IndexGenerationStale`, and
  `mosaic runs commit -m dataset.yaml --accept-current INDEX`
  (`accept_current`) re-applies the `append`, `finish`, `media_rows` and
  `media_link` records of the retained generations over the file, skips a row
  that a later retained record removed (a `drop_entries` that names it, or a
  `replace` that does not hold it), and records the result as a generation with
  `foreign: true`. A commit never recreates an absent index empty
  (`tests/core/pipeline/test_generation_repair.py`).
- **Every index and sidecar read goes through the verified view**
  (`verified_view.py`, `process_view`). A process keeps, for each tracked index
  it has verified, the frame, generation and digest, and `VerifiedView.read`
  returns the file only when its digest is the verified one or a newer retained
  record's, which it verifies and keeps, and the held frame otherwise, so no
  read is older than the generation the process verified. An index the process
  verified nothing of is read once at the highest generation this host lists
  whose digest the file shows. A file that matches no listed record, with no
  frame held, waits on the reader's own boot clock from its first sight of the
  digest and refuses `IndexGenerationStale` after the visibility limit.
  `read_index_frame`, `IndexCSV` and every reader of an index take the view,
  and the overlay of an attempt's pending records applies over its frame. A
  reader that opens an index path itself fails
  `tests/meta/test_index_reads_through_view.py` until its read is listed there
  with the reason it is safe. `VerifiedView.read_sidecar` reads a file that a
  generation record names, a run's `params.json`, against the newest record
  that names it (`read_run_params(run_root, view=...)`). A read never writes
  and never repairs. Two modes change the wait. `display_reads()` (the CLI's
  `displayed_reads`, entered by the verbs that only show the dataset and by the
  MCP server's reads) returns a file that matches no listed record at once,
  keeps no frame and records no first sight, and
  `bounded_reads(deadline, unverified_digest=...)` ends a wait at a deadline on
  the boot clock with `ReadNotYetVerified`, which the sizing verbs `input-size`
  and `settle` report as exit 75, `not_yet_verified`, and as `index_unverified`
  or `parent_uncommitted` at the limit. `read_mode()` names the mode, and a
  process cache of index reads keys on it beside the file's stamp. A pool's
  workers read the generation their parent verified: `VerifiedView.ship` hands
  each submit the frames, process mode as private copies under
  `$TMPDIR/mosaic-view-<token>-<pid>-<random>`, which the pool removes and a
  later pool sweeps for a dead pid, and `ViewShipment.pinned` makes a worker
  read the shipped frame whatever the file shows
  (`tests/core/pipeline/test_pool_view.py`). Deciding readers take a root's
  compositions from its index (`sequence_index.composed_compositions`), not
  from `sequences.csv` (`tests/core/pipeline/test_view_compositions.py`).
- **`output_digest` records the bytes a row's output had when it was published,
  and a fenced entry is judged by it.** A row family with an output declares
  `output_column` (the column that names the output, `abs_path`) and
  `dedup_keys`, and its row class has an `output_digest` column
  (`register_row_family` refuses a family without both).
  `file_digest.output_digest` digests a file by its bytes and a directory by
  its listing, each file's relative path and size, leaving out names that begin
  with `.` (a claim marker, a takeover token, a writer's temp). The publisher
  takes it from the staged file before the rename:
  `atomic_write(on_staged=...)` calls back with the temp path,
  `atomic_write_digested`, `write_parquet_digested`, `write_output` (a feature's
  table) and `atomic_savez_digested` return the digest, `staged_file_digest` takes
  it from a staged table, and `output_digest_or_blank` computes it for an output
  the publisher did not write (a reuse, an adoption), `""` when the file is
  absent. A path that changes an output's bytes records a new row with its digest
  (`write_tracks_row(output_digest=)`, `TracksRowDraft`, `EntryReport` and
  `RecordedTracksReads` carry it); a move keeps it. A row from before the
  column reads `""` and is read unchecked. It enters no run id. The commit
  marks an entry fenced when two writers of its output can exist (a takeover
  token of the batch, or of a batch it cannot name, in the entry's claim
  directory, two attempts that recorded it, an attempt that ended it `rowed`
  while another batch's row accounts for it, or another batch's row in a
  generation later than the attempt's `rows_in`). In a pair judged by camera each
  camera is an entry, and a `rowed` label without a camera stands for each camera
  the index holds a row for. `RowFamily.claim_directory`
  (`ClaimDirectory`, passed to `register_row_family(claim_directory=...)`)
  names where the producer claims the entry, for a family whose producer claims
  a directory other than the output: the tracks, media-variant, selection,
  frame-run and frame-prediction families declare it (`frames_claim_key` names
  a frame run's claim), and the commit finds the token there. The rows of a
  fenced entry are held back from every pass, and the generation that ends the
  commit reads the output once: a match with a row the batch recorded applies
  that row, a match with another batch's committed row leaves it as the
  entry's, and a match with none drops the entry `output_replaced`. A match
  with the last claimant's row or another batch's committed row is final at
  once, and any other outcome once it has held for the visibility limit, and at
  twice the limit from the first look a changing output is dropped
  (`visibility.settled_outcomes` with a `Judgement` for each look, shared with
  the child's check). The terminal event lists them as `fenced`
  (`JobContext.entries_fenced`, `JsonlRunLog.finished(fenced=)`). Only a row
  the batch applied is removed. A child reads each fenced entry of its parents'
  commits before it plans (`parent_commits._replaced_outputs`):
  `output_family`, `cell_text` and `entry_rows` (`row_families.py`) find the
  family and the entry's rows as the commit does. A mismatch or an absent
  output is a failed input, `output_replaced`, once it has held for the limit.
  A row without a digest is read unchecked, and an index that no registered
  family with an output matches is named on standard error, so a process that
  reads the tracking indexes registers its families first: `mosaic run` and
  `mosaic pipeline settle` call `mosaic.tracking.register_ops` before they
  wait. The residuals are a rename not yet visible at the check or made after
  it, every reader that does not check, and a commit killed between its last
  pass and the generation that ends it, whose held rows stay out of the index
  while a `reconcile --apply` renames the run ids they name
  (`tests/core/pipeline/test_output_fence.py`, `graph/test_child_fence.py`).
- **Every index write of an attempt records one kind of change.** The appends of tracks,
  labels and media variants record `append`, and transcode's back link and forward link
  record `media_rows` and `media_link`. `mark_finished(run_id, entries=...)` records
  `finish` with the entries it names, and `entries=None` finishes the whole run. In
  attempt mode `run_feature` records a finish naming every entry of its scope that
  writes a row, whether or not it sees them complete, and does not apply the
  last-finisher rule: the commit stamps the rows once the index holds each entry. A
  shard that owes no entry records no finish, and only a feature without inputs
  that has no manifest, which writes one row for the run, finishes the whole run.
  A finish lists its entries sorted and once each. `TableCommitter` records one `append`
  for each batch it publishes, after the tables are in place, and `run_tracker` records
  one for each entry as the entry completes, with one `finish` in its `finally` that names
  the entries that have a row.
  Outside attempt mode `entries` is ignored. A producer that writes one row per entry
  reports it as `rowed` on the entry's `entry_end` (`JobContext.entry_ended`), an
  entry that owes no row as `no_row` (`"linked"` or `"no_input"`, `NoRowReason`), and
  one it skipped because another execution holds it as `held_by`; a producer that
  writes a row per run marks none. The mark follows `set_run_id`: `entry_ended`
  raises `RuntimeError` for `rowed` in attempt mode while the attempt names no run. A
  producer marks an entry once it owes the row, not when the row is written, so a row
  that a kill or a hole in the rows file loses is reported: `run_feature`, the
  trackers, frame extraction and selection, `preprocess`, `predict-frames`,
  `infer-pose`, `rebuild-lmt-events`, and `convert-tracks`, `resample-tracks`,
  `assign-arenas`, `assign-identities` and `convert-labels` through
  `JobContext.entry_rowed` (`TableCommitter(on_entry_rowed=...)` marks a table as it
  is added). The producers that write one row per run need none. A write that replaces a whole index is not
  recordable (`prune_missing`, `remap_run_id`, `IndexCSV.replace`,
  `write_media_index_rows` and the scan writers of `Dataset`). A worker that calls
  one raises `DirectIndexWriteRefused` from `write_index_file`
  (`tests/core/pipeline/test_attempt_mode.py`). `drop_runs` is refused the same way,
  and a feature run's removal records `DropEntries` instead (next item).
- **A retirement removes a run in attempt mode by recording the drop and deleting
  after the commit.** `remove_feature_run` and `finish_feature_run_removal` take
  `after_commit` (`JobContext.after_commit`). They log `run_removing`, record
  `DropEntries` over every `(group, sequence)` the run's rows have, read through
  the process overlay (the `("", "")` row of a run without inputs included), and
  leave the directory. `job_context` runs the registered steps after the inline
  commit ends `finished` and before the terminal event, whichever way the attempt
  ended. Each step reads the committed index through the verified read, deletes the
  directory only when no row of the run is left, and then logs `run_removed`. A row
  left, or a hold that `RemovalWatch` finds since the drop, keeps the directory and
  is logged as a lost entry or `run_kept`. A commit that does not finish runs none.
  The run reads `interrupted` with its rows in place. `run_retirement` refuses a
  batch that is not its own, because it cannot follow another batch's commit. Its
  `CleanupOutcome` lists the runs awaiting that deletion as `pending`
  (`tests/core/pipeline/test_feature_run_removal.py`,
  `graph/test_pipeline_retire_op.py`).
- **A batch's expected entries are one write-once record, and a producer states them.**
  `.mosaic/rows/<batch>/expected-entries.json` (`expected_entries.py`,
  `write_expected_entries`, `read_expected_entries`, `ExpectedEntriesDiffer`) holds
  `expected_format`, `batch`, `written_by` (`version.toolkit_label`), `at` and `tasks`,
  the entries of each task (`""` for a batch without tasks, `null` for a producer
  that writes one row per run). It is created once through `generations.link_new`,
  the exclusive create of a complete temporary file that the generation records use,
  and is never rewritten. A writer that finds one holding the same entries returns,
  and one that finds other entries raises `ExpectedEntriesDiffer`, which
  `mosaic runs expect` reports as `expected_entries_differ` (exit 65). The writers are
  `mosaic runs expect` for a bare array or a manual batch, a job that is alone in its
  batch (`JobContext.expect_entries`, which adopts the record it finds), and a queue
  that defines a split batch through `write_expected_entries`. A commit of several
  attempts, an array or a batch named other than its one attempt that finds none
  refuses `expected_entries_missing` and applies nothing
  (`ExpectedEntriesMissing`). Its name is not a rows file (`.jsonl`), so no listing of
  rows files sees it.
  A producer states what it owes before its first entry through
  `JobContext.state_entries(entries, rows_in, owed=, families=)`, which calls
  `expect_entries` and `declare_rows_in`. `declare_rows_in` writes a second `run_id`
  event whose `rows_in` names each `(index, run_id)` pair the attempt owes per-entry
  rows in, with the generation its host listed. `owed` narrows a pair to the entries
  that owe it a row, and `families` names the row class of a pair keyed by camera, so
  the commit judges it camera by camera. It raises `RuntimeError` before
  `set_run_id`. An entry that ends reports `rowed`, `no_row` or `held_by` through
  `entry_ended`, and the commit drops an expected entry with no committed row, no
  `entry_error` and no `no_row`. A producer that writes one row per run states `None`
  and judges nothing
  (`tests/core/pipeline/test_expected_entries.py`, `test_table_producers.py`, and
  `tests/meta/test_row_family_judging.py`, which lists the registered families and
  checks that each says how a commit judges its rows).
- **A commit reports what it cannot apply and stamps finished runs** (`commit.py`). Once
  every attempt of the batch is committed, each entry of the batch's expected-entries
  record that no attempt accounts for is lost:
  `dropped = expected - rowed in every judged pair - entry_error - no_row + collisions`,
  the three sets unions over every attempt, in any order. A judged pair
  `(index, run_id)` comes from the attempts' records, for per-entry row families only
  (`RowFamily.per_entry`), a params record always, and from `rows_in` on every `run_id`
  event of every attempt. An entry with no row in a judged pair is listed with a reason:
  `row_lost` (an attempt marked it `rowed` and the index holds no row), `interrupted`
  (the last attempt that started it never ended it), `ended_without_row` (it ended with
  no row and no `entry_error` or `no_row`), `held` or `not_reached`, and `collision` for
  the entries of a key collision between new rows. A pair of a family keyed by camera
  (`RowFamily.per_camera`) is judged per camera: an expected entry of two names owes a
  row at each camera the media index lists for it (`media_cameras`) and is listed at
  each camera that lacks one, at its three names; one of three names owes its own
  camera; a camera's `entry_error` or `no_row` (the label `key/camera`) accounts for
  that camera, and the entry's for all of them. Any other family, and an entry the media
  index lists no camera for, is met by a row of the entry. A pair that only a `rows_in`
  declares is judged by the family its declaration names (`family`). A camera family
  is judged per camera though the attempt wrote no row; a declaration that names none,
  as an older run-log's, is judged per entry. An empty record judges nothing. When
  no pair names an index the entries are listed with an empty `index` and the first run
  the run-logs name (empty when none), and standard error says so. The commit ends
  `finished` with one `entry_error` event per entry label, which reads `partial`, and
  its terminal event carries `expected` (`count` and the judged `in` pairs). The last
  `committed` event and the terminal event report the losses as `entries_dropped`. A
  commit that fails with `rows_not_visible` reports only the collisions its passes
  found. The step preflight counts a loss with an empty index against each parent whose
  run it names. A key collision between a new entry and a held row is decided in one
  place, `colliding_entries` (`row_families.py`): when the held row and the new entry
  belong to the same run both lose, and the held row is removed from the index by a drop
  that leads the records `without_collisions` returns. A replay over the same base,
  which settles the same collisions, removes it without a record of its own. When they
  belong to different runs the held row stays and only the new entry loses. Two new
  entries that share a key both lose. The entries a commit left out, the removed held
  ones included, are kept in its generation record (`left_out`). A replay,
  `accept_current` and a resumed commit leave them out too. A `finish` stamps its rows
  once the index rows every entry it names, and is otherwise kept in the generation
  record's `pending_finishes`, decided again by every later write to the index, a shared
  one included (`apply_records_finishing`, which a replay of a generation also calls). A
  kept finish is discarded only when a later `drop` or whole-file record leaves its run
  no row. After a pass, each family's hook runs for each run the committed attempts
  touched, and a commit placed again runs it again, so a hook is idempotent
  (`tests/core/pipeline/test_commit_losses.py`). A commit run-log that ended `finished`
  is final: a later commit of the batch returns what it recorded when every attempt
  asked for, or every rows file of the batch for `--expect-tasks`, is named by a
  generation record, and otherwise refuses with `batch_committed` naming the attempts
  and writing nothing, whose work is run again under a new batch. An attempt asked for
  is waited for as the commit waits, and ends in `rows_not_visible`, while this host
  cannot read its run-log (so a mistyped id is refused as an open batch refuses it),
  does not list a file the run-log names, or reads a file with fewer records than the
  terminal event's `rows_final` reports; an attempt that reports none needs no wait. A
  file not listed does not count as unseen when a retained generation record of an index
  the commit wrote names it, or when the attempt's terminal event is older than
  `retention_cutoff`, because retention deletes a rows file only after every record
  naming it expired. `--expect-tasks` reads the listing alone. A file the commit
  reported in `files_left_out` never counts.
  `mosaic runs commit --batch B --leave-out FILE` (`leave_out_files`) adds such a late
  file to `files_left_out` through one `committed` event with no attempt, generation or
  entry, under the commit's claim, and changes neither the commit's status nor any
  index. It takes only a listed file of a finished batch that no generation names, and
  refuses with exit 2 otherwise. `refuse_uncommitted_rows` lists a late file of a
  finished batch apart with that command: `UncommittedRows.batches` and `commands` hold
  the open batches only, and `finished_batches`, `finished_files` and
  `finished_commands` hold the finished ones with their `--leave-out` command
  (`tests/core/pipeline/test_commit_late_attempts.py`, `test_commit_left_out.py`).
- **A process in attempt mode reads its own pending records.** The recorder keeps each
  record it has written in memory (`hold_pending`), and the process holds them after the
  attempt ends, so a later step of one `mosaic pipeline run` reads the rows of the one
  before. `overlaid_index` (`index_commit.py`) applies them over the committed file
  through `apply_records`, once per record, and gives `None` in shared mode. The reads
  of the indexes a process writes call it: `IndexCSV.read`, `read_tracks_index`,
  `read_labels_index` and `index_entries`, and the `build` callback of an attempt-mode
  write is handed the same rows. `IndexStamp.pending` counts a path's records, which
  `stamp_with_overlay` fills for `IndexReader.frame` and `InventoryCache`, so a held
  view reads as moved after a record. An earlier attempt's rows file is never read
  (`tests/core/pipeline/test_process_overlay.py`).
- A row class registers its family with `register_row_family` (`row_families.py`),
  keyed by the class name, with its `dedup_keys`, its `adopt` hook and, through
  `register_post_commit`, the work that follows a commit of its rows. A family whose
  hook lives in a module that imports the row module names it as `post_commit_module`,
  so a commit process that never imported it still runs the hook (`post_commit_hook`
  imports the module, and a module that registers none raises `RuntimeError`). A family
  that refuses key collisions sets `refuses_key_collision`. A family declares
  `per_entry` when a run writes one row per entry keyed by run, group and sequence,
  and `per_camera` when the key adds the camera and a run owes each camera a row; one
  row per run, rows no run owns and rows that do not name an entry declare neither
  (`tests/meta/test_row_family_judging.py`). A row module
  registers each family it indexes when it is imported, and its factory opens the
  index with `family_index`. The appliers of `row_families.py` (`apply_append`,
  `drop_entries`, `apply_update_cells`, `apply_finish`, `apply_records`) and
  `merge_media_rows` and `link_media_cell` (`media_frame.py`, which `apply_records`
  calls for the two media records) are the one implementation of each change: the
  mutators of `IndexCSV` and the media writers call them, and they build rows from text
  cells and construct no row class (`tests/core/pipeline/test_row_families.py`).
- **The raw tracks index is a row family, and a digest is a record of its
  own.** `TracksRawRow` (`tracks_raw_index.py`) registers `TRACKS_RAW_FAMILY`
  with no dedup keys. A `raw_digests` record (`RawDigests`) names one row by
  its stored `abs_path`, `size_bytes` and `mtime_iso` and carries the `md5` and
  the companion digests made against them. `apply_raw_digests`
  (`row_families.py`) sets a blank `md5`, and the blank `md5` of each companion
  whose name, size and mtime match, on that row alone, so a row a writer
  replaced or removed meanwhile takes nothing. Its `run_id` is the tracks
  variant the row converts into, which gives `_touched` a key for the family's
  hook, and `_widths_of` leaves it out because the raw index has no run column
  to lose an entry from. The companion cell helpers (`CompanionRecord`,
  `companions_cell`, `companions_of`) live in the leaf `raw_companions.py`,
  because `rows_file.py` and `row_families.py` need them and neither can import
  `tracks_raw_index.py` (`tests/core/pipeline/test_rows_file.py`,
  `test_row_families.py`, `test_tracks_raw_index.py`). The readers of the raw
  index apply the process's pending records (`overlaid_index`).
- **A commit that applies digests rebuilds `tracks_raw/sequences.csv`**, which a reader
  that decides does not read (see Compositions). The family's hook,
  `rebuild_tracks_raw_compositions` (`tracks_raw_index.py`), reads the committed raw
  index through `read_committed_index`, composes each sequence and writes the
  projection through `write_untracked_projection` (`index_commit.py`) under a fenced
  lock, so it runs on a caching mount and inside an attempt's own commit, where
  `write_sequence_compositions` would be refused. The projection never has generation
  records, and the writer raises `RuntimeError` for an index that has them. The hook
  returns when the raw index is absent
  (`tests/core/pipeline/test_commit.py`).
- **A conversion fills the blank digests of the rows it reads.**
  `convert_all_tracks` and `convert_one_track` hash the source and each
  companion whose digest is blank (`Dataset._filled_raw_digests`) in the process
  that owns the run, because a pool worker cannot write an index and the
  composition must exist before currency is judged. A file is hashed only while
  its size and mtime equal its row's, and keeps its digest only if they still do
  after the read. A direct run writes one `RawDigests` record for each row it
  filled through `write_index_file` and rewrites `tracks_raw/sequences.csv` from
  the rows that write returns. A queued run records them and leaves the
  projection to the hook above. Either way each entry's composition is composed
  in memory from the filled rows and handed to `conversion_facts`, which judges
  currency against it and gives each table's draft its `consumed_composition`,
  so no draft leaves it `None` (`tests/core/pipeline/test_convert_ops.py`,
  `test_attempt_mode_writers.py`).
- A caller whose decision reads the index makes it inside `build`, over the rows it is
  handed (`IndexCSV.appended` merges new rows into them). `build` creates and writes
  nothing beside the index. A directory or file beside it is reserved by an exclusive
  create before the call and reused when `build` runs again (`write_series_revision`
  reserves its revision directory and renumbers when `build` raises
  `RevisionReservationStale`), or is written after the call under its own lock
  (`write_arena_layouts` checks each layout file against the committed row,
  `write_camera_files` renames each staged camera file only while the committed row has
  its `file_digest`, and the select-frames params are rebuilt from the index there).
- The lock lives on a `<index>.lock` sidecar that is created once and stays. Code that
  enumerates a root expects the sidecars
  (`tests/core/pipeline/test_index_lock_serialization.py`).
- `index_lock` creates the guarded file empty when it is absent.
- **A complete temporary file reaches its final path through `move_into_place`**
  (`publish_temp.py`), in `atomic_write` and in the fence's index, repair and sidecar
  publishes. A Linux CIFS client can unlink the target of a rename that the server
  refuses, so it retries `EACCES` and `EBUSY` for `REPLACE_RETRY_SECONDS` (for each
  rename, so a locked pass can take several times that), and it owns
  the temporary file from the call on: a caller does not remove it, and it stays when
  the target is left absent or empty. A kept index temporary is published by the next
  writer (`_Fence._restore_kept`), chosen by the latest record's size and digest, with
  `target_lost=True`, so no failure of that publish removes it. A pending writer can so
  find its generation published by another writer (`_Linked.taken`). It then builds and
  renames nothing, and waits until the index holds its generation or a later one. A look
  that finds a listed temporary gone, or an empty index that a refreshed look does not
  confirm, is not taken as a base, by `accept_current` either. One second look
  follows at once under the same lock, and it never accepts an empty index. A kept
  sidecar temporary is not published. A caller that decides from an index's absence asks
  `index_present` (`verified_view.py`), and not `Path.exists`. It looks again for a
  tracked index that is absent while its latest record has bytes, counted from the
  process's first sight of the absence, and raises `ReadNotYetVerified` at a
  `bounded_reads` deadline
  (`tests/core/pipeline/test_publish_temp.py`, `test_generation_kept_temp.py`,
  `test_index_present.py`).
- **A run's and a variant's `params.json` are sidecars of their index.** A
  feature run's document (`run.py`) and a tracks variant's
  (`write_tracks_variant`) go through `write_index_file` as a `feature_params`
  or `variant_params` record whose `build` returns no frame. A variant that
  converts a promoted correction records its revision as a `variant_correction`
  record in the same write, and every other variant's file has no `correction`
  key. The index is not rewritten and an absent one is not created. On an
  untracked index the record is merged over the file under the index's lock. On
  a tracked index it is a generation whose `base` equals its `digest`, with the
  file under `sidecars` and the record in the process's `direct` rows file. In
  attempt mode the worker records the arguments, and the commit merges the
  records of a run: `_scope.asked` as a union, `asked_all` as a disjunction,
  every other field from the last record, and a variant's models as a union in
  commit order (`run_params_sidecar.py`, `variant_sidecar.py`). Both rules sit
  below `generations.py`, and `sidecar_rules.SIDECAR_RULES` lists them. Every
  caller of `commit_generation` passes `rules=`, and `sidecars_over` takes
  them, so a repair or a replay rebuilds the file
  (`tests/core/pipeline/test_commit_sidecars.py`). A sidecar that a repair does
  not reproduce, edited by hand or written by an older release, stops its
  index's writers with an `IndexGenerationStale` that names the file and
  `mosaic runs commit -m dataset.yaml --accept-current INDEX`. `accept_current`
  then records the file's current digest in a `foreign` generation, whether or
  not the index matches (`GenerationRecord.adopted_sidecars`) without writing
  the file again, rebuilds a missing file from the retained records (and writes
  it), and leaves alone a file that a repair reproduces. A repair or replay
  merges only the records after the newest generation that adopted the file. A
  generation that rebuilt a file and died before writing it is put right by the
  same merge over the retained records before it, in a writer's repair and in
  `accept_current`, which returns `Accepted(restored, sidecars)` and the CLI
  prints as `restored` and `sidecars`. Only a committing writer applies
  retention, after it publishes, so on a host that sees the folder the records
  that a generation merged are still there when it died before writing the file
  (`tests/core/pipeline/test_accept_sidecar.py`). A file that is present is
  never put back: one that differs from an adopted digest stops the writers,
  and `accept_current` takes it as it is. A process with no recorder writes no
  index in attempt mode. A tracker names its variant before it opens its
  attempt, inside `records_before_job` (`mint_tracker_run`), which yields the
  record it would have recorded and applies nothing. The record rides on
  `MintedRun.records_before`, `run_tracker` passes it to its own `job_context`
  (`records_before=`), and that attempt writes it to its rows file before any
  other record. Only a sidecar record is accepted there
  (`require_sidecar_records`). A tracker that opens no attempt writes nothing
  and leaves nothing behind: the record is dropped with the `MintedRun`, where
  shared mode wrote the file at once, and no later job, thread or forked
  process can take it (`tests/tracking/common/test_tracker_conformance.py`).
  The variant's folder is made in both modes. A relocation writes the new file
  and remaps the rows in one `remap_run_id` call (`sidecars=`), and
  `Pipeline.clean` drops the rows of a run before it removes the folder.
- `attempt_lock` (`index_lock.py`) is the one reader of a lock refusal, for the index
  locks and the dataset lock. An errno that is neither contention nor unsupported is
  retried every 0.1 s, and attempts failing for 1 s raise `IndexLockUnsupported` naming
  the directory, the mount, the errno and the time the attempts took (one call can block
  for a minute on a hard NFS mount before it fails). An unexpected errno that clears
  within the second leaves the polling as it was, and an `IndexLockTimeout` that follows
  names it in place of a competing writer
  (`tests/core/pipeline/test_index_lock_capability.py`).
- A dry run reads without the lock, through `write_index_file(dry_run=True)`, and leaves
  no index or sidecar behind. It still sees one whole version, because every writer
  replaces the file by rename.
- Taking `index_lock` leaves an existing index's modification time unchanged, which
  `InventoryCache.revalidate` relies on
  (`test_acquiring_leaves_an_existing_index_unchanged`).

## The dataset lock and reconcile

- `Dataset.reconcile(apply=True)` holds `.mosaic/dataset.lock` exclusive for the whole
  pass, and `job_context` (every feature run and op, the trackers) holds it shared for
  an attempt (`dataset_lock.py`). Both refuse at once with `DatasetLockHeld`, naming the
  holders from the records in `dataset.lock.holders/`, and never wait. Only the thread
  that holds it exclusive writes through the shared lock. A dry run takes none. A new
  writer that moves a run root or rewrites a run id takes `shared_dataset_lock`. The
  index writers of `Dataset` pass `dataset_dir=self.base_dir` to `write_index_file`,
  and `Dataset.mutate_manifest` holds it beside the manifest's lock. The
  conversions that run outside a job (`convert_all_tracks`, `convert_one_track`,
  `convert_all_labels`, `convert_labels_custom`, `convert_id_tags_from_csv`) hold it
  for the whole call through `_under_shared_dataset_lock`. The writers that delete run
  roots hold it too: `run_cleanup` (`graph/cleanup.py`, around the removals of every
  caller of `remove_feature_run` and `finish_feature_run_removal`, refused as a
  `failed` outcome) and `Pipeline.clean` with `dry_run=False`. `Dataset.prune_media`,
  `Dataset.prune_exports` and `Dataset.reprobe_media` hold it too, only when `apply` is
  true. An `IndexCSV`
  written outside all of these does not (`tests/core/pipeline/test_dataset_lock.py`).
- `reconcile(apply=True)` also refuses with `UncommittedRows` (`commit.py`,
  `refuse_uncommitted_rows`) while a rows file under `.mosaic/rows/<batch>/` is named by
  no generation record of an index it names a record of, a `feature_params` or
  `variant_params` record included. The error names each batch and its
  `mosaic runs commit` command. A file in the batch's `files_left_out` and
  `.mosaic/rows/direct/` are never listed. The
  command's `--expect-tasks` counts the highest task over every file of the batch that
  parses (`tests/core/pipeline/test_reconcile.py`).
- After that check and before its first change, an apply refreshes the directories of
  the rename history and reads it, and one that does not read refuses the pass
  (`RenameHistoryUnreadable`, `rename_history.py`). A dry run lists the same problem in
  `errors`. A higher `format` refuses, and a reader ignores a field that it does not
  know and a write keeps it (`tests/core/pipeline/test_rename_history.py`).
- Retention (`RETENTION_DAYS`, 14) keeps the latest two records of an index and deletes
  an older expired record only when every rows file it names is deleted or gone. A rows
  file it keeps, such as a killed attempt's, keeps the records that name it, so a rows
  file that no record names holds rows that are not in the index and is never deleted,
  outside `.mosaic/rows/direct/`. When a record stays below one that goes, the newest
  expired record stays too: `GenerationLedger.history` reads a number that no file has
  below a record older than the retention cutoff as deleted by retention, and below a
  younger record as not visible yet, so `named_rows_files` and the commit defer on it.
  An expired gap is skipped as a whole, with no read per number
  (`tests/core/pipeline/test_generation_repair.py`).
- `IndexReader.run_ended` reads an attempt that named a rows batch as ended once its
  batch's commit is `committed`, `failed` or given up, or once its own terminal event
  says `commit: failed` and no later `started` resumed the commit run-log. An attempt
  with no visible `started` has not ended. A kept finish leaves `finished_at` blank, so a
  run with one stays unfinished until every attempt's commit has ended
  (`tests/core/pipeline/test_attempt_mode_reads.py`).
- Retention deletes a file under `.mosaic/rows/direct/` once its trailer is written or
  `attempt_liveness` of its header's host, boot and pid reads `dead`, and no retained
  record names it. A line no record names does not keep it
  (`tests/core/pipeline/test_generation_repair.py`).
- Windows has no POSIX record locks, so neither side takes the dataset lock there: both
  `shared_dataset_lock` and `exclusive_dataset_lock` run their block unlocked, and
  `mosaic reconcile --apply` runs as it did before the lock existed, with no refusal.
  The recorded moves and `stop_on_error` still apply. Do not make the exclusive mode
  refuse on Windows: it must not lose a capability it has on `main`
  (`test_windows_takes_no_lock_in_either_mode`,
  `test_an_apply_on_windows_runs_unlocked_beside_a_run`).
- A relocation writes its `MoveRecord` (`reconcile_moves.py`, under
  `.mosaic/reconcile/moves/`) before it moves, and `_finish_move` repeats from the
  record: drop the rows that a deleted run left under the new id, move unless moved,
  restamp the marker and sidecar, remap the rows. `follow_rename`
  (`reconcile_renames.py`) then adds the rename to
  `.mosaic/reconcile/renames.json`, moves the failure records of a feature run
  (`move_failure_records`, `graph/claims.py`) and appends the new id to each ended run
  log that names the run (`run_log_renames.py`). The history comes first, because the
  run logs are read against it, and the last two run whether or not the other fails.
  The record is deleted last. A record stores the paths inside the dataset relative to
  its root. A dataset opened at another place therefore finishes the move.
- A rename counts as done once the directory, the sidecar and the index rows have moved.
  A step that fails after that is listed in `errors`, the finding reads relocated, and the
  runs above follow in the same pass. With `stop_on_error` the pass stops after that
  rename's finding, and the next apply takes the runs above.
- The record then stays. Without the history entry it is unmarked, and the next apply
  repeats every step, each safe to repeat. With the entry it is marked `finished`, and
  the next apply repeats only the failure records and the run logs
  (`repeat_follow`). The repeat goes to the last id of the chain that starts at this
  rename's entry, whatever id the old name has been given since. When the old directory
  exists again, the logs that started since the rename and the failure records stay.
  A marked record whose entry is not in the history is an error that names it.
- A record reserves its ids (`ReconcileState.reserved`): both while it is unmarked, the
  old one alone once it is marked. A move from or to a reserved id of the same kind and
  storage is refused before anything is written, the summary marks and the index backup
  included. A dry run refuses nothing. A rename can be listed twice, which changes no id
  that `current` gives (`tests/core/pipeline/test_reconcile_renames.py`).
- A run whose feature or labels input moved in an earlier pass, so that its own move was
  refused or failed then, finds the new id in the history: the input has no directory,
  here or in a linked dataset, the history gives another id that has one, and every link
  of the kind can be opened. A history that stops reading here, after the check at the
  start of the apply, is listed and nothing is looked up. What is not looked up is
  listed after the runs have followed, so `stop_on_error` stops the pass at the end of
  the `features` kind, with every move that needs no lookup made. A stop at a run keeps
  these messages in its own. The id counts for that run alone,
  never in `state.remap`, which has no storage. A tracks input is not looked up, because
  the run may have read the old id through a link. `reading_of_move` decides that for
  camera moves alone, so a move to a new identity scheme that an earlier pass finished is
  neither followed nor reported, for inputs and views alike. Links are opened only for an
  input with no directory in the dataset itself that the history renamed.
- A run over views follows what each camera reads. `_feature_refs`
  (`reconcile_features.py`) yields the `feature_references` that name a feature, so the
  views over runs order the runs, move and are looked up in the history as inputs are.
  The tracks variants of a `CameraViews` take their new ids with the `_tracks` term
  (`_remap_view_variants`). The key of a view is compared with the camera that mints the
  new id of a moved variant, as `params.camera` is, and a run that names another camera
  is reported for a recompute (`_camera_conflict`, `test_reconcile_views.py`). A run
  over views reads every entry under each camera's variant, so `readings_of_run` judges
  each named variant by its own rows, entry by entry, the variants that this dataset
  does not move included. An entry that the run certainly lost is not judged
  (`_entries_judged`). While any camera is `undecided`, none moves. Otherwise, when a
  linked dataset has moved the variant of any camera, the run reads `source_moved` as a
  whole. When this dataset has
  no move for any variant that the run names, a source's move is neither followed nor
  reported, as for a run over a tracks input.
- During a `reconcile`, `lookup_order` skips a link whose manifest cannot be used
  (`UNUSABLE_LINK_ERRORS` in `core/manifest.py`) as it skips an unreachable one, so
  every read of the pass counts it as offline. A target that declares no root, as an
  empty manifest reads, counts too. The report lists each such link once:
  in the message of what was not looked up, or in a line of its own, for which the pass
  opens every link after its kinds. Outside a `reconcile` the lookup raises. A target
  that declares other roots and no `tracks` root is not broken. `variant_entries` passes
  over it.
- A record that reconcile cannot delete is listed with its path, and the pass goes on.
  The command prints the `ok` findings of marked records (`from_marked_record`).
- A pass reads the run logs once, at its first rename (`RunLogs` on `ReconcileState`),
  and updates the ids that it holds as it appends.
- A run log has one writer, and the one exception is the line that reconcile appends to
  the log of an attempt whose writer has ended (`append_to_ended_log`, `runlog.py`),
  under the exclusive dataset lock. (`record_exited_attempt` is not one: it becomes the
  writer of a log whose process has exited.) The line has no `t` and does not count as
  activity. A log whose last process is not `ended` or `dead` is left as it is
  (`tests/core/pipeline/test_run_log_renames.py`).
- `renames.json` has no generation record. When a second host applies while its mount
  still shows the old file after the refresh, its rewrite drops the entries that the
  first host added. Their old ids then no longer resolve, and a feature log that is
  renamed on the second host can keep an old tracks version in its `tracks_variant`
  list.
- The `tracks`, `labels` and `features` reconcilers call `resume_recorded_moves` first.
  The `tracking` pass reads its records itself, by the rules below.
  `resume_recorded_moves` finishes a record whose new root exists and old one does not,
  discards one whose old root alone exists, and errors on both or neither. An old
  `tracks` directory counts as gone unless `was_written_again` says otherwise: it
  contains a table, or the index has a `source` row under the old id. A run that was
  refused every entry under the old id leaves only the variant's params there.
  `reading_of_move` asks the same function. A reconciler leaves a run the state marks
  `pending` to its record.
- A move is refused when the new id has rows whose files exist, or `source` rows
  (`target_rows`). `remap_run_id` keeps a row under the new id that is a `source` row or
  whose file exists, in place of the restamped row of the same entry, so a conversion
  that measured entries there after a cut-off move loses nothing.
- A move of the directory, sidecar or rows that raises is listed in the report's
  `errors`, and the pass goes on. The move is withdrawn from the state and its artifact
  blocked (`retract_move`). No run above follows it until a pass has finished it
  (`tests/core/pipeline/test_reconcile_camera_moves.py`). A step of `follow_move` that
  raises does not withdraw the move, an unreadable run log or `params.json` included.
- The `tracks` pass recomputes the variant of an op of `CHAINED_OPS`
  (`tracks_identity.py`) with its source as `upstream`: the recorded
  `source_tracks_run_id`, `""` included, or for a record that names none the variant
  that the `source_abs_path` of every index row names. A source read from the rows
  confirms an exact digest and moves nothing. The pass visits each variant after the
  one it read, and a move of that source is named in its reason; its own id does not
  follow the source. A new op that chains one variant into another joins `CHAINED_OPS`
  (`tests/meta/test_chained_ops_listed.py`).
- The `tracks` pass moves a tracker or `infer-*` variant that names no camera to the id
  of a run that names the camera it read, and only when recorded evidence confirms that
  camera for every entry (the routes of `reconcile_cameras.py`). `remap_run_id` sets the
  rows' `camera` and `producer_run_id` in the write that restamps them (`cells`).
- The working root and the run rows of such a variant follow in the `tracking` pass
  (`tracking/reconcile_runs.py`). The `tracks` pass writes the `tracking` record before
  its own, and marks it `tracks_moved` once the rows are remapped. The `tracking` pass
  discards a record whose tracks move was never made. It keeps a marked one, also when a
  later run writes a variant or an empty working root under the old id again. Naming
  `tracks` in `only` brings `tracking`. While no `tracking` reconciler is registered,
  the `tracks` pass lists such a variant as an error and does not move it.
- A scoring revision links a tracks variant by id and is immutable. `Dataset.reconcile`
  names on standard error each scoring whose revisions link a variant that the pass
  moves (`reconcile_scorings.py`), and reads the revisions only when one moves. It is no
  finding and not in `--json`.
- A done `tracking` record is marked `finished` and stays while a feature run needs it,
  and the `features` pass deletes it after that. It also stays while the `tracks` record
  of the same move is unmarked: the resume of that record names the tracks move alone, and
  only the `tracking` record says that it was a camera move, which a run over linked rows
  does not follow. A feature run that is left to its own move record counts as needing
  what it read, which is read where its directory is now, and every record stays while
  that cannot be read. A run follows a tracks move by the rows
  it read (the table of `reading_of_move`), and rows read through a link do not move
  with the variant of the same id here. An entry with no row left, as after a link was
  removed, does not hold back a run that also read moved rows. A run needs the record
  until it has followed, while a linked dataset that it may have read is offline, and
  when it cannot follow. Every pass reports a run that cannot follow until it is
  removed. Deleting the record by hand ends that report and gives up the relocation of
  every run that waits for it.
- A variant that stays to be tracked again per camera reads `identity_shift_recompute`
  and is not blocked, unlike any other artifact with that verdict. The runs over it stay
  current. It reads `ok` once runs of its recipe have tracked every camera of its
  multi-camera entries, at the same or a later version of the op
  (`TracksRecipe.is_repeated_by`). A param that only the later version records is no
  difference. A payload term that is recorded only when it is set is therefore declared
  in `SET_ONLY_TERMS` (`tests/meta/test_set_only_terms.py`).
- The index cleanup of a full reconcile keeps the tracker run rows of a variant of
  unknown camera (`undecided_variants`), also once runs of a later version resolve it:
  without them the variant could move to the first camera. `Dataset.reindex` and
  `sweep-tracking` remove such rows and warn. An index that an unfinished move names
  keeps every row (`_indexes_mid_move`).
- Under `apply` with `stop_on_error`, `PassBuilder.error` raises `ReconcileStopped`,
  which names the findings applied so far, across kinds
  (`tests/core/pipeline/test_reconcile.py`).

## The tracks index

- `write_tracks_row` and `write_tracks_rows` (one read-modify-write for a batch of
  `TracksRowDraft`) are the only appenders and `read_tracks_index` the only reader
  (`tracks_index.py`). A writer of many rows uses the batch. Rows written one at a time
  reread the whole index each. Rewrites (`delete_set`, `reconcile_variants`,
  `Dataset.drop_entries`, the backfill passes) go through `write_index_file` too, which
  takes `index_lock` on the same file.
- `write_tracks_rows` writes no row for a draft that consumes `tracks_raw` and records a
  source that no row of `tracks_raw/index.csv` names, and returns the last draft of each
  such entry. The build reads that index through `read_committed_index` on every run,
  while the tracks lock is held, so on a tracked raw index whose generation is out of
  sync the write can wait up to the visibility limit (`MOSAIC_VISIBILITY_LIMIT_SECONDS`)
  holding that lock. `TableCommitter` unlinks the tables it moved for the returned drafts
  and fails each entry, keyed by its source path, with no index lock held. The batch
  commit of an attempt applies the rows an attempt recorded and checks no raw row.
- A `TracksRowDraft` with a `measured` value (`MeasuredTable`, from `measure_table`) gives
  a row of storage `source`: its counts, columns and storage cells come from the value,
  its `output_digest` is blank, and it records no file at its `abs_path`. A file that lies
  there, from a stored table that the row replaced or a batch that waits for its commit,
  is not the row's table. The process that converts the table measures it and removes it.
  Its `StagedTrackTable` has `staged=None`, and `TableCommitter` moves and removes no
  file for it.
- A conversion that makes an entry `source` over its own stored row removes that row's
  file, and no other file. The worker notes the file before it converts
  (`ReplacedTable`, from `ConversionFacts.replaceable`), only where the row names the
  file at the path the conversion would write, so a copied dataset whose absolute cells
  name the original's tables removes none. `TableCommitter` hands the note on after it
  writes the rows, and `Dataset._remove_replaced_tables` removes all of them once: at
  the end of a run that succeeds, or in attempt mode through `JobContext.after_commit`,
  so an attempt that is one of several in a batch keeps them. It keeps every file while
  the dataset has uncommitted rows (`refuse_uncommitted_rows`), and a file unless the
  committed row says `source`, no row names it by device and inode, its bytes have the
  replaced row's `output_digest`, and its inode, size and modification time are the
  noted ones. A row with a blank `output_digest` keeps its file. One case stays open: a
  writer between moving its tables into place and recording their rows leaves no rows
  file and no row, so the removal can take a table that it then rows.
- `index_tracks_variant` writes rows over tables already under `tracks/<run_id>/`
  through `write_tracks_rows`, without converting them. `index_labels_variant` does the
  same for `labels/<kind>/<run_id>/` through `write_labels_rows`, the batch writer of
  the labels index (`LabelsRowDraft`, one kind per batch).
- One row per `(run_id, group, sequence)`. The `camera` cell is outside that key and
  outside every composition, so two rows that differ only in it are one key. A commit
  names a row's entry with its camera only in a family whose `dedup_keys` hold
  `camera` (`cell_entry`, `RowFamily.camera_in_dedup_keys`), so this cell widens no
  entry here or in a tracker's run index. An absent index reads as an empty frame with
  the full schema. An older schema is widened in memory inside the write lock
  (`adopt_legacy_columns`), and a read leaves the file as it is
  (`tests/core/pipeline/test_tracks_index.py`).
- `select_variant_rows` is the only resolver. An unlabeled row (`run_id` empty) loses
  to a labeled one, and two recipes for one entry raise. The caller answers with
  `tracks_run_id=` (`run_id=` on `load_tracks` and `drop_entries`), and `""` names the
  unlabeled tables. It raises `AmbiguousTracksVariant`, and it reduces
  `variant_candidate_rows`, which keeps each recipe of an entry for a caller that
  chooses none (`refuse_mixed_track_schemas`).
- `row_in_scope` is the one filter of resolved rows to a run's entries, and
  `rows_in_scope` applies it to a frame. `None` covers every row, and an empty list
  covers none.
- A row of storage `source` records a finished conversion and has no file at its
  `abs_path`. Every rule that asks whether the file of a row exists, or that deletes or
  replaces by that path, reads `storage` first: `is_source_row`, or the row class's
  `needs_no_file` where the index family is not known. Such a row is kept by
  `prune_missing` and `_replaced_rows` and keeps its variant's id in use, so no move
  takes that id. It is dropped without removing a file (`Dataset.drop_entries`,
  `drop_raw_tracks`, `delete_set`). A file beside it can be the new table of a batch
  that has not committed.
- A drop keeps a file that a remaining row names (`Dataset._unlink_tracks_tables`,
  which states what is compared). It examines a remaining row only where its file can
  be a dropped one, and raises nothing for such a row after the index write: one that
  cannot be examined keeps the files that it may name, and a line says so.
- The storage of a conversion's tables is asked for as `ConvertTracksParams.store`,
  `--store`, `Dataset.convert_all_tracks(store=)` and, for held-out data, the step's
  param that `pipeline score` passes on. `asked_storage` checks the value. It enters no
  variant id. A recipe that omits it keeps its digest. A refusal of a conversion that
  keeps no table states `STORE_TABLE_REMEDY`.
- A tracks table is tested and read through its `TableReference` (`table_reference.py`),
  which `row_tables`, `row_table` or `located_row_table` makes from a row: a
  `StoredTable` (`stored_table.py`), or a `ConvertedOnRead` (`converted_table.py`) for a
  row of storage `source`, which exists whether or not its raw file is reachable,
  answers its footer from the row and has no path for an outside program. A site that
  reads rows passes its references through `Dataset.prepared_tables` first, once for
  every entry, neighbor and series member it reads, or `opened()` raises `RuntimeError`.
  Neither step raises for an entry that cannot be read, and `opened()` raises
  `SourceReadFailed`, which a handler for a missing file, an unreadable parquet or
  missing rows does not catch. In a feature run it ends the entry alone
  (`entry_task.py`, and `run.py` for the entries the run loads itself). A caller that
  selects columns of the index first narrows the frame with `rows_with_tables`. A site
  asks the reference whether the table exists and for its footer or column names, and
  opens a file only at the path that `opened()` yields. A conversion asks
  `conversion_is_done` whether an entry has nothing left to do, in `dataset.py` and in
  the remainder of a conversion step, and `storage_to_write` which storage it writes. A
  row of storage `source` is also stale when the raw index records another digest or
  other companions for its file (`changed_rows`), which a file that names no
  sequence shows no other way. Such a file can list another entry and leave that row for
  good, so a stored row of the same variant and file is stale too when it records another
  digest (`changed_rows`, which the conversion and the remainder both judge by), and the
  remainder holds the file once a current row records its digest (`_held_files`),
  and reads a row without a table the same way for a step that asks for `store:
  "table"`, unless the step's scope leaves its entry out. A conversion that keeps no
  table converts and writes as a read does (`conversion_output.py`,
  `write_scratch_table`), so its row records what a read gives. A file of several
  sequences and a merge are refused before the pool starts and before
  `declare_source_tracks`: by `Dataset._refuse_request_for_no_table` for a run that asks
  for `source`, before the raw index gets a digest, and by
  `Dataset._check_source_storage` for the entries that a run would keep no table for. A
  plan reports both without reading a raw file (`graph/source_refusals.py`). The sites
  that still open or test the file of a tracks table directly, such as the ops that
  digest its bytes, are listed with their reasons in
  `tests/meta/test_tracks_reads_through_reference.py`, which fails on a site it does not
  list. A site among them that needs the stored file refuses a `source` row before it
  writes, digests or reads anything, through `refuse_source_rows` or, for one row,
  `source_refusal` over `source_row`. The commands they print come from
  `stored_table_remedy`, which names each variant, its changed params and the dataset
  that holds it. It joins `REFUSING_OPENERS` (`tests/helpers/source_rows.py`), and
  `tests/core/pipeline/test_source_row_refusals.py` needs a case for it.
- The writer measures `n_keypoints`, `frame_min`/`frame_max`, `pair_frames` and
  `ids_per_frame` from the parquet (`frame_measures`, one read of the `frame` and `id`
  columns). The producer passes `media_frames`, `frames_read` and `known_tail_loss`, and
  a conversion passes its converter's `frames_read`. A blank cell on every count column
  means unknown. The `TracksIndexRow` docstring defines each column.
- `pair_frames` and `ids_per_frame` are two cells of one measure: the ordered pairs summed
  over the extent's frames and the distinct `(frame, id)` over its length. A table with no
  `id` column writes `none` (`NO_IDS`) in both, which means measured, no ids, and is never
  a bound. `read_pair_frames` and `read_ids_per_frame` are the only readers and read
  `none` and a blank as `None`. `backfill_pair_frames` fills a row whose `pair_frames`
  cell is blank and so leaves a `none` row alone (`mosaic measure-tracks`,
  `Dataset.measure_pair_frames`, `tests/core/pipeline/test_tracks_index.py`).
- `table_digest` is the digest of a table's column names, Arrow types and values
  (`parquet_reader.values_digest`), written to the row by the writer of the table and
  folded into the row's composition (see Compositions). `TracksRowDraft.table_digest`
  has no default, so a publisher measures it where it writes the table, in its worker,
  and the committer of `write_tracks_rows` never decodes a table; `write_tracks_row`
  measures it for a caller that writes and commits in one place. A blank cell means
  unknown. `backfill_table_digests` fills a blank row from its table, before the
  write and outside the lock, and skips a table that is missing or unreadable
  (`mosaic measure-tracks`, `Dataset.measure_table_digests`,
  `tests/core/pipeline/test_tracks_table_digest.py`).
- `carries_tracklets` is the row's `"true"`, `"false"` or blank for whether `id` follows
  an animal. `read_carries_tracklets` is the only reader. It answers a blank from
  `producer` where the producer settles it and otherwise returns `None`, which no plan
  refuses. A converter declares it (`TrackConverter.carries_tracklets`), SLEAP through
  the user's `tracks_named`. `rows_without_tracklets` lists each entry whose row says
  false with its variant, and `tracklets_by_entry` gives each entry's answer from the
  row a run reads, labeled or not, which `run_feature` hands to a feature's `set_tracklets`
  (`tests/core/pipeline/test_tracks_index.py`). An overlapped run's map also covers the
  neighbors it reads outside its scope (`tests/core/pipeline/test_run_feature.py`). A run
  over camera views takes each camera's answer from its variant, and `False` from any
  camera wins (`tracklets_by_view_entry`, `test_apply_views.py`).
- `write_tracks_row` requires `carries_tracklets`. A tracker passes its own answer to
  `publish_tracks_table`. An op that derives a variant from another copies
  `read_carries_tracklets` of its source row, and never passes `None` or a constant
  (`resample-tracks`, `assign-arenas`, `upgrade_trex_tables`). `assign-identities`
  relabels by identity and writes `True`.
- `write_tracks_row`, `TracksRowDraft` and `publish_tracks_table` require
  `camera`, so no producer leaves the cell out. A tracker and an `infer-*` op
  pass `params.camera`, the camera that the variant's record owns
  (`recorded_camera`, which `index_tracks_variant` writes). An op that derives a
  variant copies the camera of its source row, and a conversion writes `""`
  (`tests/tracking/common/test_camera_cells.py`).
- `TracksCameras` is the only reader of a tracks row's camera. A release without the
  column drops it when it writes the index, so a blank cell reads the variant's record,
  and a row made from another table reads that table's row, found by `source_abs_path`.
  A camera that none of these names is unknown and never a camera of its own
  (`tests/core/pipeline/test_dropped_camera_cells.py`). `TracksCameras.unknown` also
  holds for a row made from such a row. A source that is no longer indexed is followed
  through the `source_tracks_run_id` of its record, and its row counts as unknown
  unless that ends at a camera or a conversion. An unpinned read leaves a media row of
  unknown camera out, and keeps a derived one beside a labeled row of the entry that it
  reads, so the choice between the two refuses
  (`tests/core/pipeline/test_unpinned_camera_rows.py`). The read is outside every id,
  drift comparison and composition.
- Each tracks row records `std_format_base`, the nearest built-in schema that its
  `std_format` builds on, and `std_format_space`. The row builder fills both from the
  registry, or for an unregistered name from `TracksRowDraft.table_schema`, which an op
  that derives a variant passes from its source row. `recorded_schema` is the only
  reader of the two cells. `table_family` and `table_space` (`core/schema.py`) answer
  from the registry, then from the record, and raise `TrackSchemaRecordError` where the
  two differ. A reader takes the row's `TableSchema` from `ResolvedScope.table_schema`
  or `recorded_schema`, never the name alone. `run_feature` warns once
  (`warn_of_unknown_spaces`) when a feature that does not accept every space reads a
  table of unknown space (`test_tracks_schema_readers.py`). They are outside every id,
  key and composition, and a
  release without the columns drops them when it writes the index
  (`tests/core/pipeline/test_tracks_schema_record.py`).
- `frame_axis_verdict` is the one rule separating a frame-axis mismatch from a known
  tail shortfall. The `backfill_*` passes behind `mosaic measure-tracks` document their
  rules in their docstrings. The lock discipline of the three cell passes is in
  `_backfill_cell`, and `backfill_frame_extents` takes the lock once for its whole pass
  (`tests/core/pipeline/test_backfill_passes.py`).

## Clocks

- A camera's clock is a row of `clocks/index.csv` (`ClockRow`, keyed by group, sequence,
  camera and `stream`, which is blank for a camera row) and, except for `rate_offset`, a
  payload `clocks/<entry key>/<camera>.parquet` of `frame`, `session_time` and
  `frame_number` (`clock_index.py`). The root `clocks` is a manifest root outside
  `SourceRoot`. The row's `source` cell records what the clock was built from: the media
  rows, the derivative, the companion file, the first frame, the scan source and its
  declaration (`tests/core/pipeline/test_clock_index.py`).
- `build_entry_clocks` (`clock_build.py`) builds an entry whole. It writes the payloads
  through `write_parquet_digested`, then every row in one `write_index_file`, then
  removes the parquet files of the rebuilt entries that no row names. It removes and
  replaces its own files alone: one that a former row names, or of the columns of a
  payload. A root whose directory another root declares too is unusable
  (`shared_clocks_root`). A failed entry
  loses its former rows, except where a file or source could not be read, which keeps
  them. It refuses inside a batch attempt before it writes a payload
  (`tests/core/pipeline/test_clock_build.py`).
- `read_entry_clocks` only reads, and does not ask which files a media source claims. It
  refuses an entry with `ClockMissing` (`clock_missing`) when the entry or one of its
  stores is without a row, a row names a camera that left the media index, or a clock is
  stale: another `CLOCK_BUILDER_VERSION`, a changed declaration, media or derivative,
  another first frame, or a payload that is absent, unreadable or of another digest. It
  does not compare the companion file. `read_reported_clocks`, for the report, does
  (`tests/cli/test_cli_clocks.py`). Each index read is cached under the stamp of its
  file, and an unchanged index is read once (`tests/core/pipeline/test_clock_reads.py`).
- The clocks index is not registered as a reconcilable index. A clock is outside every
  run id. `mosaic clocks build` or a media scan of an entry of several cameras rebuilds
  a stale one, and `mosaic reconcile` does not
  (`tests/core/pipeline/test_clock_index.py`).

## Compositions

- A run identity is params-only. What a run consumed is recorded on its row and
  compared, and `run_id` leaves it out.
- **A reader that decides takes a root's composition from the root's index.**
  `<root>/sequences.csv` of `tracks_raw`, `media_raw` and `labels_raw` has no
  generation record: a hook or a coordinator writes it after its index.
  `composed_compositions` (`sequence_index.py`) composes a root from its `index.csv`
  read through the verified view, with the process's pending records applied in attempt
  mode (`overlaid_index`), through the functions the root's writer composes with
  (`media_raw_compositions`, `tracks_raw_compositions`, `labels_raw_compositions`), and
  `recorded_compositions` calls it for every root. The planner's `conversion_facts`,
  `_conversion_is_current`, the `consumed_composition` cells, provenance and the
  delete set, the scope term of a feature's identity, `media_compositions_for` and
  `drifted_entries` read through it, so a file that is stale or absent changes no
  answer. The files are still written, for display and for `if_changed`
  (`sequence_compositions_current`), and `read_sequence_index` reads them. An adoption
  records the composition of the rows it copies, and a sequence of which only some
  rows are adopted composes those. A caller that composes for many entries one at a
  time composes once and passes the result (`reached_by`)
  (`tests/core/pipeline/test_view_compositions.py`).
- `run_feature` compares each cached entry's `consumed_tracks_composition`
  (`recorded_tracks_reads`, `index.py`) with the tracks row's current composition
  through `cached_entry_disposition` (`cache_disposition.py`). A difference, or one
  known side beside a blank one, recomputes the entry. A re-conversion from changed
  sources therefore recomputes
  (`tests/core/pipeline/test_tracks_source_staleness.py`).
  `tracks_compositions` adds a tracks row's `first_frame` past 0 to its composition, so
  a table published again at a moved first frame recomputes its features. It adds a
  conversion row's `consumed_media_composition` as `;media=<composition>` when the cell
  is not blank (`_numbered_composition`), so a table re-timed in place by a conversion
  over unchanged raw files recomputes its features too. A tracker's row and a conversion
  row with a blank media cell keep the spelling without the term. It adds the row's
  `table_digest` last, as `;table=<digest>`, or alone when the composition is blank: a
  digest of the table's column names, Arrow types and values
  (`parquet_reader.values_digest`), so a table written again under its row with other
  values recomputes its features whatever its sources say, and one written again with the
  same values under another parquet writer does not. A row without a digest keeps the
  spelling without the term. Two rules name a table's digest, and they differ: a chained
  op (`chained_tracks.py`) folds a digest of the *bytes* of the table it reads into its
  own `consumed_composition` as `table=`, which decides whether it writes its table again,
  and every row, chained ones included, records the digest of the *values* of its own
  table in `table_digest`. The publisher that writes a table computes the digest in its
  own worker and carries it on the `TracksRowDraft`; the committing process never decodes
  a table (`write_tracks_rows`), and `TracksRowDraft.table_digest` has no default so that
  a publisher cannot leave it out. A host older than the column blanks it when it commits,
  because the adopt projection (`adopt`, `project_to_schema`) drops a column it does not
  know; `mosaic measure-tracks --apply` records it again.
- A feature with a `CameraViews` field takes no `inputs` and computes each entry through
  `apply_views` over the table of each camera (`_views.py`). `build_manifest` resolves
  each view as it resolves an input, in sorted camera order, and the entries are their
  union. Each entry records one tracks cell per camera, joined with `+` in camera order
  (`join_input_cells`), so exchanged tables of two cameras are drift
  (`test_views_drift.py`). Over variants the run records every variant in `_tracks` and a
  camera's cell is the `tracks_compositions` of its variant (`RunParams.variant_views`),
  with no variant id and no camera name in it. Over runs it records each upstream's cells
  as a run over those inputs does. It records no covariates and no camera of its input.
  An entry that lacks a camera's table fails alone as `view_missing` (`ViewMissing`),
  and keeps an earlier result as an entry of `EMPTY_INPUT_REFUSALS` does. So does one
  whose table has no rows, over runs, or over variants when no table of the camera's
  variant has rows. The message says why each missing camera has no table
  (`missing_view_causes`): no tracks row, tracks rows of no rows, a tracks row whose
  table file is gone (over variants), no output of the camera's run, an output of no
  rows, or an output whose row is left and whose file is gone, read over the variants
  behind the view (`variants_behind`), and ends with the advice to leave the entry out of
  the scope of the step. An unlabeled tracks row, which no run records, rules out "no
  tracks row" over runs. `run_feature` builds it in its own process, for the entries that
  lack a camera alone, and the load carries it to the worker
  (`test_views_missing_message.py`). Over variants a table of no rows is otherwise read as
  an empty frame with the variant's columns (`variant_columns`), since the trackers write
  such a table with few columns. The columns come from the footers of the variant's other
  tables, and no record names those tables: a column that one of them gains leaves the
  entry with the empty table current until a run with overwrite
  (`test_views_empty_table.py`). Over runs an entry that no camera's run holds rows of
  writes nothing and is no loss (`_rowless_entries`). `views_refusals` refuses, inside the
  attempt and before the run is named, what cuts or joins rows entry by entry (overlap,
  the filter arguments, `pair_filter`, `tracks_run_id`, a revision read) and a feature
  that fits. A feature over views whose `load_state` returns `False` is refused too,
  before its `fit`. That refusal comes once the run has its root and name, so it leaves
  `params.json` and no row. A views run records no fit inputs (`records_fit_inputs`), so
  `run_feature` ignores `refit` for it, as for a feature that applies a model, and a
  request that asks to fit a views step again is refused at `refit` (`_fits_again`,
  `graph/plan.py`; `test_apply_views.py`, `test_views_manifest.py`,
  `test_pipeline_camera_views.py`). A feature that pairs its cameras' frames calls
  `note_pair_counts` (`core/_pair_counts.py`) once per camera pair in `apply_views`, and
  `run_feature` records what an entry noted as that entry's one `views_unpaired` event. An
  entry that notes nothing writes none (`test_view_pair_counts.py`).
- **The runs of views over runs are pinned and checked.** `feature_references`
  (`_views.py`) lists the `Result`s of the inputs, the params and the views, and
  `resolve_references` refuses a view that names no run id and records each as
  `views[<camera>]` in `_resolved`, so lineage and retirement see the reader.
  `build_manifest` refuses a view whose run does not read, for an entry it holds, the
  tracks of that camera alone (`DriftReads.run_cameras`, which follows data inputs and no
  fit). `input_camera_reads` is not that check: it keeps one camera of a mixed run when
  the media index does not list it. `run_cameras` also answers unknown for an entry of a
  run that read a run without rows of it now (`_lost_inputs`), so the camera of a lost
  input is not left out. A stacked run and the later inputs of a declared join with
  `missing="keep"` are not judged so. The rule reaches a cleanup: a superseded run that
  joined two runs over one camera, one of them gone, is kept as `wider_coverage`, because
  its entry reads as of unknown camera (`test_pipeline_camera_cleanup.py`). A run over
  variants of several cameras holds a row of an entry that had a table of each, and one
  over runs a row of each camera's run, so `run_cameras` answers the cameras that either
  records (`RunParams.view_cameras`), whatever its inputs hold now.
- **A run over views records the camera of its rows' frames.** A feature states it
  with the class attribute `_frame_camera_param`, which names the param that holds
  the camera (`frame_camera`, `_views.py`). `build_run_params_payload` writes it as
  `_output_frame_camera`, so `reconcile` keeps it, and it enters no run id. A run of
  any other class has no such key. `run_cameras` gives it in `frame_cameras`, the
  cameras on whose frames an entry's rows are: a path ends at a run that records one,
  and any other path brings the cameras of its tracks. `over_views` names the entries
  that a views run without the record supplied, over runs or over variants. For an
  entry of a run that lost its row it names those where such a run is on the recorded
  data inputs behind that run (`_behind_views`), which also gives the cameras recorded
  there to `frame_cameras`. That walk is per entry: a stacked run on the way leads to
  the inputs that hold the entry. For an entry that no input of a stacked run holds
  now, both follow where views are behind every input that was asked for it
  (`_stacked_behind_views`), and where those inputs differ in camera or record, the
  entry is in `over_views` and they give no camera. The records answer this, so no
  feature library is loaded,
  and one limit holds: where the folder or the readable `params.json` of the views
  run, or of a run between it and the bound run, is gone, no record leads to the views
  and the entry is of unknown camera, which a plan does not judge.
  `graph/joined_cameras.py` says what a plan makes of them
  (`test_views_frame_camera.py`).
- **A run without `_inputs` answers for its views** (`RunParams.input_sources`): the run of
  each `views[<camera>]` entry, or `"tracks"` where a top-level param maps two or more names
  to variants of the tracks edge. `reads_views()` says which runs these are. The drift scan
  takes the union of their entries, over variants settles none (`_owes_nothing`), and reads
  the media scale by the camera of every view that holds an entry. The input size of a
  views step sums its cameras' tables and gives the refusal of the views as its reason, and
  `verify_plan` skips an evaluation over views (`test_views_drift.py`).
- A run with a feature input or over views compares instead
  `ResolvedScope.input_tracks_compositions` (`build_manifest`): per entry, its inputs'
  cells joined with `+` in input order, a feature input's cell being its upstream row's
  `consumed_tracks_composition`, and each view counting as an input. An entry therefore
  recomputes after its upstream entry recomputes under the same run id. A run whose only
  input is `tracks` leaves it `None` and records the tracks rows' cell, and a row written
  without the upstream part recomputes once. The blind tracks warning judges each part of
  that cell (`ResolvedScope.input_tracks_parts`, `blank_tracks_parts`): an entry is blind
  when any input that reads a named tracks variant, directly or through its upstream
  chain, has a blank part for it, although the joined cell reads `X+`. A stacked run
  counts an input's part only for the entries that input holds.
- A run with a feature input also compares `consumed_input_composition`
  (`ResolvedScope.input_root_compositions`): its upstreams' declared-root
  compositions and fit states, each upstream row's `consumed_composition` and
  `consumed_input_composition` as `own/inherited`, led by `join=<keys>;` (its
  `consumed_summary_join`) and then `state|` (its `consumed_model_state`) when each is
  not blank: `join=<keys>;state|own/inherited` (`input_part`, `composition.py`),
  joined in input order by `join_input_cells`. `references=<cell>;` (its
  `consumed_param_runs`) and then `media_scale=<cell>;` lead the part when the upstream
  row has them:
  `references=<cell>;media_scale=<cell>;join=<keys>;state|own/inherited`. A run below
  therefore recomputes after a referred table of its upstream changes.
  An entry recomputes after its upstream entry recomputes for a moved declared
  root or a fit written again, at any depth of a chain. Both sides blank is
  absence, served without a warning. The blind tracks warning covers a
  feature input whose upstream chain read a named tracks variant at any depth
  (`TracksVariantWalk`), and names that input's run.
- At `overlap_frames > 0` the row's `consumed_neighbors` (`neighbor_compositions`,
  `run.py`) names the entry keys of the sequences before and after the entry with
  their tracks compositions, and is compared the same way. The cell is then always
  filled. Two divisions of a store are neighbors only where the second's frames
  continue the first's (`recording.adjacent` in `_neighbors`). A gap or a refused
  division leaves none. Declaring a group, adding a sequence to it or converting a
  neighbor again recomputes the entries whose neighbors changed, and a row written
  without the cell recomputes once. It is empty at `overlap_frames=0`
  (`tests/core/pipeline/test_run_feature.py`). The neighbors are those of input 0's
  full order (`neighbors_of_order`, `manifest.py`), so an entry beside a member that
  input 0 lacks compares as it was written. A run with `series: "recording"` records
  the members its series read instead (`series_cell.encode`).
  `series_cell.recompute_reason` is the one comparison of either cell, for
  `run_feature` and `drifted_entries`: a recorded member's cells differ, the members
  from the entry outward are no longer the recording's members in order with the
  recorded adjacency, a member now follows a side recorded as `end`, a member past an
  `edge` is now asked of that input's upstream run (held or not), or a side ends at an
  `edge` while that upstream run's `params.json` cannot be read. The cells of a member
  past a break or an edge are not compared. A side whose runs all end inside the entry
  records no member and names the entry itself as the member that stopped it, and it
  holds for any members beside the entry. Both read the recording now through
  `DriftReads.series_now` and `neighbors_now`
  (`tests/core/pipeline/test_series_context.py`, `test_overlap_load.py`).
- `series_context.py` has the two walks over a recording part's members for a feature
  of `series: "recording"`: `walk_width` around an entry for a width, `stream_part` for
  a feature that reads until a break. `series_cell.py` and `series_layout.py` import
  neither `loading.py` nor `index.py`, and `series_context.py` imports `loading.py`;
  `index.py` does not import it (`tests/meta/test_series_cell_imports.py`). An absent
  member of an upstream run's scope raises `SeriesMemberMissing`, and a part that
  cannot be read as one series raises `SeriesPartRefused`. Both stay internal: the entry
  fails with an `entry_error` that repeats the message.
- A step whose inputs may both hold a summary key (`may_share_summary_key`,
  `graph/columns.py`: two inputs whose producers' declarations admit `bin_start`,
  `bin_end` or `arena`, and an undeclared producer admits any) records in
  `consumed_summary_join` the keys that the shared-key join of the merge joined for the
  entry: `summary_join_cell` (`loading.py`) folds `merge_step` over the footers' column
  names, which `entry_summary_join` reads under the run's footer memo, leaving out an
  input that records no rows (the entry's load fails on it, so its cell is never
  written). The cell is sorted keys joined with `,`, and blank for none. `_servable`
  compares it through `cached_entry_disposition` after the other channels, so a row
  that recorded another cell recomputes once, and a cell blank on both sides is served,
  without a warning. Any other step records `""` and reads no input footer. The cell
  stays out of `run_id` (`tests/core/pipeline/test_run_feature.py`).
- `mosaic reconcile` marks the rows of a multi-input run that were merged when a shared
  summary key was kept as two columns (`FeatureReconciler._summary_marks`). It selects a
  run that `summary_join_pending` (`identity_scheme.py`) accepts, a run of more than one
  input whose marker is below `SUMMARY_JOIN_SCHEME` (`"7"`), and whose inputs
  `may_share_summary_key`, and reads each entry's input footers once. The entries are
  read from the variants that the run records. A row whose entry the current rule merges
  differently gets `legacy:<keys>` (`LEGACY_SUMMARY_JOIN`) in `consumed_summary_join`,
  never the current cell, which would serve old output as current. A row merged the same
  way stays blank. The marks are written under `--apply`, after an index backup and
  before the marker. A crash between them leaves the run selected for the next pass.
  Only reconcile raises the marker of such a run: `run_feature` writes the current
  marker on a new run root and on any run reconcile would not select, and leaves an
  existing marker as it is on one it would. A rerun that covers some entries would
  otherwise mark the run current and leave the others merged under the earlier rule with
  no mark and no note. A rerun recomputes each row the current rule merges differently
  through the cell comparison above, and the note stays until reconcile, an over-report
  and never a stale serve (`tests/core/pipeline/test_reconcile.py`).
- A run is blocked as `unresolvable_pre_provenance` when reading its inputs for its
  marks raises. A run with an entry whose inputs have no row or no readable file is
  reported as `identity_shift_recompute` and keeps its marker. A run or variant whose
  new address is taken is blocked as `identity_shift_recompute` with no move recorded,
  in the features and variants passes, so that no later run reads an address without a
  directory. `backup_index` (`core/index_backup.py`, shared with prune and reprobe)
  gives each backup a unique name, which keeps the earliest copy of an index that
  several writes of one pass touch (`tests/core/test_index_backup.py`).
- The inventory marks a multi-input run whose marker predates `"7"` in
  `ArtifactRecord.extra["reconcile_pending"]` (`_reconcile_pending`,
  `inventory/scan.py`), and the CLI prints a note for it. It reads the marker and
  `params.json` alone, never a footer or a declaration, so it over-reports a run whose
  inputs cannot share a summary key until a rerun or reconcile raises the marker.
- A division of a store is a member of its entry's media composition under its
  `imgstore-division/1` uid, so each division has its own composition, and a division
  whose chunks change frame count has a new uid (`tests/core/media/test_media_drift.py`).
- A feature that reads each entry's scale from the media index (`ReadsMediaScale`:
  `scale-to-cm` and `hidra` with their scale unset) records it in `consumed_media_scale`
  (`media_scale_cell`, `media_scale.py`): `cm_per_pixel=<scale>`, or
  `cm_per_pixel=unrecorded` when the media records none or two. `run_feature` compares it
  with `entry_media_scale_cells` through `cached_entry_disposition`, so a recalibrated
  or cleared entry recomputes under its run id and a cleared one is refused by the
  feature. The scale is that of the camera of the tracks behind the entry, which
  `run_feature` and `drifted_entries` both take from `DriftReads.input_cameras`: the
  cameras of the `tracks` rows the run reads, and, through each feature input, of the
  rows its upstream runs read, over inputs alone (`RunParams.input_runs`), track-shaped
  or not. Every path that supplies an entry's data counts. A blank cell, an upstream run
  whose `params.json` is lost, unreadable or older than `_resolved`, and an input that
  names no run are of unknown camera. A named camera that the media index does not
  list for the entry is kept, whatever the other paths name, and refused (the first in
  sorted order of two). Otherwise one named camera over all paths is read, and none,
  two, or a named one beside an unknown path reads every camera, whose scales must
  agree. Within one `tracks` input a blank row loses to a named one across
  the recorded variants. A run records labeled variants only, so an entry with no row
  of them and an unlabeled row is of unknown camera. Where no recorded variant has a
  row for the entry and no unlabeled row holds it, as after its tables are deleted and
  reindexed, the `camera` of each variant's `params.json` answers
  (`DriftReads.variant_cameras`), and all of them must name one. An unlabeled row that
  was itself deleted and reindexed away leaves nothing to say which kind of row the
  entry had, so the records answer. A `params.json` goes only with its variant
  directory, after which the camera is unknown. A blank scale cell is a row that read
  none, an explicit scale or a row that predates the column. `drifted_entries` compares
  only a non-blank cell, because a read does not import the feature. A row that predates
  the column therefore gains its cell only when `run_feature` or `mosaic run` is called
  on its feature directly: the inventory, `plan_pipeline` and a recipe or `Pipeline`
  rerun read it as current and serve it, so a later recalibration stays invisible to a
  run served only through a recipe. The cell leads the row's part of a downstream
  `consumed_input_composition` (`input_part`, `media_scale=<cell>;`), so a feature below
  such a run recomputes, and reads drifted, once the run has recomputed an entry under
  another scale. A blank cell adds nothing to the part
  (`tests/behavior/feature_library/test_scale_to_cm.py`).
- A step that reads a fit records the fit's state in `consumed_model_state`. A fit
  writes `state_digest` into `fit_scope.json` right after `save_state`: a blake2b over
  the files that `save_state` created or changed. The run root is listed before and
  after it (`list_run_root`, which leaves out the engine's files: the claim marker, the
  run's `params.json`, `.identity_scheme` and `fit_scope.json`, and temporary files) and
  digested by `saved_state_digest` (`fit_scope.py`). The cell has one part per fit
  reference (`fit_references`, `fit_scope.py`: a `model`, `templates`, `label_map`,
  `init_from` or `decision_threshold` field that names a pinned run, as an artifact
  reference or a `DefinitionModel`), keyed by field, and a `_state` part for the state
  the run loaded, when its root contains `fit_scope.json`. One part is a bare digest,
  and several are sorted `field=digest` pairs (`fit_state_cell`, `index.py`). The run
  reads each fit's current digest once (`_current_fit_states`) through `fit_state_root`,
  and `_servable` compares the cell with each cached row's. A fit written again under
  its run id then recomputes the rows of the fit and of every step that reads it. A row
  and a fit that both predate the digest are served, with one warning. The digest stays
  out of `run_id`. The contract: an apply reads only the files `save_state` wrote, since
  a file that `fit` leaves in the run root is outside the digest
  (`tests/core/pipeline/test_model_state_drift.py`).
- A definition's run reference is compared through the row's `consumed_param_runs` cell
  (`param_runs.py`), which is blank in every other row. It names each referred field as
  `field=value`, joined with `,`: the `output_digest` of the referred row of the entry,
  `undigested` for a row without one, and `none` for an entry without a row. The run
  builds it from every row of the referred run (`read_run_references`,
  `definitions/fit_run.py`), and `params.json` records `_run_references` (`field`,
  `feature`, `run_id`), from which a status read builds the current cell
  (`DriftReads.param_runs_now`). Neither side is hashed. `param_runs_moved` compares
  field by field through `cached_entry_disposition` and compares only the fields of the
  current cell. A status read leaves a field out when its referred run lacks rows and
  did not settle by rule, or lacks a row for the entry while a link that provides
  features is offline or mismatched. A run refuses that second case
  (`link_unreachable`), and `verify` does too. `run_feature`, `drifted_entries` and
  `fit_drift` share the comparison
  (`tests/core/pipeline/definitions/test_run_references.py`).
- A fit run records its inputs, and a fit whose inputs changed is fitted again under its
  run id. `fit_scope.json` records `fit_inputs`, the `group`, `sequence`, `roots`,
  `tracks` and `inputs` cells of each entry the fit read (`current_entry_cells`,
  `index.py`, the construction `drifted_entries` shares) and, only for a run whose
  `params.series` is `"recording"` (`run_reads_recording_series`), the entry's recording
  `part` (written only when not blank, and a fourth channel of `fit_drift` and of
  `fit_inputs_digest`), the `state_digest` of each fit it read on `via`, and the
  `execution_id` of the attempt that fitted. `params.json` records `_fit_references`.
  None of them is hashed. `records_fit_inputs` (`fit_scope.py`) is true for an instance
  whose `fits` or `scope_dependent` is true, and those runs are compared. So is a
  definition's run with a run reference. Such a fit also records `reference_inputs`,
  the `group`, `sequence` and `consumed_param_runs` of each entry it read (the resolved
  scope, or the entries a pinned fit reports), and `fit_inputs_digest` adds them under the
  key `references` when there are any. `fit_drift` reports an entry as `moved` when its
  cell differs, and does not report it as `dropped`. A definition with an empty
  `fit_inputs` is therefore fitted again for a changed referred table alone. A fit
  pinned by `fit_set_pinned_by` records the entries its `fitted_entries` names, a
  scope-dependent run its resolved scope, any other fit that reads tags every entry the
  tag table holds and every entry it resolved (an edit of a tagged entry, or a first tag
  on an entry fitted without one, refits it), and a fit from its pinned artifacts alone,
  reading no tags, none, since the digests on `via` record its change. `fit_drift`
  (`index.py`) reports `moved` entries (a cell differs under
  `cached_entry_disposition`), `dropped` training entries missing from the run's inputs,
  for a fit pinned by `fit_set_pinned_by` or reading tags only, and `refitted` fields (a
  fit it read has a new digest). A cell blank on both sides is undetectable and not
  drift. A fit saved without `fit_inputs` is served with one warning, and its plan step
  is not marked for a refit. A read of the plan, the inventory or the status takes an
  unreadable record as absent and a fit under an unreachable link as blank. The run
  reads strictly and raises `FitStateUnreadable` or `LinkUnreachableError`
  (`tests/core/pipeline/test_fit_input_drift.py`).
- `drifted_entries` (`index.py`) follows `cached_entry_disposition` over five channels,
  given the run's `RunParams`: the declared roots, the tracks cell and the upstreams'
  roots cell, each built as `build_manifest` builds it, for a run that reads a fit the
  fit-state cell, against the digests `DriftReads.fit_state` reads once per fit through
  `fit_state_root`. The fifth is the `consumed_param_runs` cell (above) of a
  definition's run with a run reference. A digest is blank under an unreachable link,
  for an unreadable `fit_scope.json`, and for a pattern that matches more than one file
  of the fit's root (`AmbiguousArtifactFile`), since a status read does not raise. One
  known side is drift, and the plan names every entry `run_feature` recomputes. A row
  whose `consumed_summary_join` starts with `legacy:` (`LEGACY_SUMMARY_JOIN`) is drift
  of its entry, read from the row with no footer. A run whose fit drifted (`fit_drift`)
  reports every entry of its rows as drifted, because a refit recomputes every entry it
  is asked for. The inventory status, a plan's drift work and `Pipeline.run` then treat
  the run as due without a second rule. A row that records a neighbors cell has it
  compared too, through `recompute_reason` (above), and a row that records none is left
  to `run_feature` (`TestDriftedEntries` in
  `tests/core/pipeline/test_tracks_source_staleness.py`). An entry the inputs no longer
  resolve, such as one dropped from the tracks index, is not drift: every input holds it
  for an intersecting run, any input for a stacked run (`_scope.stacks_inputs` in
  `params.json`, `stacks_inputs` in `loading.py`), and input 0 for a run that declares
  its merge (`_join`, `RunParams.join`). A file without the key counts any input, so a
  false drift lasts one run, where every input would hide a stacked run's drift. Without
  params it compares the declared roots alone.
- `arenas` is a composition root outside `SourceRoot`: an entry's layout digest
  (`arenas_compositions`, `arena_index.py`), read only where a feature declares it in
  `consumed_roots`. `build_manifest(consumed_roots=...)`, `resolve_feature_identity`
  (for a scope-dependent feature), `drifted_entries` (`DriftReads.arena_lookup`) and
  `provenance._current_compositions` merge it. Each reads through
  `cached_arena_lookup`, one read of the arenas and media indexes per process for
  each state of the two files. `read_entry_compositions` never reads it, so tracks
  conversion, frame extraction and preprocessing read no arenas index
  (`tests/core/pipeline/test_arenas_composition.py`).
- `tags` is the second composition root outside `SourceRoot`: the digest of an entry's
  values of the sequence tags a feature names (`tag_compositions`, `tag_reads.py`, the
  one spelling of the cell). A feature that reads tags (`ReadsTags`) declares it in
  `consumed_roots`, and `feature_tag_read` raises, and the planner reports as a problem
  of the step, a reader that does not (`tag_root_problem`). `run_feature` builds the
  cells from the table it resolved for its identity and records them on each row. The
  table is read once. The run's `params.json` records the revision it read in
  `_scope.tag_read` (`TagReadRecord`). Every reader that needs a current cell passes the
  run's `RunParams.tag_composition_read()` to `entry_compositions(..., tags=)`, which
  reads the table through `cached_tag_table`: the latest revision of the recorded
  origin, held per process for each state of the series indexes and the payload.
  `drifted_entries`, the inventory, `current_entry_cells` and
  `provenance._current_compositions` all read it so. A table that does not resolve gives
  a blank cell, which against a recorded digest is drift, and a status read raises
  nothing and writes nothing. `current_entry_cells(tag_cells=)` takes the digests the
  fit-input record holds, which `_fit_input_record` builds from the run's resolved table
  over each entry the record holds, in place of the read. `reached_by(root="tags")`
  returns the direct rows of the runs that declare it and the rows of the runs built
  on their output, as `reached_by` does for every root: it follows the feature inputs
  that each run's `params.json` pins under `_inputs`, breadth first with a visited
  set, and lists a run once, the direct arm first. An `inputs` row takes the verdict
  of the most changed upstream it reads, so a run over a current upstream is a member
  that `delete_set` does not delete, and the promotion check counts it
  (`tests/core/pipeline/test_tracks_source_staleness.py`, `test_provenance.py`,
  `test_delete_set.py`, `test_promotion.py`). The run id hashes the definitions of the
  named tags alone (`sequence_tags_definitions`). The cell is the only comparison of a
  value: an edit of a named tag's value recomputes that entry under the id the run had,
  and an entry that reads it downstream follows through its upstream row's cell
  (`tests/core/pipeline/test_tracks_source_staleness.py`, `test_tag_reads.py`).
- `behavior` is the third root outside `SourceRoot`: the digest of the sorted
  `[key, part digest]` pairs of the behavior revisions a run reads, for one entry
  (`behavior_cell`, `behavior_reads.py`). A part joins the dataset part (the categories
  read, each id, name and scope) and the entry part (the sequence's `fps`, each
  individual's links under the run's tracks variant and its `scored` span, and the
  events of the categories read without their modifiers). `_scope.behavior_reads` holds
  a `BehaviorReadRecord` for each revision and source a run read, and
  `RunParams.behavior_composition_read()` rebuilds the cell from it over the latest
  revision of the recorded origin, through the functions the run builds its own cell
  with. `mosaic inventory`, which names no revision, compares with that latest one. A
  plan, a run's check of its fit and `Pipeline` compare with the revision or payload
  that the step resolved: `behavior_cells_now` (`labels_source.py`) builds the cells
  that `fit_drift` and `drifted_entries` take as `behavior_now`. A plan and `Pipeline`
  call it through `recorded_cells_now`, which reads the run's record instead
  (`behavior_compositions(given=)`) for a step without an identity, an unknown tracks
  variant and a pin to a run of other params. The record is read over the events that
  the step resolved, and in a plan over the given revision or payload of a recorded key
  that no resolved source holds, except for a record of a linked origin. A revision that
  does not resolve gives a blank cell, and a run that reads no revision has none.
  `_scope_term` leaves the root out beside `tags`. The module imports no `behavior`
  module, and a read writes nothing (`tests/core/pipeline/test_behavior_reads.py`).
- `clocks` is the fourth root outside `SourceRoot`: an entry's clock digest
  (`clocks_compositions`, `clock_index.py`), over each camera's kind, clock id, offsets,
  rate, first frame, frame count, session start and payload digest. It is read only
  where a feature declares it in `consumed_roots`, from the rows as they are, without
  asking whether they are current. `_scope_term` leaves it out of the run id. A reader
  of the clocks themselves refuses one whose `builder_version` differs from the
  installed rules (`tests/core/pipeline/test_clocks_composition.py`).
- `mosaic reconcile` does not move a run that records a tag term and whose marker
  `tag_term_over_values` finds below `TAG_DEFINITIONS_SCHEME` (`"7"`): its recorded
  digest covers the tag values, and replaying it gives an address no run mints. It is
  `identity_shift_recompute`, stays where it is, and blocks the runs that read it
  (`tests/core/pipeline/test_reconcile.py`).
- A params class whose runs compute other values than before, without a `version` bump,
  adds a key to `identity_dump` for the affected settings alone and names it in
  `Params.value_terms` (`core/params.py`). `mosaic reconcile` recomputes the recorded
  identifier with those keys left out (`compute_run_id(without_value_terms=True)`). A
  run that this matches holds the earlier values: it is `identity_shift_recompute` and
  is not moved. A key that is missing from `value_terms` lets reconcile move such a run
  to the new id with its old values (`tests/core/pipeline/test_reconcile.py`).
- `consumed_media_composition` on tracks rows, media variant rows and tracker run rows
  is compared through `compositions_disagree` (`composition.py`). There a blank side is
  unknown and not drift (`tests/core/pipeline/test_tracks_media_drift.py`).
  `media_drift` also reports a tracks row whose recorded `first_frame` differs from the
  sequence's current one, and a row of a timed converter's variant at the registered
  version, with no `fps` in its params, whose media cell is blank beside a known
  composition. A row read through a link is compared with the linked dataset's
  composition and with the reading dataset's. `ConversionFacts.drifted` holds the
  result, so `is_current` and `_conversion_is_current` answer false for such an entry
  (`tests/core/test_dataset_converted_rate.py`).

## Inputs and claims

- **A track-shaped input records the spaces of the tracks behind it.** For a `Result`
  input of a `_track_input` class, `build_manifest` adds to `ResolvedScope.track_spaces`
  the schema spaces of the tables the upstream run read, following each track-shaped run
  upstream (`upstream_track_spaces`, `track_space.py`). Step preflight
  (`graph/step_preflight.py`) makes the same walk. A run's tables are the labeled
  variants on its tracks edge (`RunParams.consumed_tracks_variants`), then the unlabeled
  tables for the entries none of them holds, because `run_feature` records labeled
  variants only. The walk reads footers (`run_is_track_shaped`) and `params.json`, never
  `FEATURES`, so a derived `Result` adds nothing
  (`tests/core/pipeline/test_track_space.py`).
- **A run records the space of its output when it changes the unit.** A feature that
  defines `output_track_space` (`DeclaresOutputTrackSpace`: `scale-to-cm` and
  `scale-to-bl` in `convert` mode) has `run_feature` write `_output_track_space` to
  `params.json` when the answer differs from `ResolvedScope.track_spaces`, and `null`
  for every other run, so a document without the key dates to before the record
  (`RunParams.records_output_space`). The walk ends at a run that records a space. The
  write is not best-effort for a recorded space: a failure fails the run. The key is
  provenance and enters no run id or composition, and `reconcile` carries it, or its
  absence, through a restamp. `output_space_unrecorded` lets a reader that must not
  guess, such as `hidra`, refuse an unrecorded run
  (`tests/core/pipeline/test_output_track_space.py`).
- `alignment_verdict` (`loading.py`) decides whether inputs merge, and the merge
  raises `MultiInputAlignmentError` from it. Individual-level against pair-level
  output with no shared identity column is refused. `CROSS_JOIN_FEATURES` is the
  closed escape (`tests/core/pipeline/test_multi_input_alignment.py`).
- The merge folds the inputs left to right, and a position takes the first rule that
  applies. Inputs that share an alignment column join on the shared `ALIGN_COLS` plus
  the `SUMMARY_KEYS` (`bin_start`, `bin_end`, `arena`, in `SUMMARY_KEY_ORDER`) that both
  sides have, so a shared summary key is one column and is not renamed
  `<key>__<position>`. A cross-join consumer joins no summary key. Inputs that share no
  alignment column (`cause == "no_keys"`) join through `fallback_join` (`loading.py`),
  a pure function of two column sets that `merge_step` and the plan call: on the
  summary keys both sides have, else by the entry (a cross join, where one side has one
  row) when a side has none of `ID_COLS`. An unidentified side with a summary key the
  other lacks refuses, unless the other is unidentified and has none of `SUMMARY_KEYS`:
  the sides then join by the entry (`FallbackJoin.single`), and the other must have one
  row, which `_merge_by_entry` checks. A join on summary keys refuses a row that the
  broadcast side does not cover. A summary key that is `NaN` on a side refuses before
  any join that uses it, because pandas matches `NaN` keys to each other.
- `expands_individuals` (`loading.py`) is the one gate for widening an individual-level
  input onto the pair rows of a pair-level input 0, as `<col>__id1` and `<col>__id2`:
  `emits` of `as-input` or `pair`, outside `CROSS_JOIN_FEATURES`. Where the pair rows
  and the individual input share an order column the widening joins on it and `id`.
  Where they share none it joins on `id` plus the summary keys both sides have, so a
  binned per-id summary widens onto binned pair summaries, and a repeated key row
  refuses. `run_feature`, `verify.py` and the declarations
  (`ConsumerDecl.expands_individuals`) read the gate. `load_neighbor` and the entry's
  own load take its answer as their `expands_individuals`, and `merge_naming` names the
  columns for the merge and for validation.
- `EntryRowsMissing` (`loading.py`) is the base of the errors for an entry that loses
  the rows its merge needs, and each is recorded as an `entry_error`, in the entry's
  task, or in the parent's load of the cross join. `PairRowsMissing` is an entry whose
  pair input holds no rows (`tests/core/pipeline/test_widening_join.py`). A neighboring
  entry that loses them gives an overlapped entry no context from that side, and is no
  error (`load_neighbor`, `tests/core/pipeline/test_overlap_load.py`).
  `BroadcastRowsMissing` is an entry whose input loaded no rows while another input did,
  where the empty input's footer names none of `ID_COLS` and shares none of `ALIGN_COLS`
  with the columns of the inputs that loaded: the rest would be written without its
  columns, and the run's entries would hold mixed schemas
  (`tests/core/pipeline/test_partial_entry_failure.py`). `IndividualRowsMissing` is an
  entry of a widening step whose pair rows loaded while an individual-level input
  loaded none: the pair rows would lack its `<column>__id1` and `<column>__id2`
  columns (`tests/core/pipeline/test_widening_join.py`). `InputRowsMissing` is the rule
  for every other empty input of an entry whose other inputs loaded rows, such as a
  later pair-level input or an individual-level input of a merge that does not widen:
  the merge places no empty input's columns, so the entry fails and no entry is written
  with fewer columns than the run's others. An empty input whose footer cannot be read
  is the one left out (`tests/core/pipeline/test_multi_input_alignment.py`,
  `tests/core/pipeline/test_partial_entry_failure.py`). A fit's input stream skips each
  of these entries through `iter_manifest`'s `on_rows_missing`, which `skip_rows_missing`
  fills. An input empty at every entry loses every entry, which raises
  `AllEntriesFailed`. `load_values` does not widen, and skips such an entry with a note
  on standard error, as it skips a missing output, so no entry of its result lacks a
  column that the others carry (`tests/core/pipeline/test_load_values.py`). With
  `keep="first"` it reads through `merge_onto_first`. A key that a later input adds
  is null on the rows it leaves without a match, and such a row is matched on its other
  keys. The key's own column fills from every input that has it, so a requested key
  column is read from the input's numbered copy. A refused join raises
  `MultiInputAlignmentError` for the call instead of skipping the entry
  (`tests/core/pipeline/test_load_values_rows_and_tags.py`). A declared merge of a run
  reads an empty input as a zero-row frame of its footer's columns, so none of
  these errors applies to it. It adds two subclasses. `JoinedInputMissing` is an entry
  without a file of a later input, raised before any file is read, because the step
  keeps every row of input 0. `JoinRefused` is an entry whose rows break the
  declaration: a later input repeats a key, `missing: "refuse"` or `extra: "refuse"`
  refuses rows, or a position would widen individual rows onto pair rows. Both are
  recorded as an `entry_error` and fail the entry alone
  (`tests/core/pipeline/test_multi_input_alignment.py`, `test_partial_entry_failure.py`).
  At a declared step an overlapped entry gets context from a neighbor only when every
  input has it and its merge is not refused.
- Inputs otherwise cover the entries they all hold. A feature that declares
  `stacks_inputs = True` (`stacks_inputs` in `loading.py`, `evaluate-labels`) reads its
  inputs as runs over disjoint entries: `build_manifest(stack=True)` unions them, takes
  each entry from the one input that holds it, and raises `StackedEntryOverlap` for an
  entry two hold (`tests/core/pipeline/test_input_manifest.py`). The planner refuses
  inputs asked for the same entry first (`_input_coverage_problems`,
  `tests/behavior/feature_library/test_evaluate_labels.py`). It sees what each input is
  asked for, not what a scope-free run already holds, so the manifest keeps its check.
- Trackers, `infer-*` and `preprocess` claim each entry with an exclusive create
  (`take_entry` in `entry_claim.py`), and release and refresh check ownership
  (`tests/core/pipeline/test_run_markers.py`). `open_entry` skips an entry a live claim
  holds and records the holder in `JobContext.entry_holders`, so the entry ends
  `held_by`. A live holder whose `started` names the taker's own `rows_batch` is an
  earlier attempt of the same work: `open_entry` waits for it, counted from its own
  start, at most the holder's liveness window plus the visibility limit, then skips.
  It waits only while its execution holds no entry in the process, so the shards of
  one batch that take several entries each, through `held_entries` or one after the
  other, skip a held one at once instead of waiting for each other
  (`tests/core/pipeline/test_same_batch_wait.py`). The records stay in `entry_holders`
  until the attempt ends. An attempt outside a batch then looks each one up in the
  index and run it stated through `state_entries`, and reports one with no row as an
  `entry_error` of type `EntryHeld` naming the holder. The attempt reads `partial`
  (`_report_unrowed_holds` in `job.py`, `tests/core/pipeline/test_shared_held.py`). In
  a batch the commit judges a held entry. `preprocess` takes its held
  entries up after the others through `wait_for_entry`, because a skipped variant
  reads as a finished run to the tracker chained after it, and keeps its claim
  refreshed through the encoder's close and the file's count and probe (`tests/core/media/preprocess/test_preprocess_op.py`).
  `export-joined` and `export-store` write one file from a fixed partial name, so each
  holds its clip set or store through `held_export`, claimed under
  `media/claims/<kind>/<key>` and waited for, and makes its reuse check and its
  second-current-join check under it (`tests/core/media/test_joined_export.py`,
  `tests/core/media/test_store_export.py`). One-shot ops claim their run root through
  `claim_run_root` in `entry_claim.py`, which raises the `run_root_held` refusal
  (`RunRootHeld`) when a live claim holds it. A split per-entry op such as
  `extract-frames`, whose shards run at once under one run id, claims each camera
  through `held_entries` and leaves a camera another live execution holds to it,
  because a claim on the run root would refuse every shard but one.
- A claim belongs to a process, not to an execution id: `refresh_inflight` compares the
  execution id, host, pid, boot and claim time (`same_process`), and the pid namespace
  when both claims record one (`InflightMarker.pid_ns`; a claim without it matches any
  namespace, and the takeover token's digest leaves it out), restores an absent
  claim only by an exclusive create, and never while a takeover token names the
  refreshing process. A present claim is not re-stamped while such a token exists,
  and one a takeover replaced during the re-stamp is removed again, so a holder
  that resumed between its read and its write never undoes a takeover. A tracker run
  holds each entry through `holding_entry`: a timer re-stamps the claim every
  `INFLIGHT_REFRESH_SECONDS` for the whole entry, a claim another process took stops
  the tool as a cancel does (`CancelToken.stop_entry`),
  `publish_or_record` checks the claim before it publishes (`hold=`), and the driver
  checks it before it records a row and ends a lost entry `held_by`
  (`tests/core/pipeline/test_lost_claim.py`). A tracker names a phase on its claim
  through `claim`, which takes the entry's held claim. `release_entry` clears a claim
  only when it names the releasing process. The commit's batch claim names the commit
  run-log's execution id, so a restart judges the killed commit's claim by its process
  and run-log, and a commit releases the claim only while it names its own process
  (`tests/core/pipeline/test_commit_claim.py`).
  Every other holder does the same through `holding_entry`, `holding_entries` (several
  claims, one timer, no token when the tool serves them all) or `held_export` and
  `held_entries`, which yield holds: `infer-pose`, `predict-frames`,
  `rebuild-lmt-events`, `select-frames`, `extract-frames` (`require_claim` in its
  worker), `preprocess`, the two exports and the TREx conversion slot. A holder calls
  `hold.require()` before it removes anything of its entry, before it starts a tool that
  writes beside it, before each rename that publishes and before each row, and leaves
  what a taken claim's directory holds, such as a partial, a staging tree or a shared
  work directory, to its taker. A tool that serves several entries stops only once every
  one of them is taken (`tests/core/pipeline/test_lost_claim.py`).
- `take_claim` reads a claim again before it takes it over, because its holder can
  release it after the first read and another execution can then take the directory. A
  claim that is gone or changed starts another pass, up to `_CLAIM_PASSES`
  (`tests/core/pipeline/test_claim_liveness.py`). The second read narrows the window
  and does not close it. A holder can still release between that read and the
  takeover's unlink when it is judged `expired`, or when it is on another host and
  judged `dead` by its silence. The holder of a process claim cannot, because its
  release takes part in the takeover's token (below). The last holder removes an empty
  claimed directory (`discard_if_empty`), so a taker does not make the directory
  itself: `create_exclusive` makes it, and again when it is removed before the claim's
  temporary file is in it (`tests/core/pipeline/test_run_markers.py`).
- **A claim file that cannot be read is held, not free.** `read_inflight` returns
  `None` only for an absent file. A read that fails or text that does not parse is
  tried again up to five times, 0.2 s apart, because a read of a file being replaced
  failed with `EINVAL` on CIFS; a claim still unread comes back as
  `InflightMarker(schema_version=0)`, which names no execution, host or process.
  `inflight_state` reads it `live`, so `take_claim`, `claim_run_root`, sweep and the
  process claim leave it, and the comparisons by process (`names_this_process`,
  `same_process`, `clear_inflight(execution_id=)`) never match it, so no release or
  takeover touches the file. `refresh_inflight` keeps its holder's claim when its own
  file reads so. `claim_unread(marker)` tells the stand-in apart, which callers use to
  name it in a message (`_where`, `_holder_detail`). `mosaic release --force` removes
  such a claim file under a run root or `media/claims` and the given id's process
  claim; without `--force` it lists them (`tests/core/pipeline/test_claim_liveness.py`,
  `tests/core/pipeline/test_run_markers.py`, `tests/cli/test_cli.py`).
- **A token whose creator died before it claimed reads the claim live, and `mosaic
  release` frees it.** A taker killed between creating `taken-<process>` and unlinking
  the dead marker leaves a claim that every later taker reads `live`, with no durable
  record to tell it from a held claim. `mosaic release --execution-id ID` removes the
  id's process claim, the export claims under `media/claims` it holds and its run
  roots, under the host, pid-namespace and pid guards of a run root (`--force` lifts
  the namespace and pid guards, never the host guard), and leaves the tokens, which a
  taker with a stale view must find. The next claim is an exclusive
  create, which no token prevents (`tests/cli/test_cli.py`).
- **One process runs an execution id at a time.** `job_context` takes the process
  claim `.mosaic/runs/<execution id>.process` (`markers.process_claim_name`), an
  `InflightMarker` created exclusively, before it takes the shared dataset lock and
  writes `started`. It goes through `take_claim` and `kept_claimed` with
  `claim_name=`, so the judgment of a holder (`inflight_state`), the takeover token
  (`<id>.process.taken-<process>`, which stays) and the process-compared refresh are
  the entry claim's. A timer re-stamps it, and its expiry is the liveness window
  (`ttl_seconds=`), not the claim floor: until `started` is written nothing but the
  expiry judges a holder on another host with no run-log, and the wait of a second
  process lasts the window. A live holder is waited for up to the window, holding no
  lock and writing no run-log line, then refused with
  `Refusal(reason="execution_running")` (exit 65), which `execute_step` does not
  count as a step failure. The claim is released at the block's end and when the
  start raises, as on `DatasetLockHeld`, and only while it names this process.
  `track=False` takes none.
  The terminal event precedes the release, so a waiting process of the id can take the
  claim over in between. `release_unless_taken` (`markers.py`) therefore creates the
  token of a takeover of its own claim before it deletes the claim, and leaves the claim
  when the token exists. No read decides, so it holds on a network mount. Each release
  leaves its `<id>.process.taken-<process>` file, which a taker with a stale view must
  find. An entry claim does not release this way: a commit fences an entry whose
  directory holds a token, and `discard_if_empty` would keep the directory. A process
  killed between the token and the delete leaves a claim that `mosaic release` frees.
  A process whose claim another process took, after a suspension past the window,
  stops: the timer reports it on standard error and `_HeldProcessClaim.lose` stops
  every attempt under the claim (`_stop_after_loss`). That closes the attempt's
  run-log first, so no `alive` line and no terminal event follows the taker's
  `started`, and then sets the attempt's cancel token. It commits no rows of its own,
  because the taker owns the batch from its claim on. An attempt that begins under a
  lost claim is stopped as it registers. The taker and the old process share one
  run-log, and a line of the old one would hide the taker's death or read as the
  taker's end (`last_process_liveness`).
  A context entered again for an id this process holds, in the same thread or another,
  uses the claim, and the last context of the id to exit releases it. The held ids are
  counted in the process's memory (`_HELD_PROCESS_CLAIMS`) and not read from the file:
  a claim without `pid_ns` can name this host, pid and boot for a predecessor that died
  in a container restarted in its pod. A restarted container gets a new namespace, so
  a predecessor's claim that records one is judged through its run-log, up to the
  window. Two containers that share a host name and a boot, each with
  mosaic as pid 1, differ by `pid_ns`. `runlog.pid_namespaces_agree` is the one
  rule (a namespace left unrecorded allows any), and `names_this_process`,
  `same_process`, the match of a claim to a run-log `started` record and
  `process_liveness.is_local` all use it, and so do the pid checks of a driver lease
  (`DriverLease.pid_ns`) and of cancel's signals. `inflight_state` checks a pid of
  the claim only where `is_local` holds, so a pid of another namespace is judged as
  one of another host. An error while taking the claim propagates. The attempt runs
  untracked only when the run-log directory cannot be written at all (permission or a
  read-only file system) and no holder was seen, so no error lets an attempt run
  beside a holder. While this process holds the claim, `inflight_state` reads a claim
  of another process of the id `dead`, because the process claim is taken only once
  every other process of the id is over, so a resumed attempt takes its own entries
  back through the entry's token. A read-only verb opens no `job_context`
  (`tests/core/pipeline/test_process_claim.py`, `tests/cli/test_cli_read_only.py`).
- Outside `Pipeline.clean`, a whole feature run is removed only through
  `remove_feature_run` (`feature_run_removal.py`): an intent record with the run's
  `params.json` in the cleanup's run-log, then the index rows, then the directory,
  then a done record. In attempt mode the rows go through the rows file and the
  directory after the commit (`tests/core/pipeline/test_feature_run_removal.py`).
- A fit runs under `held_run_root` (`entry_claim.py`): `run_feature` claims the run
  root once `load_state` misses, loads the state again under the claim, and a timer
  refreshes the claim until the fit and its save end. A live holder refuses with
  `run_root_held`, which `execute_step` does not count as a step failure. Apply is
  unclaimed (`tests/core/pipeline/test_fit_claim.py`).
- A fit runs again when its record drifts (`_check_fit_inputs`, before the run root
  exists) or under `refit`, once per request: a `refit` loads the fit instead when the
  record in the run root names the invocation's execution id, and a retry of a step then
  fits once. A drift is checked again under the claim, and a record that no longer
  drifts is loaded. A refit offers `load_state` an empty directory outside the dataset
  (`_RefitScratch`, removed after the feature closes) and requires `False` from it. A
  `True` raises `CannotFitAgain` with the cause `loads_elsewhere`, as does a `fit` that
  writes into the directory (`wrote_outside_run_root`). The engine then binds the real
  run root through `bind_run_root`, as it does for a first fit, and a fit pinned by
  `fit_set_pinned_by` streams its training entries whatever the invocation asks for, and
  any other fit streams the invocation's manifest. A drifted fit stored in a linked
  dataset refuses with `linked_fit_drifted` (`LinkedFitDrifted`), and `refit` fits it
  into the reading dataset (`tests/core/pipeline/test_fit_input_drift.py`). A definition
  for which `records_fit_inputs` is false is not fitted by `refit` (`run_feature`
  ignores it, and a plan reports it as a problem), and its refusal says to declare
  `fits = True`. `overwrite` does not fit. It recomputes outputs from the stored fit. A
  due fit over an entry with a missing referred file stops
  (`refuse_missing_reference_files`).

## Parallel runs

- A `ProcessPoolExecutor` comes from `caller_guarded_process_pool` (`process_pool.py`),
  whose workers wait on the parent sentinel of `multiprocessing.parent_process()` and
  `os._exit` when the caller dies. A worker holds both ends of the executor's pipes, so
  a caller killed by SIGKILL never gives it end of file. The sentinel is a pipe that the
  caller holds under every start method, whereas the worker's own parent is the
  forkserver under `forkserver`. The guard reads no process id and no clock, sets no
  `PR_SET_PDEATHSIG`, which fires on the death of the thread that spawned the worker,
  and leaves signals and process groups alone. A worker's standard output is its
  standard error, by the descriptor and by `sys.stdout`, because the caller's standard
  output can hold a command's JSON. A worker returns its result through the pool and
  prints nothing that the caller reads. `redirect_stdout` in the caller reaches no
  spawned worker, and around a conversion it swaps an object that every thread shares.
  The caller's own initializer runs after the guard, so an initializer that hangs or
  raises leaves a worker that ends with the caller. The pool is a `CallerGuardedPool`: a
  watcher thread, started after its first `submit`, polls the executor's broken flag and
  kills the live workers (`CallerGuardedPool.kill_workers`) once it is set, because a
  worker that ignores SIGTERM keeps the manager thread's join waiting under the
  executor's shutdown lock, and a kill from any thread that waits for that lock never
  runs. `EntryPool.drain_one` and both settles also call `kill_workers()` before they
  hand back, raise or return.
  The watcher holds the pool weakly, so that a pool dropped without a shutdown is
  collected, and a pool shut down stays alive until the watcher returns, because a break
  during a shutdown needs the kill. It also wakes the executor's manager thread when a
  started worker has exited while the pool is live, since CPython's `submit` wakes the
  manager before it starts the worker it adds, and a worker that dies alone after the
  last submission would otherwise go unseen and the pool would hang
  (`tests/core/pipeline/test_worker_caller_guard.py`, `test_entry_pool.py`).
- The memory limit comes from `read_memory_limit` (`memory_limit.py`): a container's
  cgroup limit, else the host's memory. The floor, the gate and the run-log's limit
  figures read it, never `psutil.virtual_memory()` alone.
- The usable processors come from `read_usable_cpus` (`cpu_limit.py`): the smaller of the
  affinity count and the smallest cgroup CPU quota from the process up to the root,
  rounded up. It shares the cgroup walk of `memory_limit.py` (`cgroup.py`). `host_cpus`,
  the default worker count, a plan's `cpus` and `default_workers`, the media probe pool
  and the `machine` object of the `started` event (`usable_cpus`, `usable_cpus_source`;
  `logical_cpus` stays the host's) read it, never `os.cpu_count()` alone.
  `physical_cpus` divides a binding quota by `threads_per_core`, as a queue job's CPU
  request is sized (`tests/core/pipeline/test_cpu_limit.py`, `test_parallelism.py`).
- A run measures the memory the kernel cannot reclaim, which a limit kills a job for:
  the cgroup's `anon + shmem`, plus `kernel` under cgroup v2, where `read_memory_limit`
  returns a cgroup source, else the `/proc` tree sum of `RssAnon + RssShmem`
  (`memory_watch.py`). It fixes its measure at the base sample, non-reclaimable where
  that sample measured it and tree RSS where it did not (macOS). The estimate, the
  worker bases, the peak sample and the budget all use that one measure. A sample or
  worker that lacks the figure in a non-reclaimable run is left out and is never read as
  0 (`tests/core/pipeline/test_run_measures.py`). `peak_rss_bytes` stays tree RSS.
- The per-row estimate is `RowCostEstimate` (`admission.py`). `bytes_per_row`
  is `None` until an observation exceeds the fixed part, and the gate reads
  `None` as no estimate. A process worker samples its own `RssAnon + RssShmem`
  from before its load to after its write (`peak_nonreclaimable_while`).
- Every exit of an entry lowers `EntriesInFlight`: an output written, a load of no rows,
  a failure, a skip without a table, and missing pair rows. An exit that does not would
  stall the gate (`tests/core/pipeline/test_run_measures.py`).
- Each computed entry runs as an `EntryTask` through `run_entry` (`entry_task.py`) in
  every mode. The task's `source` is the table the parent loaded or an `EntryLoad`, which
  the worker loads through `load_entry_data` and `entry_bounds_filters` inside a memo that
  `ParquetFooterMemo.from_records` builds from the parent's `FooterRecord`s, keyed by the
  path as the load spells it. The worker checks the columns, refuses an arena-blind input,
  applies, trims and writes the output with `create_parent=False`, and the parent records
  the row from the report. A load that returns no table reports `written=False`, and the
  entry leaves the in-flight record without a row. A process worker runs it through
  `run_entry_in_process` with the feature its `FeatureWorker` holds, which the worker
  builds at its first task (`_built_feature`) and keeps for the pool's life, and which a
  build that raised leaves unbuilt, so the worker's next task builds again. The pool's
  initializer (`start_feature_worker`) builds nothing. The worker reads its base before
  the load, which for the task that built the feature contains the feature's state, with
  nothing subtracted, because a run hands a process worker no table. An input failure
  (any load error but `EntryRowsMissing`) and a trim or write failure that is not the
  entry's own (an `OSError`) return as an `EntryFailure`, and the run raises it.
  `EntryRowsMissing`, the one base of an entry that loses the rows its merge needs, a
  trim, a complex output column (`ComplexOutputColumn`) or an Arrow conversion that
  refuses the entry's data (`is_entry_output_error` in `writers.py`) and any other
  entry error raise in the task and are recorded as an `entry_error`. The task
  loads its entry's input, with the load's `expands_individuals`, `pair_filter` and
  `overlap`, unless the feature is the cross join, which loads in the parent through
  `iter_manifest` and hands the task the table. Under overlap the run names the
  neighboring entries from its manifest, and the task reads their inputs, windows them
  by frame and trims the output (`core_selector`, `load_neighbor`, `with_neighbors` in
  `loading.py`). `iter_manifest` calls the same functions for `verify.py`, which reads
  an overlapped run beside it. A pair-filtered task builds its entry's nearest-neighbor
  lookup through `nn_pair_filter` before the load: a pool thread from the run's
  dataset, and a process worker from the dataset `worker_dataset` opens without its roots
  (`ensure_roots=False`). The fit's input stream builds it in the parent. A neighbor table
  that cannot be read is an input failure, which ends the run with its error and no
  `entry_error`. `entry_task.py` names no index module, the run-log or `job` in its own
  imports (`tests/core/pipeline/test_entry_task.py`, `test_entry_errors.py`,
  `test_pair_filter_load.py`, `tests/meta/test_entry_task_imports.py`).
- `apply_seconds` runs from the dispatch, so it contains the load of an entry whose
  worker loads it and, for the entry whose worker built the feature for it, that build,
  and ends at the end of `apply`. `after_apply` stamps it in serial and thread mode, and
  in process mode it is the moment the outcome was set less the worker's
  `seconds_after_apply`, which runs from the end of `apply` to the worker's return.
- A feature run's process workers start through `start_feature_worker`, which makes
  SIGTERM and SIGINT do nothing in them (`ignore_stop_signals`: a handler, because an
  ignored disposition survives `exec` into a subprocess of `apply`). A stop signal to
  the process group does not stop a worker. With the cancel handler of
  `install_signal_handler` (`mosaic run`, the pipeline driver), either signal cancels
  the run, and the workers finish their entries. Without it SIGINT raises
  `KeyboardInterrupt` in the run's process, which waits for the workers to finish their
  entries, and SIGTERM ends that process by default, so the caller guard
  (`_exit_when_caller_ends`) ends its workers mid-entry. A second signal to a process
  with the handler kills the live workers of every guarded pool
  (`kill_guarded_workers`), and an abandoned settle kills them
  (`EntryPool.kill_workers`), so the run's process can exit. `run_feature` checks for a
  cancel after the pool finishes, so a cancel that arrives while the last entries are in
  flight ends the run `cancelled` in every mode, with every row recorded. The ops'
  pools, the TRex and frame-extraction pools and the worker-base probe keep the default
  dispositions (`tests/core/pipeline/test_run_exits.py`, `test_parallel_run.py`).
- Every exit of `run_feature`'s apply loop, a cancel, an interrupt or an error, flushes
  the index rows, prints one stderr line when entries are in flight, and settles the
  pool with `settle(results_only=True)`: a call that returns has written its output and
  gets its row, and a call that raises is not recorded. It flushes again, records
  `entries_written` once, and raises the exception that ended the loop. A failed flush
  and a settle that raises are each a note on the exception raised. The errors raised
  while recording the outputs in flight, which the settle dropped, are one note:
  `N of the outputs of the entries in flight raised while being recorded, the first: <type>: <message>`.
  In a notebook or the Python API, a second `KeyboardInterrupt` during the settle
  abandons it and is raised instead, with the first exception as its context, after the
  second flush has run. A feature run's pool (`hand_back_on_break`) hands back every
  call finished before a break of a process pool, results first, before it raises; a
  worker's `KeyboardInterrupt` is dropped. The ops' pools (`EntryPool.for_settings`) do
  not hand back. A feature run's process worker that a signal to the process group
  reaches, such as a terminal's Ctrl-C, a notebook's interrupt in process mode or a
  group cancel the run handles, finishes its entry, which the run records
  (`tests/core/pipeline/test_run_exits.py`, `test_entry_pool.py`). A group SIGTERM that
  the run does not handle ends its process and, through the caller guard, its workers
  mid-entry. These leave an output on disk without a row: a parent killed by SIGKILL or
  the out-of-memory killer, for each output its workers wrote whose row it had not yet
  flushed; thread workers still running after a second interrupt; a process worker
  killed after its rename and before it returned. A rerun serves such an output when its
  provenance is blank on both sides and recomputes it otherwise. A process worker killed
  while it writes leaves a hidden temporary file and no output. The temporary name of
  `atomic_write` names its writer (`atomic_temps.py`: the attempt that
  `job_context` holds through `writing_attempt`, else the pid with its boot and host;
  an `EntryPool` made inside an attempt carries it into its thread and process
  workers, so a pod killed on another host is judged by the attempt's run-log),
  and `sweep_atomic_temps` removes the orphans at the start of a feature run, a
  conversion and a resample, beside `sweep_staged`, reading liveness through
  `process_liveness.attempt_is_over`. A file of a writer that runs or is not known to be
  gone stays, and one of no named writer goes after a day
  (`tests/core/pipeline/test_atomic_temp_sweep.py`).
  A converted table that the dataset does not keep lies in a scratch directory of
  `TMPDIR`, used as given, or else of `tempfile.gettempdir()` (`track_scratch.py`),
  named by the same process tag. The first use in a process removes the directories of
  processes that `process_is_dead_without_clocks` knows to be gone. It compares no
  start time and no boot named by a start time, because a directory lives for a whole
  read and the wall clock can step in it
  (`tests/core/pipeline/test_track_scratch.py`).
- For an entry whose task loads it, the parent checks for a cancel, waits for a free
  worker (`EntryPool.wait_for_worker`), runs the gate (`admission_margin` above 0) and
  then the floor when there are several workers, enters the entry in flight and
  dispatches it, so at most `workers` entries are in flight. For an entry the parent
  loads, the gate and the floor run in `before_load`, before the table is read, and the
  wait for a free worker comes after the load. Both hold back through
  `EntryPool.drain_one` and `wait_for_memory`, and `run_feature` builds its pool with
  `floor_at_submit=False` and its own `MemoryWatch`. Until an entry with input rows is
  written the gate runs each entry alone. Its budget (`admission_budget`) is the
  limit's available memory plus the run's tree in the run's measure, capped at the
  limit, less the floor. `EntryOverMemoryLimit` compares the unmargined prediction with
  the limit less the floor, never with what is available now
  (`tests/core/pipeline/test_parallel_run.py`).
- Entries go largest first (`by_rows`) only with the gate, and only the apply order
  moves. The fit reads `manifest` in its own order.
- `run_feature(phases=...)` applies the entries in `ApplyPhase`s of one attempt, each
  with its own workers, mode, margin and worker-base measure, through one `_apply_entries`
  call and one `_PhaseState` each. The run assigns `_RunCost.phase`, the one attribute the
  sampler reads, after the earlier phase's pool has closed and written its final
  `resources` event and before the next phase's first entry enters. A phase closes its own
  pool on every exit. The cache hit is one claim of the attempt, made after the last phase.
  Consecutive phases that run alike (`_ApplySettings.runs_like`) are one phase, because
  two phases that read as one mode would leave that mode's levels and peak to the later
  phase's last event (`tests/core/pipeline/test_apply_phases.py`).
- A run keeps each written entry's flight, from its dispatch, or from the parent's load
  of a cross-join entry, to its output written, and `in_flight_levels` of the
  `resources` event is the time, rows and tree CPU at each count of entries in flight
  together. An entry's rows spread evenly over its flight, an entry whose output was not
  written adds neither rows nor time, and level 0 is not written, so `RunCost` rebuilds
  the same levels from the `entry_end` events of a log that wrote none. The peak sample
  sums the covariates of the entries in flight into `peak_in_flight_pair_frames`,
  flagged by `peak_in_flight_pair_frames_bound` when any carries the lower bound of a
  blank cell. An entry's covariates are read once, from the tracks and media indexes
  (`tracks_covariates`), before the first entry loads, so the read falls in no flight
  (`tests/core/pipeline/test_run_measures.py`). The flight of the entry whose
  process worker built the feature for it contains that build, and its
  `entry_end` records the build's seconds as `build_seconds` (`EntryMeasure`,
  `EntryCost`), left out where no build ran.
- `MemoryWatch` keeps the processes below this one and walks the tree
  (`children(recursive=True)`) to find them: in `begin()`, when a read finds the last walk
  `ESTIMATE_SAMPLE_INTERVAL_SECONDS` old, and after an `EntryPool` process submission when
  the calls not yet done (counted before the submit, plus one) outnumber the workers the
  watch has found since the pool was made. A failed walk keeps the members. `sample()` and
  `cpu_seconds()` read the known members between walks, so a process that joined between
  walks, a feature's own subprocess, is missing for at most an interval. A member's CPU
  counts from the walk that first finds it, and a reaped direct child's base is
  subtracted, because the reaped children's time already holds its whole CPU.
  `cpu_seconds()` reads this process's own time under the membership lock after the
  leaves, so a reaped direct member's time is in that read. A grandchild that its parent
  reaps leaves the figure at its reap, and its whole CPU returns when that parent is
  reaped. A run's walks are bounded by its wall time over the interval, plus one per
  process worker, whatever its entry count
  (`tests/core/pipeline/test_per_entry_cost_growth.py`).

## Reading a run

- `load_run_matrix` (`run_matrix.py`) reads one run's parquet files into an array and
  writes nothing. It takes the files from the feature index and never builds a path
  from an entry name, resolves an unpinned `Result` through `current_run_id`, and
  orders entries by `(group, sequence)`.
- It refuses an unfinished run, an output the index lists and disk lacks, and a scope
  naming an entry the run lacks, unless `allow_partial` is set. `load_values` skips a
  missing output with a note.
- The array is sized from the footers (and from the `perspective` column, so the count
  is of the rows returned), checked against available memory, and filled in place a
  batch at a time. A step that concatenates per-entry arrays doubles the peak.
- A batch size does not bound what pyarrow holds: it decodes a whole row group of the
  columns it is asked for, about twice their float64 size, and a feature output is one
  row group up to a million rows. A file that would take more than `BLOCK_BYTES` is read
  a block of columns at a time, and the memory check counts the largest block
  (`tests/core/pipeline/test_run_matrix.py`).
- `load_run_table` (`run_tables.py`) reads one table that the feature declares in
  `run_tables`, at its stored dtypes, and writes, locks and creates nothing. It
  resolves the run as `load_run_matrix` does (`resolve_run_to_read`) and takes the
  declaration from the version that wrote the run, never the current one: it reads the
  run's `params.json` and, for a definition, the pinned version's sidecar under
  `definition_scope(ds, load=False)`, so no source is imported
  (`declared_tables_of_run`). `run_table_path` holds the checks the reader and
  `preview_run_table` share, in order: the run, the declaration, a finish time on every
  index row, and the file in a run root of the lookup order. Its errors are
  `RunNotFound`, `RunIndexEmpty` and `AmbiguousRunLeaf` (an unpinned read, through
  `resolve_run_to_read`), `RunReadInvalid` (an undeclared name, a column the table
  lacks, an unreadable `params.json`, a definition run that records no definition or
  whose version the reading dataset lacks, as when a link holds it), `RunIncomplete`,
  `RunOutputsGone` and `RunTooLarge` (`tests/core/pipeline/test_run_tables.py`).
- `run_feature` checks the declared tables where the run's state is a fit of this run:
  after `save_state`, before `fit_scope.json` is written, and after a `load_state` that
  returned `True` from a root holding `fit_scope.json`. A table absent there raises
  `RunTablesMissing` before any entry is applied, and a fit removes the files its save
  wrote, so a later run fits again and meets the same refusal. A fit again (a drift
  refit or `refit`) runs into the root of the earlier fit, so each declared table must
  also be among the files the fit wrote or rewrote (`saved_state_paths` over a listing
  taken before `fit`), and a refusal removes the earlier tables, which `load_run_table`
  would otherwise serve. A root without `fit_scope.json` is not checked, because an
  apply run given a `model` writes no tables
  (`tests/core/pipeline/test_run_tables.py`).

## Verification

- `verify_plan` (`verify.py`, behind `mosaic pipeline verify`) fits each complete fitting
  step again into a scratch directory and compares it with the stored run. It never
  offers a stored bundle to `load_state`, which would answer that the state is cached
  and skip the fit, and it writes nothing under the dataset
  (`tests/core/pipeline/test_verify_plan.py`, `tests/cli/test_cli_read_only.py`). It
  plans under a `load=False` definition scope and raises `load` around the check of a
  `def:` step alone, which loads the version its plan pins
  (`tests/core/pipeline/definitions/test_maintenance.py`).
- A step due a refit is skipped (`PlannedStep.refit`) and counts as unfinished: a fit of
  today's inputs differs from a fit of older inputs without failing to reproduce. A
  fit that verification does run binds its scratch directory as the run root
  (`bind_fit_root`).
- A tag-reading step is rebuilt from the revision its stored run recorded in
  `_scope.tag_read`, not the plan's, because a later run may have recomputed edited
  entries under the same id (`tests/core/pipeline/graph/test_pipeline_tag_revision.py`).
- A feature that declares `run_tables` is verified on each table with the report. A
  non-fitting class that declares tables is verified even when it declares no
  `report_file`. A declared table missing from the scratch fit or from the stored run
  makes the step `error`, and the reason names the file and the side. A fitting step
  compares its tables with every other file of its state. A non-fitting step lists the
  report first in `verdict.state` and then each table in declaration order. A file that
  compares no value is `unchecked`, and a non-fitting step is `error` only when every
  file it compares, the report and the tables, is unchecked
  (`tests/core/pipeline/test_verify_plan.py`).
- A report that compared nothing is not `ok`. `ok` needs one verified step and no step
  without a complete run or due a refit. Values of different kinds are a mismatch, and a
  value the walker cannot read or traverse is named in the detail and not counted as
  compared (`_Found.compared`, `unchecked`, `mismatch`).
- The fit's frames come from `fit_input_stream` (`run.py`), the one stream `run_feature`
  fits on. A change to what a fit reads changes both.
- A fit with `series: "recording"` is refitted on the recording's layout
  (`build_manifest(series=)`, the layout handed to `fit_input_stream`), and its entries
  are decoded again as the run decodes them. `verify.py` builds the loads through
  `EntryLoader` and chooses each recording part's walk through `probe_part`, which
  `run_feature` calls too. A part that reads until a break goes through
  `stream_recording_part` and any other entry through `load_entry_table` and
  `apply_series`, each with nothing written, and an output compares with the stored one
  as an entry's does. A walk that fails or reads no rows for a stored entry is `differs`
  (`tests/core/pipeline/test_verify_plan.py`).
- A feature is held to equality unless it has an `n_threads` param or a `device` other
  than `cpu`. A new network feature declares one of them, or its verification fails on
  a machine with another thread count.

## Media variants

- `write_media_variant_row` is the one writer of `media/preprocess/index.csv` and
  `read_media_variant_index` the one reader (`preprocess_index.py`).
- `preprocess` writes a file for every camera of an entry, under one claim of the entry
  (`media_variant_work_root`), and counts cameras. `MediaVariantRow` keys on camera and
  is judged per camera.
- A variant owes every camera that the media index lists for an entry it has a row for,
  so one that lacks a camera reads `partial`. `_variant_record` (`inventory/media.py`)
  is the one place that decides it, and a plan measures its step against that target
  (`tests/core/pipeline/inventory/test_inventory_media.py`).
- `VariantLookup.resolve` (`variant_source.py`) refuses an entry with no variant row,
  a missing file or drifted media
  (`tests/core/media/preprocess/test_variant_source.py`).
- `to_source_space` (`placement.py`) refuses an unclassified numeric column under any
  mapping but the identity (`tests/core/media/preprocess/test_placement_map_back.py`).
  `MediaInputParams` refuses a frame window beside `media`.

## Label series

- The rule a series follows is declared in the registry (`label_series.py`), and a
  path does not decide it.
- The series are `keypoints`, `tags` and `behavior`. `tags` has one key, `dataset`, and
  a revision is the whole tag table. `behavior` is keyed by scoring id, a revision is
  one scoring's events across its sequences, and its CSV is written from the API's
  database beside the payload.
- An uploaded label file enters its sequence's composition (`sequences.csv`), and a
  series revision enters none.
- `write_series_revision` (`label_series_index.py`) chooses every filename and number,
  and the caller supplies bytes and an `origin` mapping. A payload whose digest
  matches the latest revision writes nothing. The payload must be deterministic
  (sorted, compact, without a timestamp).
- A save reserves its number before it writes the index, without the lock: one past
  the higher of the index and the directories on disk, with the revision directory
  created exclusively. The write's decision, under the lock, raises
  `RevisionReservationStale` when a revision at or above the number was indexed
  since, and the save removes its directory and reserves again above it.
- While the dataset indexes no row of the key, the latest revision is the one that a
  reference without an origin resolves through the dataset's links
  (`label_series_rows`), so a copy's first save numbers past the source's latest.
- Only the payload is digested and compared. `revision_export` checks an export's
  digest where it is read. A revision whose payload changed raises
  `LabelSeriesTamperedError` at scan, and `resolve_series_refs` and the opener of a
  behavior revision (`check_revision_payload`) raise it when a plan or a run names the
  revision. Its `path` is the changed file's place in the series layout,
  `labels_raw/<series>/<key>/rev<N>/<file>`, whichever dataset stores the revision. A
  caller does not parse the message for it.
- A series is recognized by its `.mosaic-series` marker (`is_under_label_series`).
  `ensure_series_root` does not count mosaic's bookkeeping files as a squatter.
- A prune verb, when one exists, keeps every consumed revision
  (`tests/core/pipeline/test_label_series.py`).

## Inventory

- The inventory only reads. Truth is the indexes and files on disk, every view is a
  cache, and `InventoryCache.revalidate()` stats the index files to find a stale one.
  A moved feature index rereads the `feature` kind alone, and any other moved index
  every kind. It also stamps the indexes of each linked dataset for the kinds the link
  provides, so a linked index that moves, and a link that becomes reachable or goes
  away, moves the view the same way. `InventoryCache.generation` advances with each
  reread, and `ParquetFooterMemo` (`parquet_reader.py`) keeps the parquet files that
  parsed and the footers a run reads, by path, inode, size and modification time, so a
  scan reads only the outputs that moved. A scan reads each index once, so a per-entry
  lookup is one set or dict built per index, never a pass over its rows per entry
  (`tests/core/pipeline/inventory/test_inventory_scan.py`,
  `tests/core/pipeline/graph/test_pipeline_plan_scale.py`).
- `classify` (`inventory/model.py`) is the one place a status is decided. Files ahead
  of index rows are damage only on a finished run
  (`tests/core/pipeline/inventory/test_inventory_model.py`).
- `ArtifactKind` and `ArtifactStatus` are defined in `artifact_kinds.py`, which
  imports the standard library only, and the inventory re-exports them. A caller
  that declares a field over them loads no pandas.
- Coverage is the set of keys that exist, and the key type differs by kind (the
  `DatasetInventory.coverage` overloads). A kind nobody registered is listed in
  `unavailable_kinds`.
- `read_run_params` is the only reader of a feature run's `params.json`, and tells
  absent from unreadable (`tests/core/pipeline/inventory/test_run_params_reader.py`).
- `ArtifactRecord.refit` is the `FitDrift` of a feature run whose fit is due a refit,
  measured with the run's drift through one `DriftReads` per inventory read, and a
  linked run's record names the link. `RefitWire` (`inventory/wire.py`) projects it for
  the wire as counts, a sample of up to five entries, the fields fitted again, the link
  and `asked`, and its `summary()` gives the line that each command prints
  (`tests/core/pipeline/inventory/test_inventory_scan.py`).
- A feature run's target comes from `feature_run_target` (`inventory/scan.py`): a
  run is measured over the entries its invocations asked for (`_scope.asked`) and
  its index rows. A scope-free run asked for every entry (`_scope.asked_all`) is
  measured over every entry. The scan and the `inventory_wire` projection share it
  (`test_a_scope_dependent_projection_matches_the_scan`,
  `test_a_scope_free_projection_matches_the_scan`).
- `PREPARED_DATA_KINDS` (`models.py`) is the one list of the `models/` kinds that
  contain training data. The trained-model inventory and model deletion both judge a
  kind through `holds_trained_models`.
