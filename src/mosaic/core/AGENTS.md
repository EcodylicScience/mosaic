# mosaic.core

This directory owns the dataset (its roots, manifest and scans), the track converters
and schemas, the parameter vocabulary, and media I/O. The guide in `core/pipeline/`
covers that package. Layering and the `Params` hashing rule are in the root guide.

## Imports

- `core/__init__.py` binds every public name on access, and its module-scope imports
  are standard library only. Importing a leaf loads neither pandas nor h5py
  (`tests/meta/test_core_lazy_exports.py`).
- `entry`, `params`, `strict_model` and `individuals` are leaves, and `length_columns`
  imports the standard library only (`tests/meta/test_core_params_is_a_leaf.py`).
  `help_cards` imports pydantic, yaml, the standard library and `strict_model`
  (same test). `session_clock` imports numpy and the standard library only
  (same test).
  `manifest.py` and `track_converter.py` import nothing from `dataset.py`.
- `expressions` parses at module scope with the standard library alone and imports
  numpy inside `evaluate`, so the column contract reads an expression's names without
  numpy. It is not in `LEAF_MODULES`, whose walk reads function bodies. The test
  reads its module-level statements and checks that importing it loads no numpy.
- `ensure_track_converters_registered` imports `track_library` and
  `ensure_label_converters_registered` imports `behavior.label_library` on every call.
  Do not guard either on emptiness. A caller who registers a converter first would lose
  every built-in (`test_registering_a_converter_first_keeps_the_built_ins` in
  `tests/core/track_library/test_track_converters.py` and
  `tests/core/test_installed_label_converters.py`). The first call of a process also
  loads the converters that installed packages declare in `mosaic.track_converters` and
  `mosaic.label_converters`, through `load_installed_classes` in
  `mosaic/entry_points.py`, which every entry point group of classes shares.
- `core/media/` imports nothing from `behavior` or `tracking`. It does import
  `core.pipeline` modules (`media_index`, `joined_export`, `index_lock`, `provenance`).
- `core/media/__init__.py` and `core/media/preprocess/__init__.py` bind their names
  on access. A module that `Dataset` or the inventory imports defers its import of
  `video_io`, `imgstore_io` or a step module into the function that reads frames
  (`tests/meta/test_media_lazy_exports.py`).
  Frame sampling for annotation is in `tracking/frame_extraction/`.

## Upward imports

`core` imports upward only inside functions, at the sites below. Any other upward
import is a layering break. `tests/meta/test_core_upward_imports.py` lists each import
whose module is spelled in the source, by file and enclosing scope. A new one joins
both lists. The last two sites below build the module name at run time, as
`toolkit_model_for_ref` does, so no scan sees them and only this list names them.

- `core/__init__.py` `__getattr__` re-exports `register_feature` on first access, which
  keeps `core` and `behavior` out of an import cycle.
- `label_converter.ensure_label_converters_registered()` imports
  `behavior.label_library` to fill `LABEL_CONVERTERS`.
- `core/pipeline/graph/resolve.py` reads `FEATURES` and the refused installed features
  (`tests/meta/test_graph_imports.py`),
  calls `mosaic.tracking.register_ops` to fill `OPS`, imports a feature
  definition's toolkit models by `ref` (`toolkit_model_for_ref`), and fills the
  built-in registries for a definition's check (`fill_builtin_registries`).
- `core/pipeline/run.py` imports a feature's module by its `__module__` to rebuild the
  feature in a worker process. For a `mosaic_definitions.` module it first opens the
  manifest read-only and registers the dataset's definitions directory with the
  definition finder (`register_definitions_root`).
- `core/pipeline/run.py` asks the feature registry which installed package supplied a
  run's feature (`_feature_distribution`), which its rows record.
- `core/pipeline/row_families.py` `post_commit_hook` imports the module that a row
  family names as `post_commit_module`, to register the hook of a family whose hook
  lives in a module that imports the row module (the selection index names
  `tracking.frame_extraction.selection`).

`tracking` adds its runs to `core`'s views through `register_inventory_contributor`
(`tests/core/pipeline/inventory/test_inventory_contributors.py`) and
`register_reconcilable_index`, and its working roots to reconcile through
`register_identity_reconciler`. `mosaic.tracking.register_ops` registers all three, and
importing `mosaic.tracking` registers none.

## Entry names

- **An entry name is one path component.** `validate_entry_name` (`core/entry.py`)
  refuses `/`, `\` and NUL at write boundaries and on no read path
  (`tests/core/pipeline/test_tracks_index.py`).
- **A group never holds `__` or ends in `_`**, which would run into the separator
  `parse_entry_key` splits a key at. `validate_group_name` refuses it at the write
  boundaries that name a group (the raw scan, the tracks and labels index writers, a
  promotion, a converter's entry), and a `group_path_pattern` with several captures
  joins them with `_`
  (`tests/core/test_entry_tokens.py`, `tests/core/test_scan_sources.py`).

## Dataset roots

- A root resolves inside the dataset (`validate_root_inside`). A scan source may point
  anywhere and is not created or walked at load time.
- An absolute root resolves through the path map (`MOSAIC_PATH_MAP`, `remap_roots`):
  as written when it exists, else under the map, else as written. `get_root` and
  `_ensure_roots` do this, so a pod creates no directory under the recorded prefix. The
  manifest keeps the roots as recorded, and `remap_roots` never writes into it. With no
  map `get_root` returns before the stat (`tests/core/test_dataset_path_map.py`).
- `backfill_roots` (`manifest.py`) fills an absent root and leaves a present one where
  it is. It does not fill `media_raw`, which may be absent. Media accessors therefore
  resolve through `Dataset.resolve_media_root()`.
- Code reads each tracker working root from `TRACKING_ROOTS`
  (`tests/core/pipeline/test_tracking_roots.py`).
- A walk of the dataset for user content skips four things by path, because
  `exclude_patterns` match basenames only: `_tracking/` by path component
  (`is_under_tracking_root`), `feature_definitions/` by path component
  (`is_under_definitions_root`), media variants by resolved path
  (`media_variant_filter`) and label series by their marker (`is_under_label_series`).
  `_probe_dir_rows` checks the first three and `iter_track_files` the first, second
  and fourth, through `SourceFileFilter` (`source_file_filter`), the one per-file
  rule of the tracks and labels walk. A new walk checks each that applies
  (`tests/core/pipeline/test_tracking_roots.py`,
  `tests/core/media/preprocess/test_preprocess_index.py`).
- `feature_definitions` is a declared root: the first open that is not read-only
  creates it, a read-only open creates nothing, and `reindex` leaves it alone.

## Paths in a dataset

`project_file/path_table.py` lists every index column and every file field that holds
a path, with how it holds it and the folder a relative path is read against. A new
path column or key goes into it, or a project file keeps the original's path
(`tests/meta/test_path_table_is_complete.py`, which also lists each text column that
holds none). It is wider than `INDEX_PATH_COLUMNS` in `dataset.py`, which the
portability passes rewrite as one path per cell: arrays and JSON cells are only in the
table.

## Manifest

- `manifest.py` defines the format as pydantic models. A read migrates an older version
  in memory and writes nothing, and a newer version raises `ManifestVersionError`. The
  `MANIFEST_VERSION` docstring says when to bump it. A manifest is written at 11 when a
  media source declares a `clock`, ahead of all others (`TestMediaClock`), at 10 when a
  media source declares an `entry_pattern` or `camera_sets` (`TestCameraSources`), at 8
  only when a tracks or labels source declares a `group_path_pattern` with more than one
  capture group, at 7 only when one declares a `sequence_path_pattern`, at 6 only when
  it declares a link (`links`), at 5 only when a tracks or labels source declares a
  `group_path_pattern`, and at 4 only when a media source declares a `division` or a
  write raised it for division rows (`written_manifest_version`), and every other at
  `UNDIVIDED_MANIFEST_VERSION`. `Dataset.declare_source_tracks` raises it to 9
  (`SOURCE_TRACKS_MANIFEST_VERSION`) before a tracks table is left unstored. A write
  that raises a version takes the higher of its own and the present one, and
  `Dataset.save` keeps the file's version from 9 up. A read of a manifest below 8
  refuses a `group_path_pattern` with several capture groups, which version 8 reads as a
  joined name. `DatasetManifest` keeps unknown top-level keys in `preserved`, while
  sources and tags refuse unknown keys (`tests/core/test_dataset_manifest.py`).
- A `Dataset` setter checks the manifest it would make before holding it
  (`Dataset._adopt_manifest`). A refused value does not reach `save`
  (`TestARefusedSetterLeavesTheManifest`).
- A declared absolute source or link path resolves through the path map as a root does
  (`Dataset._resolve_declared_path`), so a link written under another machine's prefix
  opens in a pod (`tests/core/test_dataset_links.py`).
- `write_manifest` is atomic. A writer that may race another goes through
  `Dataset.mutate_manifest`, which re-reads and writes under `index_lock`.
  `declare_scan_source`, `undeclare_scan_source` and `update_tags` are the locked
  forms of the source and tag edits, which the MCP's `manage_dataset` calls. The CLI's
  `sources add` and that tool build a source through `scan_source_from_fields`
  (`source_fields.py`, `tests/core/test_source_fields.py`).
- A media source declares how the frames of its cameras are timed under `clock`
  (`MediaClock`, `tests/core/test_dataset_manifest.py`). A store is timed without one.
  `session_clock.py` turns what each camera's source gives into the session time of its
  frames and pairs the frames of two cameras. It works on arrays
  alone (`tests/core/test_session_clock.py`). `pipeline/clock_build.py` reads the files and
  `pipeline/clock_index.py` stores the result (the
  [Clocks](pipeline/AGENTS.md#clocks) item of the core.pipeline guide).
- Dataset tags use the grammar in `typed_attribute.py`, which mosaic-api shares. It
  imports only the standard library and `json_value`, both pydantic-free. The
  `JSON_OBJECT` adapter is in `json_object.py`
  (`tests/meta/test_typed_attribute_imports.py`). Keep dataset concepts out of it.
- `continuous_groups` refuses an empty or repeated name
  (`test_the_empty_group_cannot_be_continuous`). `Dataset.set_continuous_groups` also
  refuses `__` or `:` in a name, the name of an empty-group sequence, and a group with
  no indexed entry, and a manifest declaring such a name still loads. Each sequence of a
  continuous group resolves to its own media rows. A division's
  `ResolvedMedia.first_frame` is its row's `first_frame` cell. Any other sequence's sums
  the media frames of the sequences before it in name order (`_MemberPlacement` in
  `dataset.py`). A group mixing division rows with other rows places none, and neither
  does an undeclared group holding a division row. Readers map a tracks frame through
  `ResolvedMedia.sequence_frame`.
  A sequence that cannot be placed still resolves for a join or a transcode, and its
  `first_frame` raises (`tests/core/media/test_continuous_group_media.py`).
  `Dataset.sequence_first_frames` reads it for many entries, one per camera, and is
  the one reader for media drift and label conversion. Label conversion refuses dense
  labels for a sequence that starts past frame 0 or cannot be placed, and reads a
  sequence that no member precedes as frame 0 without its media
  (`tests/core/pipeline/test_labels_index.py`).
  `overlap_frames` checks the declaration against recorded frame extents
  (`core/pipeline/manifest.py`).
- `Dataset.lookup_order(kind)` is the one way to read a linked dataset's data. It
  returns the dataset, then each reachable link that provides the kind. A link opens
  with `ensure_roots=False` and `opened_as_link`, which limits links to one level. An
  unreachable link is skipped with one warning and listed by
  `Dataset.unreachable_links`. A link whose manifest cannot be used raises, except
  during a `reconcile` (`pipeline/AGENTS.md`). No code writes, renames, locks or deletes
  a path under a link (`tests/meta/test_link_reads.py`).
- `Dataset.adopt_raw_rows(source)` writes a new dataset's raw rows to name `source`'s
  files. `Dataset.adopt_tracks_raw_rows(source, entries=, src_format=)` appends the
  `tracks_raw` rows of the named entries and one format to an index that holds rows. It
  skips a promoted correction's row and writes no media or labels row. The link to
  `source` comes first for both, and the call raises `ValueError` without it. Both share
  `_link_to_adopt_from` and `_AdoptedCells`, and write each root's `sequences.csv` with
  its own composition writer. The stored form
  follows the link's path. Under a relative link, a cell is relative when its file lies
  inside the directory that the link's `..` steps lead to (`link_tree`) and neither the
  link's path nor the file's passes through a symlink (`tree_relative_cell`,
  `core/stored_paths.py`), and absolute otherwise. Under an absolute link every cell is
  absolute (`tests/core/test_dataset_links.py`).
- **A stored path follows one rule.** A dataset's own cells are relative to its base
  directory. The cells `adopt_raw_rows` and `adopt_tracks_raw_rows` write take the
  link's form, except a file outside the link's tree or behind a symlink. Every other
  writer stores a path outside the dataset absolute through `Dataset.relative_to_root`,
  annotation revisions (`anchored_keypoint_set`) included. A path map repairs an
  absolute cell and leaves a relative one that names another dataset as it is.
- **A cell written under `MOSAIC_PATH_MAP` keeps the recorded prefix.** A path outside
  the dataset that lies under a destination of the environment's pairs is written under
  that pair's source, by `relative_to_root`, `adopt_raw_rows` and
  `adopt_tracks_raw_rows`, so the shared index keeps the form the writing machine reads.
  The longest destination wins. A pair added by `remap_roots` is not reversed, and one
  for a source the environment maps drops that source's reversed pair. `IndexRowBase`
  checks an absolute `abs_path` through the environment's map
  (`tests/core/test_dataset_path_map.py`,
  `tests/core/pipeline/test_index_portability.py`).
- `splits` maps a named group to `train`, `test` or `sealed`. It is a top-level key
  and moved no `MANIFEST_VERSION`, so older code preserves it without enforcing it.
  Read it through `core/splits.py` (`role_of`, `groups_with_role`, `held_out_groups`)
  and write it only through `Dataset.set_splits` and `remove_splits`
  (`tests/core/test_splits.py`).

## Scans

- A source kind is bare (`SourceKind`) and the root it feeds ends in `_raw`, joined by
  `_RAW_ROOT_FOR_KIND`. Scanners are named for the kind (`scan_tracks`). A reader name
  ends in `_raw` only where two indexes would share a name (`read_tracks_raw_index`
  beside `read_tracks_index`).
- A scan replaces the rows its sources claim (`ScanClaim` in
  `core/pipeline/scan_claim.py`) and keeps every other row unless
  `prune_unsourced=True`. A claimed media row can stay too, where a pattern misses its
  file or outputs keep it (`test_a_derived_row_that_the_pattern_misses`). A scan claims
  through `Dataset.scan_claim`, which claims nothing for an absent source, so an
  unmounted share keeps its rows (`source_claim` is the claim a removal uses).
  `source_absence` (`scan_findings.py`) alone decides what a scan treats as absent: a
  path that is missing or a dangling link, or a folder that contains nothing or cannot
  be listed (a source of listed files is there while one of them exists). `mosaic
  report` lists as missing a source whose path is missing. A scan asks each source at
  its start, asks every source that was there again right before the writes, and after a
  file error of one, and hands the last answer to every step, the clock build included.
  A source that is absent by then writes nothing, and with `prune_unsourced` the scan of
  that kind refuses before any write. A rescan does not claim a row below an absent
  source that is nested in it (`Unclaimed`). An empty folder is a finding only where
  `source_claim` covers an index row. No scan prunes a label series, so the finding of a
  series source names `sources remove --drop-rows`. A media file moved where the file of a
  row does not exist and a new row of the same entry, camera and `video_uuid` is at a
  path that the index does not have, one for one, and none where the choice would be a
  guess (`core/media/moved_rows.py`). The old row is one that the write drops, or one of
  a source that the scan does not search (absent, or left out by `only`), which is dropped
  for it, and no other such row is. A present source that is left out covers its directory
  or its listed files without a walk. Its
  clip order, scale and assigned identity go to the new row. A restricted scan asks a
  source it left out only when a content matches. `file_moved` notes a move from a
  source that the scan does not search, and one whose two rows have different scales.
  A labels scan drops nothing and reports `entry_also_kept`. A tracks scan refuses the
  move of a format that keeps one file per sequence, and for a format that merges several
  keeps both rows and reports `entry_also_kept` where the old file is gone
  (`tests/core/test_moved_files.py`, `tests/core/media/test_moved_rows.py`). A
  tracks source and a labels source
  without `series` own the paths below their directory that their `SourceFileFilter`
  accepts, plus the resolved target of each file their walk finds, so a symlink to
  another name or outside the directory stays theirs (`source_claim`). A media source
  owns its whole subtree and the resolved path of each file its walk finds
  (`_walk_media`, the discovery half of a scan's probe, shared by
  `_media_walked_claim`), so a link to a video outside the subtree stays its own. A
  series source owns its whole subtree. A kind no source feeds (`Dataset.index_sources`)
  has no scan to prune in: `Dataset.prune_unfed_index` empties its per-sequence index,
  and the CLI runs it for `scan --kind K --prune-unsourced` only when `--kind` names the
  kind. A scan of every kind skips it. A scan of a tracks or labels directory source
  claims its whole subtree less what the kind's other declared sources own
  (`_rescan_claim`, `Unclaimed`), plus its walk, so a rescan after narrowing drops what
  the source no longer takes and keeps a sibling's rows. A row whose file is gone is
  claimed without asking the others, unless an absent one claims it. Their claim is
  built once per scan, and only when a row under the folder whose file exists, or a
  missed file, asks for it. A removal (`source_removal`) counts and drops what the
  source owns and no other source of its kind owns.
- `overlapping_sources` refuses, at declaration, two sources of one kind that could
  claim one file. Two tracks or labels directory sources without `series` whose paths
  are equal or nested are refused only for a file both walks reach, by resolved path,
  when their shared tree exists (`shared_source_files`, `SourcesShareFiles`). A scan
  checks the same pairs that hold a source it scans, `only=` included, and refuses
  before any index write. Media sources, series sources, file sources and a shared
  tree that does not exist keep the refusal by path (`tests/core/test_scan_sources.py`).
  A source in a marked folder below a directory source overlaps it in no way
  (`tests/core/test_reserved_folders.py`).
- `prune_unsourced` drops every row no scanned source claims, so on a restricted scan
  (`only=`) it is refused when a declared source the scan leaves out shares a folder,
  equal or nested, with one it scans (`_refuse_restricted_prune`): that source's rows
  would read as claimed by no source. The refusal comes before any index write. Without
  such a sibling a restricted prune drops the unscanned sources' rows as it always did
  (`tests/core/test_scan_sources.py`).
- A `MediaIndexScope` names a `directory` or lists `files`, and `write_media_index`
  replaces the rows under the one or of the other (`Dataset._checked_scope_files`
  refuses a file that two scopes take). `rearrange_media` passes file lists, so a
  reorder reaches no file that the sequence's rows do not name. `video_order` positions
  are looked up by the resolved path (`build_prior_order`, `densify_video_order`).
- A media scan reuses the measurement of an unchanged plain video unless
  `reassign=True` (an imgstore is measured again). It keeps the identity cells that a
  caller assigned (`Dataset._keep_assigned_identity`) or a pattern named, and a store's
  assigned division rows (`_keep_assigned_divisions`). An ordinary scan also keeps an
  indexed identity that a pattern or set would change
  (`test_the_files_of_a_stem_scan_move_with_reassign`). `reassign=True` moves it unless
  outputs keep it (`test_outputs_of_an_entry_hold_every_recording_that_would_leave_it`).
  Outputs keep a video that a pattern named also after the pattern is removed
  (`test_outputs_hold_the_names_of_a_removed_pattern`). They do not keep the entry or the
  camera of an assigned video that no pattern names
  (`test_an_assigned_plain_video_is_derived_again`).
- The entry and the camera of a store without a sync uuid are decided in one place,
  `arrange_media` (`core/media/scan_arrangement.py`), over the fresh and the kept rows
  of each entry the scan writes and before `refuse_merged_store_recordings`. The rules
  are pure functions in `core/media/camera_sets.py` (`store_entry`, `place_cameras`). A
  lone store has camera `""` and its serial in `camera_serial` only. The outputs that
  can hold a row are listed before the index lock (`camera_outputs`,
  `entry_outputs(linked=False)`), and a row that needs a list only under the lock is
  kept (`tests/core/media/test_lone_store_camera.py`). `arrange_scopes`, beside it,
  does this for media scopes (`test_scope_camera.py`), and `core/media/pattern_rows.py`
  decides the plain videos of an `entry_pattern` first (`test_entry_pattern.py`).
- A dividing media source and a division `MediaIndexScope` both divide through
  `Dataset._divided_rows`, which plans each recording with
  `media/division_index.py` and raises every refusal before a row is written
  (`tests/core/media/test_divided_store_scan.py`). Its rows replace every row of the
  store, and the recording is then declared continuous. The manifest is raised to 4
  before the index write and the groups are declared after it. A re-division is
  refused while `Dataset.entry_outputs` lists an output of the recording's entries,
  which needs `mosaic.tracking.register_ops()` for the tracking kinds. The undivided
  row of a store is checked on that store's entries alone, also when other stores of
  its camera are divided. A write that indexes a divided store whole (a scan without
  a division, `reassign=True`, a scope without a division) is a re-division of its
  division rows' entries, and a recording with no division row left leaves
  `continuous_groups` under the index lock before the index write
  (`Dataset._undivided_recordings`, `_withdraw_undivided`). After the write each
  division without a sequence label is labeled by its start on the store's local
  clock (`division_display_name`, `tests/core/pipeline/test_sequence_labels.py`).
- A scan and `write_media_index` (its directory, file-list and division scopes, and so
  `rearrange_media`) keep a row's `cm_per_pixel` by its row key, then by its
  file when every row of the file agrees, then by the divided recording and camera
  when every row of those agrees, and then by entry, camera and `video_uuid` when the
  rows that have a scale agree (`Dataset._keep_calibration`). `media_calibration`
  refuses two scales in one camera, and cameras that differ without `camera=`
  (`tests/core/media/test_media_calibration.py`).
- A scan reports what it drops as `ScanFinding`s (`scan_findings.py`): `scan_media`,
  `scan_tracks` and `scan_labels` return them, and `mosaic scan --json` and the MCP's
  `manage_dataset` print them (`tests/core/test_scan_findings.py`). A new place where a
  scan drops a file reports through a `FindingLog`, never a bare `print`. The CSV import
  of sequence tags reports each row that names no entry as `row_unmatched` with its
  `line`.
- A pattern that misses media videos reports `entry_pattern_missed`, or
  `entry_pattern_unmatched` alone when it misses all
  (`test_a_derived_row_that_the_pattern_misses`,
  `test_a_pattern_that_matches_nothing_changes_no_row`).
- A file that a declared `group_pattern` or `group_path_pattern` misses is not indexed.
  `group_for_path` (`core/pipeline/tracks_raw_index.py`) decides each file's group and
  returns `None` for a miss, and `_plan_raw_rows` skips it and reports one
  `group_pattern_missed` finding per source with a `count` and up to `MISSED_SAMPLE`
  paths. A pattern that misses every file reports `group_pattern_unmatched` or
  `group_path_pattern_unmatched` alone. A file's sequence comes from one
  `SequenceRule` (`sequence_rule`), the converter's stem rule or a
  `sequence_path_pattern` searched in the path below the source; a file it misses is
  reported as `sequence_path_pattern_missed` (or `..._unmatched`) and has no group, and
  a group pattern is judged over the files the sequence rule named. A source with
  `group_from`, or an indexer given `group_from_path`, misses nothing. A rescan drops
  the raw row of a file an earlier scan indexed with an empty group, and leaves its
  converted table.
- A tracks scan refuses two distinct files that name one entry, unless their format
  merges several files into one sequence (`RawEntryNamedTwice`, `entries_named_twice`,
  `format_merges_per_sequence`), because a conversion keeps one. `_scan_raw_sources`
  plans every selected source (`_plan_raw_rows`), checks the planned rows with the
  committed rows no plan replaces, and only then commits each pass. `_commit_raw_rows`
  checks again under the lock. A blank sequence, a promoted correction and a labels
  source are exempt (`tests/core/test_scan_sources.py`). A `sequence_path_pattern` is
  refused beside a merging format or `multi_sequences_per_file`, and a capture that
  names nothing is refused, before any write.
- `TrackConverter.companion_files(path)` lists the files beside a raw file that
  `convert` may read: existing, sorted, in its directory, never the file itself. It
  reads no file's content and takes no params, because a scan has none. `convert` reads
  beside its source only what it lists (`conformance.py` checks the list). A scan
  records each as a `{name, size_bytes, mtime_iso, md5}` record in the row's
  `companions` cell, compact JSON sorted by name, and `source_members_from_rows` adds
  each digest to the sequence's `tracks_raw` composition. A changed companion makes a
  conversion stale under its unchanged run id. A converter that lists none keeps its
  composition, and a cell that does not parse is refused under the lock before the
  write. `_prior_digests` reuses a companion's digest by its size and mtime, as a
  source's.
- `mosaic scan --checksum-workers` (`checksum_workers` of `scan_tracks`, `scan_labels`
  and the indexers) sets the threads that hash tracks and labels files and their
  companions, never media. It is a throughput setting: it enters no manifest field and
  no identifier, and the rows are the same for any count.
- `imported/` and `linked/` with the marker file are folders that an export added
  (`core/pipeline/reserved_folders.py`). A source declared above one neither walks nor
  claims it, so a scan and a removal keep its rows. `ReservedFolders` judges the names
  below the folder that is searched, so a source declared inside is scanned, and a
  listed file is taken wherever it is. A new walk of a source asks it, and a new claim
  over a directory is made with `_claim_below` or `_claims_below` (`dataset.py`), not
  `ScanClaim.over_directories`. An export adds the marker with `marker_member`
  (`core/project_file/places.py`, `tests/core/test_reserved_folders.py`). A source
  folder with no file is held in an export by `.mosaic-empty-folder`
  (`empty_folder_member`), which marks nothing. No tracks or labels scan takes a file
  of either name.
- A labels source with `series` goes to `Dataset.index_label_series` instead of
  `_plan_raw_rows`. Series rows are not pruned as unsourced.
- A media write raises `StoreGroupingError` (`core/pipeline/media_index.py`) for
  imgstores it cannot group: a synchronized set of two or more stores with divergent
  base names or a store without `camera_serial`, two recordings that derive one entry,
  and unsynchronized stores of distinct serials under one `MediaIndexScope`. Stores of
  one declared set pass the last two (`test_camera_sets.py`). A scope write also raises
  for a file without a camera that joins a store that outputs keep, and for a stated
  camera over a store that outputs keep (`test_scope_camera.py`). A scan checks the
  serial and entry rules after it restores assigned identity, against the kept rows of
  each entry it writes as well. `camera_serial` is a fact column outside
  every composition (`tests/core/media/test_index_media_imgstore.py`).

## Arenas

- `regions.py` declares the shapes (`circle`, `ring`, `rect`, `polygon`), the named
  `Roi` and the polygon's validity check, and imports pydantic, the standard library,
  `params` and `strict_model` only (`tests/meta/test_core_params_is_a_leaf.py`). It
  holds no numpy.
- `region_geometry.py` is the numpy half: signed distance, containment, placement
  against an arena's boundary, the center distance and the boundary estimate. It imports
  numpy, the standard library and `regions` only, and neither `arenas.py`, `regions.py`
  nor `agent/mcp/spec.py` imports it (`tests/meta/test_core_params_is_a_leaf.py`).
- `arenas.py` declares a layout and its lookup order, and imports pydantic,
  `entry`, `recording`, `regions` and `strict_model` only
  (`tests/meta/test_core_params_is_a_leaf.py`). An arena's `boundary` (a circle or a
  polygon, told apart by `kind`) and `rois` leave a dump when `None` or empty
  (`Field(exclude_if=...)`), so a layout without them keeps its digest and its file bytes
  (`tests/core/test_arenas.py`).
  `ArenaLayout.assignment_digest()` is the digest with every boundary and region of
  interest cleared. It equals `digest()` for a layout without them.
  `pipeline/arena_index.py` stores one JSON file per `(RecordingKey, camera)` and a row
  of `arenas/index.csv` with its digest. `Dataset.set_arena_layout` is
  `Dataset.set_arena_layouts` with one key. The batch checks every key, then commits
  every row in one write of the index, so a refused batch writes nothing. Each layout
  file is written after that, under the lock of the file, and only while the key's
  row still carries the layout's digest. Both refuse keys that name no recording.
  `arena_layout` and `arena_layouts` write nothing (`tests/core/test_arenas.py`).
- One lookup finds a layout in the index rows (`tests/core/pipeline/test_arena_index.py`).
  `read_arena_index_rows` reads the rows without opening a file, `entry_arena_row`
  finds the row that an entry's cameras look up (the order of `layout_lookup_order`,
  skipping a sequence-less key of a group that is not divided, refusing cameras whose
  rows differ in digest), and `read_arena_layout` reads that row's file against its
  digest. `Dataset.arena_layout` and `assign-arenas` read through them, so a caller
  parses only the files it needs, where `read_arena_layouts` parses every layout. The
  rows read as `IndexedLayout`, which checks no path, so a row's absolute path from
  another machine is resolved through `path_map` when its file is read.
  `arena_guard.entry_arena_count` counts an entry's arenas from the rows' `n_arenas`
  (`indexed_arena_rows`, through `cached_arena_lookup`), so a run of an `arena-blind`
  feature opens no layout file (`tests/core/pipeline/test_arena_guard.py`).
- `assign-arenas` (`tracking/ops/assign_arenas.py`) writes `arena` and per-arena ids.
  A layout's assignment digest is recorded in each row's composition and its run id,
  not in its variant id, so a boundary or a region of interest moves none of them
  (`tests/tracking/ops/test_assign_arenas.py`). An unreadable index or a key declared
  twice refuses the op. A layout file that is missing, unparsable or edited against its
  row fails the entries whose row names it, and a file no entry of the scope needs is
  not read.
- A feature that declares `arenas` in `consumed_roots` records the entry's layout digest
  as its `arenas` composition ([core.pipeline guide](pipeline/AGENTS.md#compositions)).

## The `group` column

- `group` is required and may be empty. It is a namespace in the entry key, or the name
  of a recording declared in `continuous_groups`. Analysis grouping lives in
  mosaic-api's tags, and an arbitrary subset is `Scope(entries=[...])` (`scope.py`),
  since `groups` and `sequences` combine as a cross product.
- `core/recording.py` is the one rule naming an entry's recording: its continuous group,
  else the entry. Code does not group by the raw `group` column to mean a recording,
  and only `manifest.py`, `recording.py`, the `Dataset` accessors and the echo of the
  declared list in `dataset_summary` read the declaration
  (`tests/core/test_recording.py`).
- A write refuses a new entry whose key equals another entry's, such as `("", "a__b")`
  beside `("a", "b")`, and an empty-group sequence named like a continuous group,
  through `Dataset.refuse_entry_key_collision` (`core/dataset.py`), which combines the
  key rule of `core/entry.py` with the name rule of `core/recording.py`. Rows already in
  an index keep resolving (`tests/core/test_entry_tokens.py`). A replacing media or
  tracks_raw write checks against the entries that survive it and those another index
  still names (`entries_kept_beside`), and a scan checks the entries left after assigned
  identity is restored (`tests/core/media/test_media_index_entry_names.py`).
- Only the sequences of a continuous group have neighbors for `overlap_frames`
  (`build_manifest` in `core/pipeline/manifest.py`), and only their frame extents are
  read, under the tracks variant that the inputs read. A sequence of the empty group or
  of an undeclared group reads only its own frames, and the run notes their count on
  stderr instead of refusing (`tests/core/pipeline/test_run_feature.py`).

## Track converters and schemas

- A `Dataset` method that tests or deletes a tracks table by path reads the row's
  `storage` first, and reads a table through its reference. The rules are in the
  [core.pipeline guide](pipeline/AGENTS.md#the-tracks-index).
- `TrackConverter.output_schema` is the one place a converter names its schema
  (`TrackingRoot.output_schema` for a tracker). Neither has a default: registering a
  converter that declares no schema, or one outside `TRACK_SCHEMAS`, raises, and a
  `TrackingRoot` requires the field. Bump `version` to change a declared schema.
- Installed schemas load from `mosaic.track_schemas` (`ensure_track_schemas_registered`,
  `core/schema.py`), before both converter loads and before the first lookup of a name
  that is not registered. A schema's module may add converters, which the load of
  their own group decides. `register_track_schema` refuses a different definition under
  a name that another module registered. Look a schema up with `get_track_schema`, and
  read a row's record with `recorded_schema` alone
  (`tests/core/track_library/test_installed_track_schemas.py`,
  `tests/core/pipeline/test_tracks_schema_readers.py`).
- A converter writes its schema's space, with `X`/`Y` at the body center: pixels for a
  tracker or a source recorded in them, meters in the world frame for a 3D one, which
  also writes `Z` and records the transform it applied in its params
  (`zebrafish_3d_workflow_csv`, `zebrafish_3d_workflow_h5`, `sdannce_mat`). A 3D
  converter takes `meters_per_unit` and `axes` through `track_library/world_frame.py`
  (`WorldAxes`, `to_world`, `animal_columns`, `stacked_table`). `animal_columns` takes
  `center_keypoints` for a center over the leading keypoints alone, as the HDF5's
  `arrays: both` needs. A centroid-only converter writes no
  `poseX*`/`poseY*` columns and does not copy `X`/`Y` into them. A source whose pixel
  factor is lost declares `mosaic_cm_v1`. TREx specifics are in the
  `track_library/trex.py` module docstring
  (`tests/core/track_library/test_trex_converter_units.py`).
- The installed converters load through `mosaic/entry_points.py`, after the built-ins. A
  refused entry point is recorded (`refused_track_converters`) and never raised from the
  load, and `get_track_converter` of its name raises the message. A built-in format has
  no `__` and an installed one has (`tests/meta/test_track_format_names.py`).
  `builtin_track_converters` is the set that the generated reference and the README
  counts read. `register_track_converter` refuses a format held by a class of another
  module or qualified name, and a class of the same module and name replaces it, so a
  notebook cell run again keeps working. An installed converter's variant is minted as a
  built-in's, and its distribution is recorded in the tracks index's
  `converter_distribution` and never hashed
  (`tests/core/track_library/test_installed_track_converters.py`).
- An installed label converter is named `<src_format>.<label_kind>`, and its format
  follows the track namespace rule. `builtin_label_converters` is the set that the
  generated reference reads. `register_label_converter` refuses a pair as
  `register_track_converter` refuses a format. A built-in of `data_named_kinds` answers
  the undeclared kinds of its format before any other class. The labels index records
  `converter_distribution`, never hashed
  (`tests/core/test_installed_label_converters.py`).
- A converter that keeps empty frames declares `keep_empty_frames: KeepEmptyFrames`
  (`track_converter.py`) and drops it at its default with
  `self.drop_at_default(super().identity_dump(), ("keep_empty_frames",))`, so an
  existing variant stays. A converter whose file records its frame count overrides
  `frames_read`, never the final `try_frames_read` that guards it. Every conversion
  records the count, and `backfill_frames_read` rereads it from the source.
- A converter reads HDF5 datasets through `checked_hdf5_datasets` (a lookup of named
  datasets, each checked and none read, within the array limit) and strings through
  `read_hdf5_strings`, both in `track_library/safe_load.py`, and imports h5py inside the
  function that opens the file (`sleap.py`, `zebrafish_3d_workflow.py`). A converter
  over a library reader, `sleap_io` for `sleap_slp` or `pynwb` for the NWB formats,
  first checks the file's members with the readers of `safe_load.py` and then lets the
  library read it (`check_nwb_members` in `nwb.py`), and a library error fails the entry
  with the file named.
- A converter loads a MAT-file only through `load_mat_variables` (or lists it with
  `mat_file_variables`) in `track_library/safe_load.py`, which refuses a v7.3 file and
  one past `MOSAIC_RAW_ARRAY_LIMIT_BYTES` first
  (`tests/meta/test_converters_do_not_unpickle.py`).
- A converter reads a CSV's header with `read_csv_header` and its cells with
  `read_numeric_csv` (`track_library/csv_columns.py`), which the 3D workflow CSV and
  `idtrackerai_csv` share.
- A file that records its own frame rate, or a JSON or MAT companion that does, passes
  it to `conversion_rate` as `explicit`, so it ranks after `fps` and before the media's
  rate. `idtracker.py` does so for `idtracker_matlab_mat`, `idtrackerai_csv` and
  `idtrackerai_h5`, whose `frames_per_second` is an attribute of the file.
- A converter does not compute a `DERIVED_COLUMNS` quantity. `mosaic_v1` forbids them,
  and `ensure_track_schema` raises `ForbiddenTrackColumnError` whatever `strict` says. A
  tracker that measures one declares a schema with `allows`, as `trex_v2` does.
- A converter carries the columns its source records, under the source's name or a
  declared rename, and computes none of them (`mosaic_v1`'s description). The Tracktor
  `carry` is the closed table `CARRIED_COLUMNS`. A carried length name joins
  `CARRIED_LENGTH_NAMES` in `core/length_columns.py`, the one classifier that the
  converters and `scale-to-cm` and `scale-to-bl` share, and moves both features'
  `version`. A rename that disagrees with the column's kind is refused, and so is a name
  in a point family (`KEYPOINT_PREFIXES` and `POINT_SET_PREFIXES` in
  `core/length_columns.py`) or one containing `#`
  (`tests/core/track_library/test_tracktor.py`).
- `TrackConverter.correction_format` is `None` when a correction of the format is
  promoted as the format. A name means `convert` cannot run without a companion that
  `companion_files` finds by the source's name, which a correction landed alone as
  `corrected.rev<N>` lacks, and `promote_correction` refuses the format and names that
  one (`format_correction_format`, `tests/core/pipeline/test_promotion.py`). The
  conformance check requires an override of `companion_files` and a registered format
  other than its own.
- `ensure_track_schema` raises `UnknownTrackSchemaError` for an unregistered name and
  accepts any unlisted column (`tests/core/track_library/test_track_schema.py`).
- `pose_axes` and `all_or_none` on a schema make `ensure_track_schema` raise
  `IncompleteTrackColumnsError` whatever `strict` says, for a keypoint missing an axis
  and for a partly present column group. An extension inherits `pose_axes` and may not
  change it, and its `all_or_none` groups add to its base's (`mosaic_world_v1`).
- A new schema joins a family through `extends`. `mosaic_cm_v1` shares
  `STANDARD_COLUMNS` instead, to stay out of the pixel family. `LEGACY_SCHEMA` is what a
  blank recorded schema means. That schema, `trex_v1` (centimeters, `X` at the head),
  stays registered so archived datasets keep resolving. Do not use it for new data.
- **A schema family declares its `space`**, `image_px`, `plane_cm` or `world_m`, and an
  extension inherits it and may not change it. `space` is optional, so a third-party
  root schema registers without one. `require_pixel_positions`
  (`core/pipeline/track_space.py`) is the rule for a step that reads pixel positions. The
  overlay, the crops, `assign-arenas` and `tracks_to_yolo_pose` refuse a `plane_cm` or a
  `world_m` table. A table of unknown space (no `space`, or a schema this process never
  registered) is read as pixels with a warning
  (`tests/behavior/visualization_library/test_crop_centroid_fallback.py`,
  `tests/tracking/ops/test_assign_arenas.py::TestTrackSpace`,
  `tests/tracking/pose_training/test_tracks_to_yolo_pose_space.py`). A step judges the
  table it was handed, from `ResolvedScope.tracks_schemas` or the variant the caller
  pinned. A blank schema is `LEGACY_SCHEMA`, so it is refused.
- A converter receives its entry through `EntryHints`, which is not a `Params` and is
  not hashed (`test_no_converter_can_hash_an_entry_name`). Its `fps` is the measured
  frame rate of the entry's media, `None` when unmeasured. A converter of a file that
  records no rate takes it through `conversion_rate`: `fps`, else `hints.fps`, else
  `fallback_fps`, which the dataset fills from `fps_default`, else a refusal
  (`TimedTrackConvertParams`, `tests/core/track_library/test_conversion_rate.py`).
  `convert_all_tracks` hands `hints.fps` only to such a converter, so a TRex import
  keeps TRex's timing.
  A converter of a file that records its own time (`tracktor`) reads it, takes no rate
  and writes no `fps` or `frame_rate` column
  (`tests/core/track_library/test_tracktor.py`).
- A synthetic file declares every generator parameter, and the converter's params
  declare the id policy alone (`relabel_after_gap`). The file's checksum then identifies
  the sequence, and `TrackConverter.tracklets(params)` answers from the params. Each
  dimension is a separate format, `synthetic` (`mosaic_v1`) and `synthetic_3d`
  (`mosaic_world_v1`), and each window schema is a separate format (`window_mosaic_v1`,
  `window_trex_v2`, `window_mosaic_cm_v1`, `window_mosaic_world_v1`), because a
  converter declares one `output_schema`. A window converter reads its source dataset
  inside `convert`, imports the dataset and the tracks index there, and writes nothing
  to it (`tests/core/track_library/test_synthetic_converter.py`,
  `tests/core/track_library/test_window_converter.py`).
- **`core/timebase.py` is the one reading of `time`.** `step_seconds` gives the seconds
  between rows, `uniform_grid_rate` a rate measured as the frame span over the time span
  with a warning on uneven steps, `row_seconds` the seconds each row stands for, per
  series, `frame_step` the frame gap of a decimated table, `last_frames_at_or_before`
  and `first_frames_at_or_after` the frame of an event second, as a floor and as a
  ceiling. A feature takes no frame rate of its own, and `resample-tracks` interpolates
  on `time`. It imports numpy and the standard-library `mosaic.runlog`, whose
  `time_irregular_sentence` is the one wording of the uneven-time warning
  (`tests/core/test_timebase.py`).
- **A `ClockedLabelConverter` maps event seconds through a `TrackClock`,** which
  `convert_all_labels` builds from each entry's tracks
  (`_EntryTracks` in `dataset.py`, which reads the tracks index and selects the
  variants once per conversion). An entry that used it is on the tracks table's axis
  and records `tracks_raw` beside `labels_raw`. The label variant id names the tracks
  variant the labels were placed on (`tracks_variant` in the hashed params,
  `clocked_label_identity_params`): the pinned `tracks_run_id`, else the variant the
  entries the labels name resolve to, else `None` for a dataset with no tracks. An
  index with one variant names it at once, and one with several converts the label
  files without a clock to find the entries they name. Named entries on different
  variants, or on none of several, raise `TracksPlacementRefused`. A named entry
  with no tracks in the variant gets no file: it is a failed entry (`entry_error`,
  `LabelConversionOutcome.failed_entries`, `partial` in the CLI), and
  `AllEntriesFailed` when every entry is lost. The planner gives a `convert-labels`
  step the variant of the one tracks step above it as its `tracks_run_id`, so the run
  uses it, or leaves the step unresolved
  (`tests/behavior/label_library/test_event_seconds_on_tracks.py`,
  `tests/core/pipeline/graph/test_pipeline_label_order.py`).
- A `segments_v1` label file contains the segment sidecar alone. `label-statistics`
  reads it, and every reader of a label file's frames refuses it through
  `refuse_segments_only` (`core/label_intervals.py`). A new reader calls it too
  (`tests/core/test_label_intervals.py`).
- A `multi_label_v1` file contains bouts and scored ranges and no `labels` key. A reader
  that selects a behavior reads it through `multi_label_rows` and the projection
  (`labels_for_rows`, `unpredicted_label_rows`, `core/pipeline/loading.py`). Every other
  reader of a label file's frames refuses it through `refuse_multi_label`
  (`core/multi_label.py`), right after it reads the file's format. A new reader calls it
  too (`tests/core/test_multi_label.py`).

## Parameter models

- `Params.identity_dump` drops `HASH_EXCLUDE` and `IDENTITY_TERM` fields at the top
  level only. `HASH_EXCLUDE` marks a setting that leaves the run's name alone.
  `IDENTITY_TERM` marks a field whose term the op's payload function adds back, as
  `frames_identity_payload` and `media_identity_terms` do. A payload function never
  reads a `HASH_EXCLUDE` field (`tests/meta/test_identity_terms.py`). A knob
  inside a nested config model is hashed. A top-level `NestedParams` value, such as a
  labels source, dumps through its own `identity_dump()`, one level deep. A field added
  to one leaves its unset value out of that dump, or every run id reading it moves.
  A field declares its prose with
  `Declared(...)` in its `Annotated`. A `Field(description=...)` overrides it, and
  `tests/meta/test_params_declaration.py` refuses one.
- A field's label is `Declared(..., descriptive_name="Maximum speed")`: two to five
  words in sentence case, at most 40 characters, without the unit or a closing period.
  A `Params` class lists up to five fields that a person sets first in
  `focus_parameters`, a `ClassVar` tuple in the order to show. The schema publishes
  them as `x-mosaic-descriptive-name` and `x-mosaic-focus-parameters`, and neither
  enters the run identity. Every declared field of the toolkit has a label. A
  definition's field may have none, and a client then shows the field's name. A field
  re-declared with a new `Declared` needs its label written again.
  `tests/meta/test_params_declaration.py` checks labels and lists against these
  rules.

## Parameter help cards

- A card is one YAML file in `help_cards/`, named `<topic>.yaml` with a dot in the
  topic, such as `wavelet.f_max.yaml`. The stem is the card's name, and the file
  sets no `name`. `applies_to` lists the parameters it covers, each in one card
  only. `help_cards/__init__.py` defines the keys, and
  `tests/core/test_help_cards.py` holds what the loader and the shipped cards
  must satisfy.
- `starting_point.basis` is `source`, which needs at least one source, or
  `starting_point`, a value that its `reason` and `how_to_check` support.
- A source states `citation`, `where` and exactly one of `doi`, `url` (`https`,
  public host) and `path` (in this repository, relative).
- A value that a recipe uses shows use, not suitability.
- A card has no field for a unit.

## Media I/O

- Read through `open_frame_reader` or `MultiVideoReader` (`media/video_io.py`). Every
  read names a `ReadTarget`, and `verified_read_facts` (`media/read_target.py`) checks
  injected facts against it. The raw `.h264` rule is in the `video_io` module docstring
  (`tests/core/media/test_media_probe_facade.py`).
- imgstore reads do not import the `imgstore` package, which only test fixtures use to
  write stores (`tests/core/media/test_imgstore_io.py`). A track table's `frame` is
  imgstore's contiguous `frame_index`.
- A store's facts are measured by `measure_store` (`media/imgstore_io.py`): the codec
  in the first chunk's header, or an image store's `format`, and the timing of the
  chunk indexes' frame times. Its row's size and mtime come from `store_stat`, never
  from the directory inode. `verified_read_facts` passes store facts for every target,
  and `NativeStore` gates each video chunk at `"raw"` as it opens it
  (`tests/core/media/test_store_read_gate.py`).
- `media/store_division.py` imports only standard-library leaves. Chunk ids alone
  decide a division's frames, and a store's clock only names it. A frozen division is
  reused or refused, and is not recomputed (`tests/core/media/test_store_division.py`).
- A divided store has one media row per division, sharing the store's `abs_path`.
  The seven trailing division cells (`DIVISION_COLUMNS`) are blank on an undivided
  row. A row is keyed by `media_row_key` (path and chunks): the scan dedupe,
  `_dedupe_scope_rows`, `_keep_assigned_identity`, `_keep_calibration`, the write
  path's prior rows and facts cache, and `MediaRows` key on it. A lookup of a row
  takes `ResolvedMedia.row_keys`. Sites that mean the file keep `abs_path`:
  `_row_claimed`, `reprobe-media` (one `probe_store` per store), prune, path
  rewriting and the summary's video counts (`tests/core/media/test_division_rows.py`).
- A division's `ResolvedMedia.time_offset` and `Dataset.division_facts` come from
  `_recording_divided`, which reads a recording's rows once. A converted table and a
  tool's table of a division are moved by its first frame and that offset. The offset
  continues an adjacent division before it at that row's rate and is taken from the
  store clock after a gap, a store boundary or a missing division
  (`tests/core/media/test_divided_store_end_to_end.py`).
- A reader of a division opens its path on `ResolvedMedia.windows`, and local
  frame `k` is store frame `chunk_first * chunksize + k`. A reader of an entry's
  clips takes `windows` as a required keyword. A window whose chunk is absent or
  unindexed is refused, and other windows read on
  (`tests/core/media/test_store_window_reads.py`).

## Cameras

- `_camera_geometry.py` contains arithmetic on arrays: distortion, limit radius, inverse,
  linear solve and Rodrigues' formula. `_calibration_files.py` reads an `anipose` or
  `esk` file into plain arrays per camera and does not build a `Camera`. `cameras.py`
  imports both, and `triangulation.py` imports `cameras.py` and `_camera_geometry.py`.
  `_calibration_dannce.py` imports `_calibration_files.py`. No module imports one named
  after it. `check_calibration` therefore solves with `linear_points` and not with
  `triangulate_points`.
- `_calibration_dannce.py` reads DANNCE `.mat` calibrations. No module imports it, and
  `read_calibration` refuses the format `dannce`, because the reader has read no real
  file (`tests/core/test_calibration_dannce.py`).
- Conventions are OpenCV's. The `cameras.py` docstring states them.
- Importing `cameras.py` or `triangulation.py` loads numpy and the standard library.
  It does not load pandas, h5py, scipy, cv2 or pydantic (`tests/core/test_cameras.py`,
  `tests/core/test_triangulation.py`). Importing `core.track_library` loads pandas and
  pydantic. The two modules that need it import it inside a function:
  `WorldTransform.from_axes`, and `_calibration_dannce.py` for `safe_load`. Annotations
  name pandas under `TYPE_CHECKING`.
- A strong distortion folds the image, and a second ray then projects to a pixel.
  `Camera.limit_radius` is where the radial distortion stops increasing. `project`
  gives NaN at and beyond it. `undistort` returns a ray only when it projects back
  within 1e-6 px, lies below the limit radius and has a positive Jacobian determinant.
  Keep all three: the determinant is positive again on the far side of the fold
  (`tests/core/test_undistortion.py`).
- A `triangulate_points` result is equal bit for bit in any order of rows and cameras
  and for any chunk size (`tests/core/test_triangulation_order.py`). Arithmetic per
  point, `project` and `undistort` included, is elementwise, without BLAS or LAPACK,
  whose rounding can depend on a row's place in a block. The Newton iteration takes a
  fixed number of steps, because a stop that depended on other points would change a
  point's last bits. A sum over cameras is an explicit loop in name order. A numpy
  reduction or `einsum` can add in another order.
- Storage is in `pipeline/camera_index.py`, the `cameras/` root for any kind of file
  (rows, file names, the write, the lookup), and `pipeline/calibration_index.py`, the
  kind `calibration` (JSON, digests, checks, reads). `calibration_index` imports
  `camera_index` and `cameras.py`. `camera_index` does not import `calibration_index`.
  `Dataset.set_calibration`, `calibration`, `calibrations` and the scan report go
  through them.
- A `cameras` root whose directory another root declares too is unusable
  (`roots_sharing_directory`, `pipeline/dataset_indexes.py`, which compares the
  directories as the file system resolves them). Every read and write of rows refuses
  with `CameraIndexError`, the scan report is empty, and `iter_dataset_indexes` leaves
  `index.csv` to the other root. A new pass over the indexes takes them from
  `iter_dataset_indexes`.
- A write checks everything, stages every file, commits all rows in one write of the
  index, then renames each file under its lock only while its row has the file's
  `file_digest`. A process killed between the commit and the last rename leaves rows
  that their files do not match. Each read refuses them, and the same write repairs
  them.
- A write reads the rows with `stored_camera_paths`, which a repeated key or a bad
  `width` or `height` does not stop. `read_camera_rows` refuses both and names the
  recording to set again. Every column of `CameraFileRow` is text, so a write keeps the
  cells of the rows that it does not replace.
- `digest` and `rig` round each number to 12 significant digits (`rounded_digest`).
  A value that should be 0 is not rounded. Two machines can therefore give one
  calibration two digests. `file_digest` is the SHA-256 of the file's bytes and stays
  out of run ids.
- Storage tests: `tests/core/pipeline/test_camera_index.py`,
  `tests/core/pipeline/test_calibration_index.py`,
  `tests/core/test_calibration_storage.py`,
  `tests/core/test_calibration_shared_root.py`, `tests/core/test_camera_names.py`,
  `tests/core/media/test_calibration_scan.py` and `tests/cli/test_cli_calibration.py`.
- Tests: `tests/core/test_cameras.py`, `test_undistortion.py`,
  `test_world_transform.py`, `test_triangulation.py`, `test_triangulation_order.py`,
  `test_calibration_files.py`, `test_calibration_check.py` and
  `test_calibration_dannce.py`, with rigs of invented numbers in
  `tests/helpers/cameras.py`.
