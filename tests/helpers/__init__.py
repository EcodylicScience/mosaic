"""Shared builders for the test suite.

**The only public path.** A test writes ``from tests.helpers import X`` and never
reaches into a submodule, so a helper can move between modules here without
touching a call site. Two spellings used to coexist -- ``from .conftest import``
and ``from tests.conftest import`` -- which read as "neither is the sanctioned
one"; this is the sanctioned one.

What lives where:

- ``annotations`` -- keypoint annotation sets in their saved shape, and the file
  a revision of one is claimed by.
- ``datasets`` -- the `Dataset` a test runs against.
- ``driver_leases``: the lease of a request's driver, live or stale.
- ``example_downloads``: a local server that answers as Hugging Face does for an
  example's repository, with scripted replies and a request log, and the small
  generated archives, ``SHA256SUMS`` body and catalog entry it serves.
- ``agents``: a stand-in for the detached driver that an MCP submission starts.
- ``arenas``: a count of the arenas index reads that a run makes, and a damaged
  arenas index.
- ``cleanup``: the policy a cleanup is planned under, the retired recipe's runs and
  retirement, the reasons a judging gave, and the observers of a judging and of a
  removal.
- ``catalogs``: the declaration catalogs a graph test validates or plans against,
  eight of the steps that read only results and so compute in every track space, and
  the registration of stand-in features for a block.
- ``cli`` -- a ``mosaic`` command run for its exit status or its ``--json``
  output.
- ``carried_lengths`` -- a tracks table that holds the lengths a converter carries
  from its source in pixels, the duration and the heading carried beside them, and
  the names of both.
- ``dropped_frames`` -- a tracks table that dropped frames, with individuals on an
  analytic trajectory, for the tests of the features that read ``time``.
- ``hidden_partner`` -- pair tables where one animal is hidden for a stretch, and the
  four pair features run on them.
- ``features`` -- the templates and per-sequence frames the global
  fit-then-apply features are tested on.
- ``latents`` names the frames at the centers of VAME's windows, and checks that
  a vame output table places a finite latent on each.
- ``column_contract`` checks a feature's output against the columns that
  validation predicts from its declaration, and a pair table's mirror rows.
- ``lmt`` writes Live Mouse Tracker databases, indexes them as a dataset's raw files,
  and writes the copies that a rebuild of them leaves.
- ``lmt_analysis`` commits a stand-in for the lmt-analysis checkout that the rebuild
  runner imports, names it in the environment, and runs git in a checkout.
- ``conversion_memory`` measures the growth of peak memory over one conversion in a
  fresh interpreter, under the machine's lock for large ones.
- ``kpms`` contains the params of a kpms feature on three named keypoints.
- ``labels`` writes converted label files of events, of segments only and of
  ``multi_label_v1`` bouts and scored ranges, and their index rows, and holds the
  label converters that the conversion tests register. It also writes raw predictions
  tables and scans them as a labels source.
- ``cgroup_cpus`` -- fake cgroup v2 and v1 trees that limit CPU time, a host with a given
  processor count and affinity, and a pod limited to a quota of CPUs.
- ``clocks`` -- a clock that reads one second every time, for a module's ``datetime``.
- ``dataset_locks`` -- the dataset lock held exclusive by another thread, as a running
  reconcile holds it.
- ``index_races`` -- a row that another writer puts in a media index inside the lock of
  a backing-up write.
- ``failures`` -- failure records written into a dataset, a quarantined entry of
  a step, and the per-fact and single files the store reads, written by hand.
- ``extracted_frames`` writes an entry camera of a frames run: its PNGs, its
  ``run_info.json`` records and its frames-index row, and reads back the files
  of a dataset's one frames row.
- ``frame_predictions`` writes an entry camera's predictions file of a
  predict-frames run and its index row.
- ``frame_selections`` writes an entry's ``selection.parquet`` of a select-frames
  run and its index row.
- ``linked``: a source dataset holding raw rows of every kind, one whose raw
  tracks are converted, one whose labels are converted, a copy of any of them
  that links it and adopts its raw rows, a copy whose link is offline, and a
  feature run recorded in a dataset.
- ``timed_conversion``: a dataset whose SLEAP files are timed at their media's
  rate, a re-probe of that media, and the own tracks row and tables of an entry.
- ``lightning_action`` stands in for the lightning-action package, with its data
  contract, and records what a feature hands it.
- ``stand_in_features`` -- features that do nothing but declare the source
  roots they consume, for the tests of what a source change reaches, one that
  fits, for the tests of the claim a fit holds, one that fits over its scope,
  for the tests of a fit whose entries change, one that fits a mean, for the
  tests of a fit that a linked dataset holds, a classifier that records the
  labels it reads, and one that reads sequence tags.
- ``summary_joins`` -- a step over two runs that both hold ``arena``, and its rows
  as a merge before the summary-key join recorded them, for the tests of what
  ``mosaic reconcile`` marks and the inventory notes, the feature identity scheme
  those tests run under, and a ``may_share_summary_key`` that answers no.
- ``tracks`` contains track tables, keypoint rows, tracks variants, and raw
  TREx, SLEAP, DeepLabCut, Tracktor, s-DANNCE and zebrafish 3D workflow exports,
  a synthetic track file and a dataset indexing several of them, a window file, a
  CalMS21 dataset and the patch that makes the CalMS21 converter fail one
  sequence, and an object member whose unpickling writes a marker file.
- ``trex``, ``sleap``, ``litpose`` and ``ultralytics`` contain recording
  stand-ins for the tools that those trackers run, installed over each tracker's
  seams, and ``inference`` the same for the environments of ``infer-pose`` and
  ``infer-points`` and for the ``predict-images`` call of a yolo-pose or POLO
  frame adapter. ``ultralytics`` also writes the marked PNGs of a
  ``predict-images`` request. ``sleap`` also stands in for the SLEAP
  environment's probe, for the input writer, ``sleap-nn predict`` and the
  readback of a SLEAP frame adapter, for ``sleap-nn export``, and for the labels
  writer of a sleap preparation. It also writes the readback ``.npz`` of tracked
  instances, the directory of a SLEAP export, and a
  stand-in ``sleap_io`` package that a snippet's source runs against.
  ``litpose`` also stands in for the Lightning Pose interpreter that runs the
  version probe and the prediction snippet of a Lightning Pose frame adapter.
- ``decode_probe`` contains a fake ``python`` for a tool environment, which stands
  in for the interpreter that runs the codec check's decode probe.
- ``runner_programs`` imports a runner program under its bare name for one test,
  writes fake runners that serve a test's handlers over the runner wire, and
  checks that a runner program answers ``Ready`` and ``shutdown``.
- ``gpu_cards`` stands in for ``nvidia-smi``, and keeps a test from leasing a
  real GPU card.
- ``index_locks`` probes from a child process whether an index's lock is held and
  writes the mountinfo line of an NFS mount or a CIFS share.
- ``dataset_writers`` sets up a dataset for each of its index writers: the call that
  writes, the index files it changes and a check of what they hold.
- ``index_rows`` replaces the rows of a raw-tracks index with a frame a test built.
- ``batch_attempts`` writes the attempts of a batch as a commit finds them (a rows
  file and a run-log, ended by the attempt itself, by a launcher or by nothing) and
  leaves the zero-filled gap of a network mount in one of their lines.
- ``commits`` runs the commit of a batch, over named attempts or over its tasks, on a
  stepped clock, kills it at one operation of its view, holds the claim on a batch's
  commit as another host's process, and writes a commit run-log event by event.
- ``entry_rows`` holds the row families of an index that names entries (by group and
  sequence, by camera too, and with a key-collision check) and the records that
  append, finish and drop them.
- ``attempt_runs`` holds the producers that a test runs in attempt mode and in shared
  mode, with the dataset each starts from, runs any producer in both modes and compares
  the datasets strictly, sets every variable of attempt mode, and makes a finished
  attempt read as one killed after rowing, its appends lost.
- ``claims`` lets another process of an execution id take a holder's claim, as a resumed
  attempt does, lists the entries an attempt ended ``held_by``, names the attempt that
  held them, finds an export's claim, holds a directory as this process, shows a timer
  renewing a silent holder's claim, makes reads of a claim file fail with ``EINVAL``,
  takes the pause out of a claim read's retries, names this process's pid namespace for
  every reader of a claim, lets a live process of another
  execution take a claim, and polls until a condition holds.
- ``rows_files`` puts a test in attempt mode, runs a conversion there, and reads back
  the records and the ``rowed`` marks that the attempt wrote.
- ``conversion_races`` runs a delete or another conversion at a named point of a
  conversion's commit, and lists the staged files of a dataset.
- ``staged_tracks`` stages a track table beside its final name, with the draft of the
  row that publishes it.
- ``encoders`` lists the encoders that a test says the ffmpeg build has.
- ``overlapping_runs`` holds the first of two runs over one entry at a seam in its
  write while the second starts, and reports how each ended.
- ``processes`` contains a child program that appends to a file, a sleeper
  command, checks of whether a process stopped writing to it or exited, a kill of
  the listed processes still running, the line children of a test, a cancel fired
  once a condition is true, the timeout on every wait for a child, a command run
  under it, a child run with its output in files, a child whose process pool loses
  a worker and the calls of that pool, a line read from a child under it, a child
  whose process group is signalled once a condition is true, whether a process is
  running, and a count of the walks of the process tree.
- ``mat_files`` writes the MAT-files that ``savemat`` cannot: a MATLAB v7.3 file, a
  compressed one whose dimensions element declares far more bytes than the file
  holds, and any v5 file from its elements. It builds the elements (headers, tags,
  matrices, a struct without fields) and names the data types and classes they use.
- ``slp_labels`` writes a SLEAP labels file with ``sleap_io``, from the instances
  of each labeled frame and the events of the file, and a package (``.pkg.slp``) that
  embeds the frames of each video in a stored image format.
- ``nwb`` writes NWB files with ``pynwb`` and ``ndx-pose`` from the containers and
  series a test lists, changes a written file into one the readers refuse, and finds
  a file of the DANDI sets or skips the test.
- ``media`` -- media files, media-index rows, transcode derivatives.
- ``variants`` contains media variant files, their index rows and recorded
  recipes, and a count of the index reads that a variant's consumers make.
- ``identity`` -- the digest a feature run is named by, from its parameters.
- ``ops`` -- the smallest params dict that validates for each registered op,
  the payloads that reach each op's validators, a params model narrowed the way
  a consumer narrows it, and the fields a consumer owns for an op kind.
- ``runlog`` -- an attempt's recorded run-log events.
- ``modes`` -- the serial, thread and process modes a run computes its entries in,
  the ``run_feature`` arguments that ask for one, and the check that an attempt's
  entries ran in it.
- ``progress`` keeps the phase messages an op reports.
- ``entry_outcomes`` -- an entry task's outcome as a report or a raised error, and
  the output a worker wrote for a task.
- ``entry_points`` -- the installed entry points a test declares in this process,
  entry points that count their loads, fail them or belong to a distribution, the
  installed track converters of one test with the plugin module that an entry point
  names, and a child process that sees an installed distribution declaring some.
- ``entry_writes`` -- the write of an entry task, wrapped to fault it or hold it.
- ``shared_fs``: a simulated shared mount whose hosts lag behind one another, list
  late, read holes and missing or empty files, report ``EEXIST`` for a link that
  succeeded and stall from a seed, and a clock that only a sleep moves.
- ``shards`` -- the ``--shard=K/N`` option, the shard a node id belongs to, and the
  selection of one shard's tests.
- ``scope`` -- a resolved scope over named entries, for the ops and drivers
  that take their coverage as an argument.
- ``environment`` -- what the surrounding machine provides: the ffmpeg
  toolchain, the variables and ``$PATH`` an external tool is located through,
  the modules each CI job must install, and which files under the
  package root a structural walk should skip -- installed third-party code, and
  mosaic's code that runs in an environment built for an external tool. It
  also names the tools that run in those environments, and the libraries,
  programs and environments of each.
- ``mock_dataset`` -- the duck-typed stand-in, for the pipeline tests that want
  no real roots.
- ``fit_memory`` -- what a sequence classifier's fit has built when it starts to
  train, with the estimate for it, and checks that its preflight refuses where the
  estimate does not fit, before the fit keeps a run when the provenance counts the
  labeled rows (``labeled_rows``).
- ``multi_head`` -- four entries of two categories with two mice each, their pair
  rows and individual rows, and their ``multi_label_v1`` labels, for the tests of the
  multi-head classifier.
- ``declared_joins`` -- stub features that write one row per ``(frame, id)`` or per
  ``(id, bin)`` and leave out the frames or bins a param names, the ``as-input``
  consumer of their runs, and the table a run wrote for one entry, for the tests of a
  declared merge and of the rows and entries a merge leaves out.
- ``divided_recordings`` -- a recording cut into members on one frame axis, with
  breaks, and a stand-in upstream run over it that was asked for a subset or for a
  member it does not hold, for the tests of a run that reads its series across a
  recording.
- ``series_features`` -- stub features that read their series across a recording,
  one by a width and one until a break, and write what their window held.
- ``joined_summaries`` -- the recipe of two binned summaries of the tracks and the
  steps that read both, for the tests of a declared merge in a recipe.
- ``pair_inputs`` -- the stub features that write the pair rows and the individual
  rows of one entry, the ``as-input`` consumer that writes what they merge to, the
  consumer that filters its pair rows and the one that also accepts overlap and
  counts the table it receives, and the checks that runs of them share: a lost
  entry without pair rows, a corrupt input, and a run that ends without an
  ``entry_error``.
- ``spies`` -- a function with its own signature that calls a watcher first,
  one that hands its call to an interceptor, a module function that records the
  paths it receives, and a property that records its reads, for the tests that
  count what a run calls, and a process high-water mark that rises once a
  feature has applied.
- ``source_race`` -- writes another table over a source table as a chained op
  first reads it, for the tests that the op digests and reads one file.
- ``source_scan`` -- reads a module's source as a tree, for the tests that
  assert what a code path reads, calls and imports.
- ``pyproject_requirements``: the requirements a ``pyproject.toml`` declares,
  the distributions they name, and what an extra installs through its
  self-references.
- ``params_models`` -- every shipped ``Params`` model, found by walking the subclasses
  of ``Params`` once their modules are imported.
- ``paths`` -- the repository, the source package, the ``tests`` directory and
  the golden-file directory, which a test names from here rather than from its
  own location. It also names the programs of the external tools, relative to
  the package root.
- ``path_map``: the stats that resolving a path makes, recorded, and the one-pair path
  map that reads a site's storage at a mount.
- ``fresh_interpreter``: a program run in a fresh interpreter, and the modules
  that a statement loads there.
- ``golden`` -- reading and rewriting the golden files under ``tests/data/``.
- ``recipes``: the recipes a graph test validates, plans or runs.
- ``state_writes``: the files a feature's ``save_state`` publishes and their order,
  and whether ``load_state`` finds a state after each publish fails.
- ``model_state``: the k-means chain that fits ``global-kmeans`` and applies it
  through ``model``, a refit of it over moved tracks, an entry converted again from
  changed sources, the reasons a run printed for the entries it did not serve, a column
  of a run's index rows, the fit-state digest each row of an apply records, the entries
  a plan reports as drifted, a templates recipe and a notebook pipeline of it, and a
  dataset whose templates fit is due a refit.
- ``feature_definitions``: the sources of feature definitions, a dataset with
  tracks that defines them, the definition that writes a run table, an instance of
  the applying definition for a ``model`` mapping, and the distance from the origin of
  each row of an entry's tracks.
- ``trees``: snapshots and file digests of a directory tree, and the assertion
  that a call left one unchanged.
- ``run_summaries``: a feature whose output for each entry is the table a test
  passes for it, a run of it, a run beside entries added after it, and a rewrite of
  a run's feature index.
- ``aggregates``: a run of an aggregate over two entries of labeled tracks, one
  whose label varies inside every group, with what it wrote and lost, and the
  rows of one individual at a steady step, the error text that a missing ``time``
  gives ``duration`` and ``share``, and the values of an ROI column.
- ``behavior_events``: a small scoring as an event set, its ethogram of the three
  scopes and a point category, its links in two tracks variants, in the canonical
  order a ``behavior`` revision saves, its write into a dataset as a revision, and
  one entry of a revision, built from individuals and events, as a reader opens it.
- ``tag_tables``: a table of sequence tags in the shape the ``tags`` series saves,
  and its write into a dataset, the index row of a second origin's copy of it, and a
  revision that another origin saved.

Fixtures stay in ``tests/conftest.py``, because pytest collects them only from
there. Their bodies delegate here, so the logic has one home either way.
"""

from __future__ import annotations

from tests.helpers.agents import RecordingStarter
from tests.helpers.arenas import Counted, refuse_index
from tests.helpers.attempt_runs import (
    ATTEMPT_MODE_VARIABLES,
    PRODUCERS,
    KilledRun,
    Producer,
    assert_attempt_matches_shared,
    assert_same_indexes,
    assert_same_outputs,
    dataset_indexes,
    dataset_outputs,
    kill_after_rowing,
    run_killed_after_rowing,
    set_attempt_mode_variables,
)
from tests.helpers.annotations import (
    KEYPOINTS_PAYLOAD,
    MOUSE,
    pose_frame,
    pose_object,
    pose_set,
    revision_file,
)
from tests.helpers.behavior_events import (
    BEHAVIOR_ETHOGRAM,
    CHASE,
    FIRST_VARIANT,
    FLINCH,
    FOLLOW,
    GROOM,
    HUDDLE,
    NUDGE,
    REST,
    REVISION_ENTRY,
    REVISION_ETHOGRAM,
    SECOND_VARIANT,
    SNIFF,
    event_set,
    linked_individual,
    revision_source,
    scored_event,
    write_converted,
    with_edited_modifier,
    write_revision,
)
from tests.helpers.catalogs import (
    RESULT_READING_FEATURES,
    catalog_without_contract,
    registered_features,
)
from tests.helpers.cgroup_cpus import (
    PERIOD as CGROUP_PERIOD,
    limit_cpus_to_quota,
    show_processors,
    write_proc_self_cgroup,
    write_v1_cfs,
    write_v2_cpu_max,
)
from tests.helpers.clocks import NoonClock
from tests.helpers.dataset_locks import reconcile_holds_the_dataset_lock
from tests.helpers.index_races import row_lands_inside_the_lock
from tests.helpers.cleanup import (
    HEADING_STORAGE,
    LOOSE,
    OTHER_VARIANT,
    SPEED_STORAGE,
    OldRuns,
    act_after_judging,
    end_attempt,
    kept_reasons,
    managed_dataset,
    observe_removals,
    planned_run_ids,
    reasons_by_run,
    runs_by_id,
)
from tests.helpers.conversion_memory import (
    conversion_growth,
    one_large_child,
)
from tests.helpers.column_contract import assert_writes_declared_columns, mirrored_rows
from tests.helpers.cli import failed_entries, invoke_json, invoke_ok
from tests.helpers.datasets import (
    copy_dataset,
    make_dataset,
    tracks_index_rows,
    tree_bytes,
)
from tests.helpers.feature_definitions import (
    APPLYING_NAME,
    APPLYING_SECOND_SOURCE,
    APPLYING_SOURCE,
    APPLYING_STORAGE,
    CANARY_NAME,
    CANARY_PREFIX,
    CANARY_SOURCE,
    CANARY_VARIABLE,
    GLOBAL_NAME,
    GLOBAL_SOURCE,
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    MISREADING_NAME,
    MISREADING_SOURCE,
    NARROWING_NAME,
    NARROWING_SOURCE,
    PARALLEL_APPLYING_NAME,
    PARALLEL_APPLYING_SOURCE,
    POSE_NAME,
    POSE_SOURCE,
    TABLED_NAME,
    TABLED_SOURCE,
    TABLED_STORAGE,
    TABLED_TABLE,
    applying_instance,
    built_by_class,
    defined_dataset,
    definitions_forgotten,
    distances_from_origin,
    fit_over,
    fit_result,
    forget_imported_definitions,
    imported_definitions,
    noting_definition_loads,
    plan_refused,
)
from tests.helpers.declared_joins import (
    BinnedRows,
    KeyedRows,
    binned_run,
    declared_join_dataset,
    echo_of,
    entry_table,
    keyed_run,
)
from tests.helpers.joined_summaries import KEEP_AND_DROP, joined_summaries
from tests.helpers.decode_probe import FakeToolPython, install_fake_tool_python
from tests.helpers.example_downloads import (
    REVISION,
    ExampleFixture,
    ExampleServer,
    GeneratedArchive,
    RecordedRequest,
    Reply,
    archive_path,
    cdn_path,
    checksums_path,
    device_member,
    example_fixture,
    hardlink_member,
    serve_example,
    serve_example_server,
    sums_text,
    symlink_member,
    tar_gz,
    tar_gz_with,
)
from tests.helpers.failures import (
    quarantine_entry,
    write_failure_fact,
    write_legacy_exclusions,
    write_legacy_failure,
)
from tests.helpers.extracted_frames import (
    extract_entry_camera,
    record_frames_row,
    sole_frames_row_files,
    write_frames_run,
)
from tests.helpers.carried_lengths import (
    CARRIED_LENGTH_COLUMNS,
    CARRIED_UNSCALED_COLUMNS,
    carried_length_table,
)
from tests.helpers.divided_recordings import (
    RECORDING_GROUP,
    UPSTREAM_FEATURE,
    UPSTREAM_RUN,
    DividedRecording,
    add_member,
    blank_signal,
    divided_recording,
    doubled_signal,
    drop_individual_rows,
    fill_break,
    join_stores,
    record_compositions,
    recompose,
    store_by_individual,
    upstream_file,
    write_signal_tracks,
    write_upstream,
)
from tests.helpers.dropped_frames import (
    ANGULAR_VELOCITY,
    GAP_SECONDS,
    SPEED,
    STEP_SECONDS,
    VELOCITY,
    dropped_frame_times,
    dropped_frame_tracks,
    mean_rate,
)
from tests.helpers.encoders import encoders_listed
from tests.helpers.entry_outcomes import report_of, written_by_worker
from tests.helpers.progress import PhaseLines
from tests.helpers.entry_points import (
    AcmeEntryPoint,
    CountingEntryPoint,
    FailingEntryPoint,
    install_entry_points,
    installed_track_converters,
    plugin_module,
    run_with_distribution,
)
from tests.helpers.entry_writes import WriteOutput, wrapped_write
from tests.helpers.environment import (
    CI_FERAL_MODULES,
    CI_LIGHTNING_ACTION_MODULES,
    CI_IDENTITY_MODULES,
    CI_MCP_MODULES,
    CI_NWB_MODULES,
    CI_REQUIRED_MODULES,
    CI_SLEAP_IO_MODULES,
    FAKE_CONDA,
    FFMPEG_TOOLCHAIN,
    KPMS_TOOL,
    LMT_ANALYSIS_TOOL,
    SEPARATED_TOOLS,
    ULTRALYTICS_TOOL,
    VAME_TOOL,
    CiJob,
    EnvironmentMarker,
    SeparatedEnvironment,
    SeparatedTool,
    assert_no_literal_tilde,
    fake_path_lookup,
    hide_package,
    is_third_party_source,
    isolate_tool_location,
    missing_ffmpeg_tools,
    require_ffmpeg,
    runs_in_an_external_environment,
    sandbox_home,
)
from tests.helpers.features import (
    make_pair_df,
    make_sequence_df,
    make_templates,
    write_templates,
)
from tests.helpers.frame_predictions import (
    entry_predictions,
    record_entry_predictions,
    record_score_run,
)
from tests.helpers.frame_selections import entry_selection, record_entry_selection
from tests.helpers.kpms import kpms_params
from tests.helpers.latents import assert_latents_at_centers, window_centers
from tests.helpers.lmt_analysis import (
    InstalledLmtAnalysis,
    LmtAnalysisInstaller,
    fail_lmt_rebuilds,
    git_in_checkout,
    lmt_analysis_installer,
    write_fake_lmt_analysis,
)
from tests.helpers.lmt import (
    DEFAULT_ANIMAL_COLUMNS,
    LMT_REBUILD_COMMIT,
    LMT_REBUILD_RUN_ID,
    NINE_ANIMAL_COLUMNS,
    REBUILD_SPOILS,
    LmtAnimal,
    LmtDetection,
    LmtEvent,
    LmtFrame,
    LmtLog,
    LmtRecording,
    RebuildSpoil,
    alter_lmt_sqlite,
    default_lmt_recording,
    lmt_dataset,
    lmt_detection_grid,
    lmt_source_state,
    place_rebuilt_copy,
    rebuilt_lmt_dataset,
    spoil_rebuilt_copy,
    write_lmt_sqlite,
)
from tests.helpers.fit_memory import (
    Build,
    assert_preflight_counts_the_estimate,
    assert_preflight_precedes_the_runs,
    builds_before_training,
)
from tests.helpers.fresh_interpreter import modules_loaded_by, run_fresh
from tests.helpers.golden import (
    UPDATE_GOLDEN_ENV,
    frame_record,
    golden_path,
    read_golden,
    read_string_golden,
    regenerate_command,
    updating_golden,
    write_golden,
)
from tests.helpers.media import (
    DIVISION_CREATED_UTC,
    EVEN_STORE_TIMING,
    MOTIF_SYNC_UUID,
    MakeStore,
    MediaClip,
    add_media_sequence,
    add_transcode_derivative,
    clean_facts_cells,
    clip_facts,
    dot_image,
    entry_clips,
    export_entry_store,
    index_media_sequence,
    index_session,
    nameless_store_dataset,
    paint_frame_code,
    point_at_a_store,
    printed_command_words,
    printed_scope_files,
    project_media_compositions,
    read_frame_code,
    store_dataset,
    stub_join,
    stub_media_dataset,
    video_store_maker,
    write_division_rows,
    write_h264_mp4,
    write_media_index,
    write_mpeg4_mp4,
    write_painted_entry,
    write_painted_recording,
)
from tests.helpers.driver_leases import write_driver_lease
from tests.helpers.guide_recipes import (
    GUIDE_CLASSES,
    GUIDE_PAGES,
    guide_blocks,
    guide_commands,
    guide_dataset,
    guide_recipe,
    run_ids,
    step_scopes,
    step_states,
    with_params,
)
from tests.helpers.hidden_partner import (
    APPLY_PAIR_FEATURE,
    HIDDEN_COUNT,
    HIDDEN_RANGE,
    NAN_RANGE,
    PAIR_FRAME_RATE,
    TRACK_FRAMES,
    apply_pair_feature,
    fitted_pca,
    hidden_partner_tracks,
    untracked_animal_tracks,
)
from tests.helpers.mat_files import (
    MAT_COMPLEX_FLAG,
    MAT_HEADER_BYTES,
    MI_COMPRESSED,
    MI_DOUBLE,
    MI_INT8,
    MI_INT32,
    MI_MATRIX,
    MI_UINT8,
    MI_UINT32,
    MI_UTF8,
    MX_CELL,
    MX_CHAR,
    MX_DOUBLE,
    MX_STRUCT,
    mat_compressed_element,
    mat_element,
    mat_header,
    mat_matrix,
    mat_scalar,
    mat_small_element,
    mat_zero_field_struct,
    write_mat_elements,
    write_mat_with_oversized_dimensions,
    write_v73_mat,
)
from tests.helpers.mock_dataset import MockDataset
from tests.helpers.multi_head import (
    MULTI_HEAD_ENTRIES,
    MULTI_HEAD_FEATURES,
    MULTI_HEAD_FRAMES,
    MULTI_HEAD_NAMES,
    MultiHeadEntry,
    add_multi_head_labels,
    multi_head_intervals,
    multi_head_table,
)
from tests.helpers.processes import (
    CHILD_TIMEOUT_SECONDS,
    CLOCK_TICK_SECONDS,
    EXIT_AFTER_MARK_SECONDS,
    SLEEPER_COMMAND,
    LineChildren,
    PoolCallEnd,
    SignalledGroup,
    appender_program,
    assert_marked_child_ends,
    assert_process_exited,
    assert_stopped_writing,
    cancel_when,
    count_process_tree_walks,
    exited_pid,
    kill_marked,
    kill_running,
    listed_pids,
    pool_call,
    process_alive,
    read_line,
    run_child,
    run_child_to_files,
    signal_group_when,
    wait_for,
)
from tests.helpers.recipes import (
    CHAIN_RECIPE,
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    GUPPIES_RECIPE,
    RECIPE_SAVED_BY_0_17,
    SPEED_OF_CONVERTED_STEP,
    SPEED_RECIPE,
    WORKED_RECIPE,
    chain_recipe,
    chain_with_sibling_recipe,
    classifier_recipe,
    converting_recipe,
    guppies_recipe,
    named_recipe,
    recipe_saved_by_0_17,
    request_of_invalid_recipe,
    run_id_of,
    run_speed,
    sidecar_recipe,
    scored_classifier_recipe,
    scored_study,
    speed_heading_recipe,
    speed_recipe,
    speed_recipe_stepping,
    verify_saves_without,
)
from tests.helpers.model_state import (
    FITTED_AGAIN,
    KMEANS,
    KMeansChain,
    KMeansFit,
    TEMPLATES_RECIPE,
    drifted,
    drifted_templates,
    index_cells,
    kmeans_apply,
    kmeans_apply_feature,
    kmeans_fit,
    kmeans_fit_and_apply,
    model_cells,
    move_tracks,
    reconvert_entry,
    refit_kmeans,
    refusals,
    run_step,
    templates_pipeline,
    templates_recipe,
)
from tests.helpers.models import (
    PREDICTED_FRAMES_RUN_ID,
    model_op_params,
    register_sleap_model,
    register_trained_model,
    register_training_run,
    rewrite_as_older_prepared_index,
    training_record,
)
from tests.helpers.ops import (
    CONSUMER_OWNED,
    minimal_op_params,
    narrowed_params,
    rule_reaching_op_params,
)
from tests.helpers.params_models import params_models
from tests.helpers.paths import (
    GOLDEN_DIR,
    KPMS_PROTOCOL,
    KPMS_SERVER,
    LMT_REBUILD_RUNNER,
    REPO_ROOT,
    SOURCE_ROOT,
    TESTS_ROOT,
    ULTRALYTICS_PROTOCOL,
    VAME_PROTOCOL,
    VAME_RUNNER,
)
from tests.helpers.path_map import count_stats, map_prefix
from tests.helpers.modes import RunMode, RunModeKwargs, assert_ran_in_mode, run_modes
from tests.helpers.batch_attempts import (
    LONG_AGO,
    Ending,
    WrittenAttempt,
    WrittenProcess,
    started_line,
    write_attempt,
    write_process,
    write_run_log,
    zero_fill_line,
)
from tests.helpers.commits import (
    BATCH,
    Ran,
    commit,
    commit_expecting,
    execution_id,
    hold_commit_claim,
    kill_at,
    write_commit_log,
)
from tests.helpers.entry_rows import (
    CAMERA_INDEX,
    CHECKED_INDEX,
    ENTRY_FAMILY,
    ENTRY_INDEX,
    FINISHED_AT,
    CameraRow,
    CheckedRow,
    EntryRow,
    camera_append,
    checked_append,
    entry_append,
    entry_drop,
    entry_finish,
)
from tests.helpers.conversion_races import (
    before_the_move,
    before_the_tracks_write,
    drop_beside_an_attempt,
    staged_files,
)
from tests.helpers.claims import (
    UNREAD_CLAIM,
    attempt_execution_id,
    ended_entries,
    ended_held,
    export_claim,
    failing_claim_reads,
    held_by_this_process,
    holder_on_disk,
    in_pid_namespace,
    live_taker_of,
    renewed_while_silent,
    taken_by_a_live_process,
    taken_by_another_process,
    taker_of,
    unwaited_claim_reads,
)
from tests.helpers.rows_files import (
    attempt_ids,
    enter_attempt_mode,
    queued_conversion,
    read_mounts_as_local,
    recorded_mutations,
    rowed_entries,
)
from tests.helpers.staged_tracks import STAGED_VARIANT, staged_track_table
from tests.helpers.runlog import (
    all_logged_events,
    entry_error_lines,
    latest_events,
    latest_snapshot,
    logged_events,
    leave_unfinished_without_rows,
    record_ended_attempt,
    record_open_attempt,
    write_reader_params,
)
from tests.helpers.results import (
    drifted_sequences,
    fit_drift_of,
    fit_parts,
    model_reference,
    neighbor_cells,
    output_mtimes,
    result_outputs,
    result_run_root,
)
from tests.helpers.runner_programs import (
    FAKE_HANDLERS,
    RUNNER_LINE_SECONDS,
    EventRecorder,
    RunnerJournal,
    assert_ready_then_shutdown,
    import_runner_program,
    journal_source,
    write_fake_runner,
)
from tests.helpers.run_summaries import (
    LabeledFeature,
    grown_run,
    labeled_run,
    rewrite_index,
)
from tests.helpers.aggregates import (
    MIXED,
    ROI_VALUES,
    STEADY,
    TIME_SENTENCE,
    LabeledTracksRun,
    constant_time_in_mixed,
    record_applied_sequences,
    run_over_edited_tracks,
    run_over_labeled_tracks,
    stepped_individual,
    without_time,
    without_time_in_mixed,
)
from tests.helpers.series_features import UntilBreakReader, WidthReader, run_states
from tests.helpers.pair_inputs import (
    EMPTY_SEQUENCE,
    NO_INDIVIDUAL_ROWS,
    AllIndividualRowsFeature,
    EchoFeature,
    FilteredEcho,
    FilteredEchoWithOverlap,
    IndividualRowsFeature,
    ROWS,
    Pair,
    PairRowsFeature,
    TracksFeature,
    add_pair_tracks,
    assert_ended_without_an_entry_error,
    assert_lost_the_entry_without_individual_rows,
    assert_lost_the_entry_without_pair_rows,
    corrupt_output,
    individual_rows_beside_empty,
    neighbor_pairs,
    ordered_pairs,
    pair_run_results,
    run_in_mode,
)
from tests.helpers.generations import (
    ASKED_RULES,
    INDEX_NAME,
    WRITER,
    Appending,
    KeyRow,
    Killed,
    accepted_rows,
    age_records,
    asked_bytes,
    commit_over,
    foreign_write,
    frame_of,
    index_text,
    key_append,
    key_row_frame,
    link_record,
    params_record,
    record_numbers,
    records_of,
    replace_file,
    rows_build,
    track_index,
    wall_clock_of,
    write_rows_file,
)
from tests.helpers.scope import resolved_scope, scope_over
from tests.helpers.shared_fs import (
    UNPARSABLE_READ,
    HostFaults,
    HostView,
    ReadOutcome,
    RecordingView,
    SimulatedShare,
    SteppedClock,
)
from tests.helpers.shards import (
    Shard,
    add_shard_option,
    keep_shard,
    parse_shard,
    shard_of,
)
from tests.helpers.spies import (
    around,
    count_property_reads,
    observed,
    raise_high_water_mark_once_applied,
    record_path_calls,
)
from tests.helpers.pyproject_requirements import (
    SELF_REFERENCE,
    distribution_names,
    project_requirements,
    requirements_reaching,
    self_referenced_extras,
)
from tests.helpers.source_race import replace_before_first_read
from tests.helpers.source_scan import (
    ImportedName,
    ReachedImport,
    imports_in,
    imports_of,
    computed_dynamic_imports,
    imports_reaching,
    names_called_by,
    package_of,
    source_tree,
)
from tests.helpers.documents import dotted_values
from tests.helpers.labels import (
    CALMS21_NAMES,
    LABELS_VARIANT,
    LISTED_FRAMES,
    PREDICTIONS_VARIANT,
    Event,
    Interval,
    ListedEntries,
    ListedEntriesParams,
    SecondsEntries,
    SharedKeyRefusingEntries,
    TracksAxisEntries,
    add_alternating_labels,
    add_labels,
    add_multi_label_labels,
    add_predictions,
    add_segments_only_labels,
    labels_source_of,
    labels_terms_of,
    multi_label_payload,
    scan_predictions_tables,
    write_lineage_run,
    write_tuned_run,
    write_listed_entries,
    write_multi_label_labels,
    write_predictions,
    write_segments_only_labels,
    write_sparse_labels,
)
from tests.helpers.linked import (
    CONVERTED_ENTRIES,
    SOURCE_ENTRIES,
    SUPERSEDED_RECIPE,
    add_feature_run,
    converted_source,
    copy_of,
    feature_edge,
    labelled_source,
    link_forms,
    portable_columns,
    raw_source,
    record_consumption,
    replace_with_impostor,
    take_link_offline,
    tracks_edge,
    write_run_params,
)
from tests.helpers.timed_conversion import (
    TIMED_FRAMES,
    TIMED_RATE,
    entry_media,
    reprobe_media,
    table_stamps,
    timed_dataset,
    tracks_row,
)
from tests.helpers.lightning_action import (
    LA_CLASS_NAMES,
    LA_CLASSES,
    LA_PAD,
    LA_WINDOW,
    LightningActionRecorder,
    StudyEntry,
    TemplatesStudy,
    fit_lightning_action,
    install_lightning_action_stub,
    lightning_action_params,
    stub_probabilities,
    write_templates_study,
)
from tests.helpers.stand_in_features import (
    AlwaysFailsItsBuild,
    ArenaDeclarer,
    AsInputFeature,
    CenteringFeature,
    CountsItsBuilds,
    CropLike,
    FailsItsFirstBuild,
    FeatureInputReader,
    FitControl,
    FittingFeature,
    FittingRevisionReader,
    HOLD_DIRECTORY_VARIABLE,
    HoldsBC,
    HoldsUntilReleased,
    LABELS_CLASSIFIER_STEP,
    LabelsClassifier,
    LossyFeature,
    MediaDeclarer,
    PairClusterFeature,
    ParallelFeature,
    PlainFeature,
    RaisingSidecarFeature,
    ScopedFeature,
    ScopedFittingFeature,
    SidecarFeature,
    TagReader,
    labels_classifier_registered,
)
from tests.helpers.summary_joins import (
    JOIN_STEPS,
    JoinAlpha,
    JoinBeta,
    JoinConsumer,
    JoinDownstream,
    no_summary_key,
    old_merged_run,
    summary_cells,
)
from tests.helpers.training import (
    FakeTrainer,
    healthy_probe,
    pretrained_folder,
    write_data_yaml,
)
from tests.helpers.state_writes import (
    load_results_after_each_failed_write,
    record_published_files,
)
from tests.helpers.tag_tables import (
    index_a_revision_of_another_origin,
    index_a_second_origin,
    tag_table,
    write_tags,
)
from tests.helpers.trees import (
    PathState,
    assert_tree_unchanged,
    file_digests,
    tree_snapshot,
)
from tests.helpers.tracks import (
    add_raw_track_files,
    add_track_sequences,
    add_tracks_table,
    add_tracks_variant,
    add_tracks_variant_in_bulk,
    convert_tracks_from_raw,
    converted_variant,
    appearance_table,
    calms21_dataset,
    fail_calms21_sequence,
    keypoint_rows,
    published_table,
    drop_table_terms,
    RAW_STAMP,
    raw_frame,
    md5_of,
    raw_index_files,
    raw_row_cells,
    set_companions_cell,
    set_tracks_cell,
    track_sequences,
    track_table,
    tracks_raw_index_path,
    unpickling_member,
    add_counted_row,
    converted_sleap_dataset,
    write_calms21_json,
    write_calms21_npy,
    write_dlc_csv,
    write_dlc_labels,
    idtracker_values,
    write_idtracker_recording,
    write_idtrackerai_csv,
    write_idtrackerai_h5,
    write_sdannce_mat,
    write_sleap_analysis_h5,
    SLEAP_IMPORT_FILE,
    index_sleap_import,
    sleap_import_dataset,
    sleap_imports,
    SLEAP_FORMAT,
    tables_on_disk,
    tracks_sequences,
    write_sleap_import,
    SYNTHETIC_ARENA_3D,
    SYNTHETIC_DROPOUTS,
    synthetic_dataset,
    write_synthetic_spec,
    tracktor_dataset,
    trex_groups_dataset,
    add_trex_groups,
    write_tracktor_recording,
    write_tracktor_recordings,
    write_trex_npz,
    write_window_spec,
    write_zebrafish_3d_csv,
    write_zebrafish_3d_h5,
    world_track_table,
    zebrafish_3d_values,
    ZEBRAFISH_3D_DIM_NAMES,
    TRACKTOR_STEM,
    IdTrackerAiExport,
    IdTrackerAiH5Export,
    IdTrackerRecording,
    TracktorRecording,
    WORLD_POINTS_FORMAT,
    WorldPointsConverter,
    raw_world_dataset,
    registered_world_points,
)
from tests.helpers.identity import run_id_digest
from tests.helpers.index_locks import (
    LOCAL_ROOT_MOUNT_LINE,
    cifs_mountinfo_line,
    index_locked_out,
    nfs_mountinfo_line,
)
from tests.helpers.dataset_writers import (
    CONCURRENT,
    TRACKED_WRITERS,
    WRITERS,
    Writer,
    concurrent_row,
)
from tests.helpers.index_rows import write_tracks_raw_rows
from tests.helpers.overlapping_runs import (
    GatedSeam,
    OverlappingRuns,
    hold_first_call,
    run_overlapping,
)
from tests.helpers.gpu_cards import (
    TWO_CARDS,
    install_fake_nvidia_smi,
    isolate_card_leases,
)
from tests.helpers.inference import (
    FakeInference,
    FakePredictImages,
    fake_tool_probe,
    install_fake_point_inference,
    install_fake_point_probe,
    install_fake_pose_inference,
    install_fake_pose_probe,
    install_fake_predict_images,
    point_image_rows,
    point_predictions,
    pose_image_rows,
    pose_per_frame,
    pose_predictions,
)
from tests.helpers.litpose import (
    FakeLitpose,
    FakeLitposeFrames,
    LitposeSnippetRun,
    install_fake_litpose,
    install_fake_litpose_frames,
    write_litpose_model,
)
from tests.helpers.nwb import (
    DANDI_DATA_VARIABLE,
    NwbPoseSpec,
    NwbPositionSpec,
    NwbSeriesSpec,
    add_external_link,
    add_external_storage,
    add_soft_link,
    dandi_file,
    write_nwb_pose,
    write_nwb_position,
)
from tests.helpers.slp_labels import (
    ImageFormat,
    SlpEvent,
    SlpInstance,
    slp_labels,
    write_pkg_slp,
    write_slp,
)
from tests.helpers.sleap import (
    EMBEDDING_TRACKER_SETTINGS,
    STUB_NODES,
    FakeSleap,
    FakeSleapFrames,
    ReadbackRecord,
    SleapInput,
    ModelSizes,
    SleapTrackCall,
    SlpWrite,
    StubFrame,
    StubInstance,
    StubSavedLabels,
    export_sidecar,
    install_fake_sleap,
    install_fake_sleap_frames,
    install_sleap_probe_subprocess,
    read_stub_labels,
    record_slp_writes,
    sleap_instance,
    write_appearance_readback,
    write_engine_files,
    write_sleap_export,
    write_sleap_model,
    write_sleap_model_set,
    write_stub_sleap_io,
    write_stub_slp,
)
from tests.helpers.trex import FakeTrex, install_fake_trex, write_pv_header
from tests.helpers.ultralytics import (
    FakeDetections,
    FakeResult,
    FakeUltralytics,
    ULTRALYTICS_KEYPOINTS,
    image_mark,
    install_fake_ultralytics,
    install_ultralytics_config,
    ultralytics_probe_response,
    write_marked_images,
    write_ultralytics_predictions,
)
from tests.helpers.variants import (
    IndexReads,
    add_media_variant,
    count_index_reads,
    finish_media_variant,
    record_variant_recipe,
)

__all__ = [
    "ATTEMPT_MODE_VARIABLES",
    "PRODUCERS",
    "KilledRun",
    "Producer",
    "assert_attempt_matches_shared",
    "assert_same_indexes",
    "assert_same_outputs",
    "dataset_indexes",
    "dataset_outputs",
    "kill_after_rowing",
    "run_killed_after_rowing",
    "set_attempt_mode_variables",
    "BATCH",
    "BEHAVIOR_ETHOGRAM",
    "Ran",
    "commit",
    "commit_expecting",
    "event_set",
    "execution_id",
    "hold_commit_claim",
    "kill_at",
    "write_commit_log",
    "with_edited_modifier",
    "write_revision",
    "CHASE",
    "FLINCH",
    "FOLLOW",
    "GROOM",
    "HUDDLE",
    "NUDGE",
    "REST",
    "REVISION_ENTRY",
    "REVISION_ETHOGRAM",
    "SNIFF",
    "linked_individual",
    "revision_source",
    "scored_event",
    "write_converted",
    "CAMERA_INDEX",
    "CHECKED_INDEX",
    "ENTRY_FAMILY",
    "ENTRY_INDEX",
    "FINISHED_AT",
    "FIRST_VARIANT",
    "CameraRow",
    "CheckedRow",
    "EntryRow",
    "camera_append",
    "checked_append",
    "entry_append",
    "entry_drop",
    "entry_finish",
    "LONG_AGO",
    "Ending",
    "WrittenAttempt",
    "WrittenProcess",
    "started_line",
    "write_attempt",
    "write_process",
    "write_run_log",
    "zero_fill_line",
    "ASKED_RULES",
    "INDEX_NAME",
    "WRITER",
    "CONCURRENT",
    "TRACKED_WRITERS",
    "WRITERS",
    "Appending",
    "Writer",
    "concurrent_row",
    "KeyRow",
    "Killed",
    "age_records",
    "asked_bytes",
    "commit_over",
    "accepted_rows",
    "foreign_write",
    "frame_of",
    "index_text",
    "key_append",
    "key_row_frame",
    "link_record",
    "params_record",
    "record_numbers",
    "records_of",
    "replace_file",
    "rows_build",
    "track_index",
    "wall_clock_of",
    "write_rows_file",
    "UNPARSABLE_READ",
    "HostFaults",
    "HostView",
    "ReadOutcome",
    "RecordingView",
    "SimulatedShare",
    "SteppedClock",
    "copy_dataset",
    "tracks_index_rows",
    "tree_bytes",
    "HEADING_STORAGE",
    "LOOSE",
    "OTHER_VARIANT",
    "RESULT_READING_FEATURES",
    "SPEED_STORAGE",
    "OldRuns",
    "act_after_judging",
    "end_attempt",
    "kept_reasons",
    "managed_dataset",
    "observe_removals",
    "planned_run_ids",
    "reasons_by_run",
    "runs_by_id",
    "CARRIED_LENGTH_COLUMNS",
    "CARRIED_UNSCALED_COLUMNS",
    "carried_length_table",
    "ANGULAR_VELOCITY",
    "GAP_SECONDS",
    "SPEED",
    "STEP_SECONDS",
    "VELOCITY",
    "dropped_frame_times",
    "dropped_frame_tracks",
    "mean_rate",
    "CHAIN_RECIPE",
    "CONVERT_LABELS_STEP",
    "GUIDE_CLASSES",
    "GUIDE_PAGES",
    "guide_blocks",
    "guide_commands",
    "guide_dataset",
    "guide_recipe",
    "run_ids",
    "step_scopes",
    "step_states",
    "with_params",
    "CONSUMER_OWNED",
    "CONVERT_TRACKS_STEP",
    "Counted",
    "APPLYING_NAME",
    "APPLYING_SECOND_SOURCE",
    "APPLYING_SOURCE",
    "APPLYING_STORAGE",
    "CANARY_NAME",
    "CANARY_PREFIX",
    "CANARY_SOURCE",
    "CANARY_VARIABLE",
    "GLOBAL_NAME",
    "GLOBAL_SOURCE",
    "MINIMAL_NAME",
    "MINIMAL_SOURCE",
    "MISREADING_NAME",
    "MISREADING_SOURCE",
    "NARROWING_NAME",
    "NARROWING_SOURCE",
    "PARALLEL_APPLYING_NAME",
    "PARALLEL_APPLYING_SOURCE",
    "POSE_NAME",
    "POSE_SOURCE",
    "TABLED_NAME",
    "TABLED_SOURCE",
    "TABLED_STORAGE",
    "TABLED_TABLE",
    "applying_instance",
    "built_by_class",
    "defined_dataset",
    "definitions_forgotten",
    "distances_from_origin",
    "fit_over",
    "fit_result",
    "forget_imported_definitions",
    "imported_definitions",
    "noting_definition_loads",
    "plan_refused",
    "CHILD_TIMEOUT_SECONDS",
    "EXIT_AFTER_MARK_SECONDS",
    "CLOCK_TICK_SECONDS",
    "CI_FERAL_MODULES",
    "CI_LIGHTNING_ACTION_MODULES",
    "CI_IDENTITY_MODULES",
    "CI_MCP_MODULES",
    "CI_NWB_MODULES",
    "CI_REQUIRED_MODULES",
    "CI_SLEAP_IO_MODULES",
    "AlwaysFailsItsBuild",
    "ArenaDeclarer",
    "AsInputFeature",
    "CenteringFeature",
    "CountsItsBuilds",
    "FailsItsFirstBuild",
    "CropLike",
    "DIVISION_CREATED_UTC",
    "EVEN_STORE_TIMING",
    "EMBEDDING_TRACKER_SETTINGS",
    "EnvironmentMarker",
    "Event",
    "EventRecorder",
    "FAKE_CONDA",
    "FAKE_HANDLERS",
    "FFMPEG_TOOLCHAIN",
    "GUPPIES_RECIPE",
    "SLEEPER_COMMAND",
    "SPEED_OF_CONVERTED_STEP",
    "SPEED_RECIPE",
    "WORKED_RECIPE",
    "FakeDetections",
    "FakeResult",
    "FeatureInputReader",
    "FitControl",
    "FittingFeature",
    "FittingRevisionReader",
    "ScopedFittingFeature",
    "LABELS_CLASSIFIER_STEP",
    "LabelsClassifier",
    "labels_classifier_registered",
    "JOIN_STEPS",
    "JoinAlpha",
    "JoinBeta",
    "JoinConsumer",
    "JoinDownstream",
    "no_summary_key",
    "old_merged_run",
    "summary_cells",
    "GOLDEN_DIR",
    "ImportedName",
    "KEYPOINTS_PAYLOAD",
    "KPMS_PROTOCOL",
    "KPMS_SERVER",
    "KPMS_TOOL",
    "LMT_ANALYSIS_TOOL",
    "LMT_REBUILD_RUNNER",
    "LA_CLASSES",
    "LA_CLASS_NAMES",
    "LA_PAD",
    "LA_WINDOW",
    "LABELS_VARIANT",
    "LabeledFeature",
    "LabeledTracksRun",
    "MIXED",
    "ROI_VALUES",
    "STEADY",
    "TIME_SENTENCE",
    "LISTED_FRAMES",
    "Interval",
    "PREDICTIONS_VARIANT",
    "LightningActionRecorder",
    "ListedEntries",
    "ListedEntriesParams",
    "StudyEntry",
    "TemplatesStudy",
    "HOLD_DIRECTORY_VARIABLE",
    "RECORDING_GROUP",
    "UPSTREAM_FEATURE",
    "UPSTREAM_RUN",
    "DividedRecording",
    "add_member",
    "blank_signal",
    "divided_recording",
    "doubled_signal",
    "drop_individual_rows",
    "fill_break",
    "join_stores",
    "record_compositions",
    "recompose",
    "store_by_individual",
    "upstream_file",
    "write_signal_tracks",
    "write_upstream",
    "UntilBreakReader",
    "WidthReader",
    "run_states",
    "HoldsBC",
    "HoldsUntilReleased",
    "LineChildren",
    "PoolCallEnd",
    "LitposeSnippetRun",
    "LossyFeature",
    "MediaDeclarer",
    "MOUSE",
    "PairClusterFeature",
    "ParallelFeature",
    "PlainFeature",
    "RaisingSidecarFeature",
    "REPO_ROOT",
    "REVISION",
    "RUNNER_LINE_SECONDS",
    "ReachedImport",
    "ReadbackRecord",
    "RecordedRequest",
    "RecordingStarter",
    "Reply",
    "RunMode",
    "RunModeKwargs",
    "RunnerJournal",
    "SECOND_VARIANT",
    "SELF_REFERENCE",
    "SEPARATED_TOOLS",
    "SOURCE_ROOT",
    "STUB_NODES",
    "SYNTHETIC_ARENA_3D",
    "SYNTHETIC_DROPOUTS",
    "CALMS21_NAMES",
    "CiJob",
    "ScopedFeature",
    "SidecarFeature",
    "SeparatedEnvironment",
    "SeparatedTool",
    "SecondsEntries",
    "Shard",
    "SharedKeyRefusingEntries",
    "SignalledGroup",
    "SleapInput",
    "SleapTrackCall",
    "SlpWrite",
    "StubFrame",
    "StubInstance",
    "StubSavedLabels",
    "TESTS_ROOT",
    "TracksAxisEntries",
    "ULTRALYTICS_KEYPOINTS",
    "ULTRALYTICS_PROTOCOL",
    "ULTRALYTICS_TOOL",
    "VAME_PROTOCOL",
    "VAME_RUNNER",
    "VAME_TOOL",
    "ExampleFixture",
    "ExampleServer",
    "FakeInference",
    "FakeLitpose",
    "FakeLitposeFrames",
    "FakePredictImages",
    "FakeSleap",
    "FakeSleapFrames",
    "FakeTrainer",
    "FakeTrex",
    "FakeToolPython",
    "FakeUltralytics",
    "GeneratedArchive",
    "IndexReads",
    "MOTIF_SYNC_UUID",
    "MakeStore",
    "MediaClip",
    "MockDataset",
    "Build",
    "assert_preflight_counts_the_estimate",
    "assert_preflight_precedes_the_runs",
    "builds_before_training",
    "MULTI_HEAD_ENTRIES",
    "MULTI_HEAD_FEATURES",
    "MULTI_HEAD_FRAMES",
    "MULTI_HEAD_NAMES",
    "MultiHeadEntry",
    "add_multi_head_labels",
    "multi_head_intervals",
    "multi_head_table",
    "EMPTY_SEQUENCE",
    "NO_INDIVIDUAL_ROWS",
    "AllIndividualRowsFeature",
    "BinnedRows",
    "KeyedRows",
    "binned_run",
    "declared_join_dataset",
    "echo_of",
    "entry_table",
    "keyed_run",
    "KEEP_AND_DROP",
    "joined_summaries",
    "EchoFeature",
    "FilteredEcho",
    "FilteredEchoWithOverlap",
    "IndividualRowsFeature",
    "Pair",
    "PairRowsFeature",
    "ROWS",
    "TracksFeature",
    "add_pair_tracks",
    "assert_ended_without_an_entry_error",
    "assert_lost_the_entry_without_individual_rows",
    "assert_lost_the_entry_without_pair_rows",
    "corrupt_output",
    "individual_rows_beside_empty",
    "neighbor_pairs",
    "ordered_pairs",
    "pair_run_results",
    "run_in_mode",
    "PathState",
    "UPDATE_GOLDEN_ENV",
    "add_feature_run",
    "add_alternating_labels",
    "add_labels",
    "add_multi_label_labels",
    "add_predictions",
    "add_segments_only_labels",
    "labels_source_of",
    "labels_terms_of",
    "multi_label_payload",
    "scan_predictions_tables",
    "add_media_sequence",
    "add_media_variant",
    "add_raw_track_files",
    "add_track_sequences",
    "add_tracks_table",
    "all_logged_events",
    "add_tracks_variant",
    "add_tracks_variant_in_bulk",
    "convert_tracks_from_raw",
    "count_stats",
    "add_transcode_derivative",
    "appearance_table",
    "appender_program",
    "archive_path",
    "calms21_dataset",
    "cdn_path",
    "chain_recipe",
    "chain_with_sibling_recipe",
    "checksums_path",
    "device_member",
    "classifier_recipe",
    "converting_recipe",
    "assert_latents_at_centers",
    "assert_no_literal_tilde",
    "assert_marked_child_ends",
    "assert_process_exited",
    "assert_ran_in_mode",
    "assert_ready_then_shutdown",
    "assert_stopped_writing",
    "assert_tree_unchanged",
    "assert_writes_declared_columns",
    "cancel_when",
    "catalog_without_contract",
    "fake_path_lookup",
    "converted_variant",
    "frame_record",
    "golden_path",
    "guppies_recipe",
    "import_runner_program",
    "imports_in",
    "imports_of",
    "computed_dynamic_imports",
    "imports_reaching",
    "healthy_probe",
    "pretrained_folder",
    "clean_facts_cells",
    "clip_facts",
    "count_index_reads",
    "distribution_names",
    "dot_image",
    "export_entry_store",
    "dotted_values",
    "encoders_listed",
    "entry_clips",
    "entry_error_lines",
    "NoonClock",
    "CGROUP_PERIOD",
    "limit_cpus_to_quota",
    "show_processors",
    "write_proc_self_cgroup",
    "write_v1_cfs",
    "write_v2_cpu_max",
    "reconcile_holds_the_dataset_lock",
    "row_lands_inside_the_lock",
    "report_of",
    "written_by_worker",
    "WriteOutput",
    "wrapped_write",
    "entry_predictions",
    "entry_selection",
    "count_process_tree_walks",
    "example_fixture",
    "hardlink_member",
    "HIDDEN_COUNT",
    "HIDDEN_RANGE",
    "NAN_RANGE",
    "PAIR_FRAME_RATE",
    "TRACK_FRAMES",
    "APPLY_PAIR_FEATURE",
    "apply_pair_feature",
    "fitted_pca",
    "hidden_partner_tracks",
    "untracked_animal_tracks",
    "exited_pid",
    "kill_marked",
    "kill_running",
    "listed_pids",
    "extract_entry_camera",
    "fail_calms21_sequence",
    "failed_entries",
    "fake_tool_probe",
    "finish_media_variant",
    "image_mark",
    "index_a_second_origin",
    "LOCAL_ROOT_MOUNT_LINE",
    "cifs_mountinfo_line",
    "index_locked_out",
    "nfs_mountinfo_line",
    "write_tracks_raw_rows",
    "GatedSeam",
    "OverlappingRuns",
    "hold_first_call",
    "run_overlapping",
    "index_media_sequence",
    "index_session",
    "is_third_party_source",
    "install_fake_litpose",
    "install_fake_litpose_frames",
    "install_fake_point_inference",
    "install_fake_point_probe",
    "install_fake_pose_inference",
    "install_fake_pose_probe",
    "install_fake_predict_images",
    "export_sidecar",
    "install_fake_sleap",
    "install_fake_sleap_frames",
    "install_sleap_probe_subprocess",
    "install_fake_tool_python",
    "install_fake_trex",
    "fit_lightning_action",
    "hide_package",
    "install_lightning_action_stub",
    "lightning_action_params",
    "invoke_json",
    "invoke_ok",
    "grown_run",
    "install_fake_ultralytics",
    "install_ultralytics_config",
    "isolate_tool_location",
    "journal_source",
    "keypoint_rows",
    "kpms_params",
    "labeled_run",
    "load_results_after_each_failed_write",
    "latest_events",
    "latest_snapshot",
    "logged_events",
    "make_dataset",
    "map_prefix",
    "make_pair_df",
    "make_sequence_df",
    "make_templates",
    "minimal_op_params",
    "model_op_params",
    "PREDICTED_FRAMES_RUN_ID",
    "mirrored_rows",
    "drifted_sequences",
    "fit_drift_of",
    "fit_parts",
    "model_reference",
    "neighbor_cells",
    "output_mtimes",
    "FITTED_AGAIN",
    "KMEANS",
    "KMeansChain",
    "KMeansFit",
    "TEMPLATES_RECIPE",
    "drifted",
    "drifted_templates",
    "index_cells",
    "kmeans_apply",
    "kmeans_apply_feature",
    "kmeans_fit",
    "kmeans_fit_and_apply",
    "model_cells",
    "move_tracks",
    "reconvert_entry",
    "refit_kmeans",
    "refusals",
    "run_step",
    "templates_pipeline",
    "templates_recipe",
    "missing_ffmpeg_tools",
    "modules_loaded_by",
    "named_recipe",
    "narrowed_params",
    "params_models",
    "nameless_store_dataset",
    "names_called_by",
    "package_of",
    "paint_frame_code",
    "point_at_a_store",
    "point_image_rows",
    "point_predictions",
    "printed_command_words",
    "printed_scope_files",
    "project_media_compositions",
    "project_requirements",
    "pose_image_rows",
    "pose_per_frame",
    "pose_predictions",
    "pose_frame",
    "pose_object",
    "pose_set",
    "published_table",
    "quarantine_entry",
    "write_failure_fact",
    "write_legacy_exclusions",
    "write_legacy_failure",
    "read_frame_code",
    "record_entry_predictions",
    "record_entry_selection",
    "recorded_mutations",
    "PhaseLines",
    "attempt_execution_id",
    "ended_entries",
    "ended_held",
    "export_claim",
    "held_by_this_process",
    "UNREAD_CLAIM",
    "failing_claim_reads",
    "holder_on_disk",
    "in_pid_namespace",
    "live_taker_of",
    "renewed_while_silent",
    "taken_by_a_live_process",
    "taken_by_another_process",
    "taker_of",
    "unwaited_claim_reads",
    "attempt_ids",
    "before_the_move",
    "before_the_tracks_write",
    "drop_beside_an_attempt",
    "queued_conversion",
    "staged_files",
    "enter_attempt_mode",
    "read_mounts_as_local",
    "rowed_entries",
    "STAGED_VARIANT",
    "staged_track_table",
    "record_score_run",
    "record_frames_row",
    "record_slp_writes",
    "read_golden",
    "read_string_golden",
    "read_stub_labels",
    "record_variant_recipe",
    "regenerate_command",
    "registered_features",
    "register_sleap_model",
    "register_trained_model",
    "register_training_run",
    "require_ffmpeg",
    "requirements_reaching",
    "around",
    "count_property_reads",
    "observed",
    "raise_high_water_mark_once_applied",
    "record_path_calls",
    "replace_before_first_read",
    "resolved_scope",
    "result_outputs",
    "result_run_root",
    "record_published_files",
    "revision_file",
    "rewrite_as_older_prepared_index",
    "training_record",
    "rewrite_index",
    "rule_reaching_op_params",
    "pool_call",
    "process_alive",
    "read_line",
    "refuse_index",
    "run_child",
    "run_child_to_files",
    "run_over_edited_tracks",
    "record_applied_sequences",
    "constant_time_in_mixed",
    "without_time",
    "without_time_in_mixed",
    "run_over_labeled_tracks",
    "stepped_individual",
    "run_fresh",
    "run_id_digest",
    "leave_unfinished_without_rows",
    "record_ended_attempt",
    "record_open_attempt",
    "run_id_of",
    "run_modes",
    "run_speed",
    "sidecar_recipe",
    "runs_in_an_external_environment",
    "sandbox_home",
    "scope_over",
    "add_shard_option",
    "keep_shard",
    "parse_shard",
    "shard_of",
    "scored_classifier_recipe",
    "scored_study",
    "self_referenced_extras",
    "serve_example",
    "serve_example_server",
    "md5_of",
    "raw_index_files",
    "drop_table_terms",
    "RAW_STAMP",
    "raw_frame",
    "raw_row_cells",
    "set_companions_cell",
    "set_tracks_cell",
    "signal_group_when",
    "sleap_instance",
    "sole_frames_row_files",
    "source_tree",
    "speed_heading_recipe",
    "speed_recipe",
    "speed_recipe_stepping",
    "store_dataset",
    "stub_join",
    "stub_media_dataset",
    "stub_probabilities",
    "sums_text",
    "symlink_member",
    "tar_gz",
    "tar_gz_with",
    "updating_golden",
    "video_store_maker",
    "wait_for",
    "TWO_CARDS",
    "install_fake_nvidia_smi",
    "AcmeEntryPoint",
    "CountingEntryPoint",
    "FailingEntryPoint",
    "install_entry_points",
    "installed_track_converters",
    "plugin_module",
    "run_with_distribution",
    "isolate_card_leases",
    "write_reader_params",
    "window_centers",
    "world_track_table",
    "WORLD_POINTS_FORMAT",
    "WorldPointsConverter",
    "raw_world_dataset",
    "registered_world_points",
    "track_sequences",
    "synthetic_dataset",
    "track_table",
    "tracks_raw_index_path",
    "tag_table",
    "CONVERTED_ENTRIES",
    "SOURCE_ENTRIES",
    "SUPERSEDED_RECIPE",
    "TIMED_FRAMES",
    "TIMED_RATE",
    "converted_source",
    "copy_of",
    "entry_media",
    "reprobe_media",
    "table_stamps",
    "timed_dataset",
    "tracks_row",
    "feature_edge",
    "file_digests",
    "labelled_source",
    "link_forms",
    "portable_columns",
    "raw_source",
    "record_consumption",
    "replace_with_impostor",
    "take_link_offline",
    "tracks_edge",
    "write_run_params",
    "tree_snapshot",
    "ultralytics_probe_response",
    "unpickling_member",
    "verify_saves_without",
    "write_data_yaml",
    "write_mat_with_oversized_dimensions",
    "write_mat_elements",
    "mat_compressed_element",
    "mat_element",
    "mat_header",
    "mat_matrix",
    "mat_scalar",
    "mat_small_element",
    "mat_zero_field_struct",
    "MAT_COMPLEX_FLAG",
    "MAT_HEADER_BYTES",
    "MI_COMPRESSED",
    "MI_DOUBLE",
    "MI_INT8",
    "MI_INT32",
    "MI_MATRIX",
    "MI_UINT8",
    "MI_UINT32",
    "MI_UTF8",
    "MX_CELL",
    "MX_CHAR",
    "MX_DOUBLE",
    "MX_STRUCT",
    "write_v73_mat",
    "write_tags",
    "index_a_revision_of_another_origin",
    "write_appearance_readback",
    "write_calms21_json",
    "write_calms21_npy",
    "write_dlc_csv",
    "write_dlc_labels",
    "write_lineage_run",
    "write_tuned_run",
    "write_listed_entries",
    "write_multi_label_labels",
    "write_predictions",
    "write_segments_only_labels",
    "write_sparse_labels",
    "write_templates_study",
    "write_driver_lease",
    "write_fake_runner",
    "write_frames_run",
    "write_golden",
    "write_division_rows",
    "write_h264_mp4",
    "write_litpose_model",
    "write_media_index",
    "write_marked_images",
    "write_mpeg4_mp4",
    "write_painted_entry",
    "write_painted_recording",
    "write_pv_header",
    "idtracker_values",
    "write_idtracker_recording",
    "write_idtrackerai_csv",
    "write_idtrackerai_h5",
    "write_sdannce_mat",
    "write_sleap_analysis_h5",
    "SLEAP_IMPORT_FILE",
    "index_sleap_import",
    "sleap_import_dataset",
    "sleap_imports",
    "SLEAP_FORMAT",
    "tables_on_disk",
    "tracks_sequences",
    "write_sleap_import",
    "ImageFormat",
    "DANDI_DATA_VARIABLE",
    "NwbPoseSpec",
    "NwbPositionSpec",
    "NwbSeriesSpec",
    "add_external_link",
    "add_external_storage",
    "add_soft_link",
    "dandi_file",
    "write_nwb_pose",
    "write_nwb_position",
    "SlpEvent",
    "SlpInstance",
    "slp_labels",
    "write_pkg_slp",
    "write_slp",
    "converted_sleap_dataset",
    "add_counted_row",
    "write_engine_files",
    "ModelSizes",
    "write_sleap_export",
    "write_sleap_model",
    "write_sleap_model_set",
    "write_stub_sleap_io",
    "write_stub_slp",
    "write_synthetic_spec",
    "write_templates",
    "tracktor_dataset",
    "trex_groups_dataset",
    "add_trex_groups",
    "write_tracktor_recording",
    "write_tracktor_recordings",
    "write_trex_npz",
    "write_window_spec",
    "write_zebrafish_3d_csv",
    "write_zebrafish_3d_h5",
    "zebrafish_3d_values",
    "ZEBRAFISH_3D_DIM_NAMES",
    "TRACKTOR_STEM",
    "TagReader",
    "IdTrackerAiExport",
    "IdTrackerAiH5Export",
    "IdTrackerRecording",
    "TracktorRecording",
    "write_ultralytics_predictions",
    "RECIPE_SAVED_BY_0_17",
    "recipe_saved_by_0_17",
    "request_of_invalid_recipe",
    "DEFAULT_ANIMAL_COLUMNS",
    "LMT_REBUILD_COMMIT",
    "LMT_REBUILD_RUN_ID",
    "NINE_ANIMAL_COLUMNS",
    "REBUILD_SPOILS",
    "LmtAnimal",
    "LmtDetection",
    "LmtEvent",
    "LmtFrame",
    "LmtLog",
    "LmtRecording",
    "RebuildSpoil",
    "alter_lmt_sqlite",
    "conversion_growth",
    "default_lmt_recording",
    "lmt_dataset",
    "lmt_detection_grid",
    "lmt_source_state",
    "one_large_child",
    "place_rebuilt_copy",
    "rebuilt_lmt_dataset",
    "spoil_rebuilt_copy",
    "write_lmt_sqlite",
    "InstalledLmtAnalysis",
    "LmtAnalysisInstaller",
    "fail_lmt_rebuilds",
    "git_in_checkout",
    "lmt_analysis_installer",
    "write_fake_lmt_analysis",
]
