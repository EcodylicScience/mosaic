# mosaic.behavior

This package owns the registered features, the label converters, the identity networks
and the media features, plus the runners that drive keypoint-MoSeq and VAME in their
own environments.

## Feature protocol

- **A feature is a class with four methods and seven attributes.** `load_state`, `fit`,
  `apply` and `save_state`, plus `name`, `version`, `parallelizable`, `scope_dependent`,
  `accepts_overlap`, `emits` and `consumed_roots`. The protocol and its optional hooks
  are `Feature` in `core/pipeline/types/feature.py`.
  `tests/behavior/feature_library/test_feature_conformance.py` fails on a feature that
  leaves `accepts_overlap` or `emits` undeclared.
- **A feature over several cameras** has one `CameraViews` field in its params, an
  `Inputs` with `_require = "empty"`, and `apply_views` (`AppliesViews` in
  `core/pipeline/types/feature.py`). It fits nothing, and `load_state` returns `True`.
  Where it reads the clocks, `consumed_roots` names `clocks`. `_frame_camera_param`
  names the param of the camera whose frames its rows are on, `view_columns` in
  `provides` declares the suffixed columns, and a feature that pairs frames calls
  `note_pair_counts` once per pair. A feature whose run refuses rows about individuals
  under some params declares `refused_individual_views`, so that a plan says it before
  the steps above are computed. `align_views.py` is the one built-in.
- **The column and prerequisite declarations** (`requires`, `provides`,
  `prerequisites`) are checked by the graph, whose rules are in
  `src/mosaic/core/pipeline/graph/AGENTS.md`.
  `tests/behavior/feature_library/test_column_contract_conformance.py` runs every
  registered feature against them. New code imports an optional package through its
  prerequisite (`OptionalModule.load()` in `src/mosaic/optional_dependency.py`), and
  the catalog and the run then name one extra.
- **A column that numbers or labels rows is bookkeeping, not payload.** A feature that
  writes a track id, a counter or a label code as a numeric column adds its name to
  `BOOKKEEPING_COLS` (`core/pipeline/types/data_config.py`, which gives the reason per
  column), or `feature_columns` and the `Payload` requirement read it as a measurement.
  The addition changes what every fit reads by default, so it bumps each feature that reads
  `feature_columns` or `chosen_payload_columns` over that column.
  `test_a_declared_id_column_is_not_payload` fails on a declared `*_id` column outside
  `META_COLS` and `BOOKKEEPING_COLS` that `ID_EXEMPTIONS` does not list. A label column
  without the suffix and a `def:` definition's columns are outside it.
- **A pair feature declares `Provides.symmetric` and `Provides.mirrored`** from the code
  that builds each perspective. `symmetric` names the columns with one value on both
  rows of a pair in a frame, and `mirrored` says the feature writes both rows of every
  pair on every frame where it writes one (`symmetric` implies it). A plan reads them
  to count each pair once in a `sum`, `count` or `duration` (`pairs` in
  `aggregate_common.py`), so a change to either bumps the declaring feature's `version`:
  a downstream aggregate then reads other rows.
  `test_each_pair_feature_declares_its_symmetric_columns` pins each declaration, and
  `test_pair_symmetry.py` checks it on rows.
- **Keypoints are optional in `mosaic_v1`.** A feature defined on them names them in
  `requires` or checks for them in `apply`, and refuses a table without them in an
  error naming the feature. A feature that only prefers them, such as `egocentric-crop`
  or `overlay`, falls back to `X`/`Y`, the body center.
- **A feature declares the track spaces it computes in with `track_spaces`**, a class
  attribute outside the protocol. The default is both 2D spaces (`image_px` and
  `plane_cm`), so a feature handed a `world_m` table is refused with
  `schema_family_mismatch`. A feature whose computation does not depend on the space
  (`keypoint-kinematics`, in the table's own units), that reads no spatial column (the
  aggregates), or that has a `dimensions` param and refuses a table of the other kind
  when it runs (`pair-posedistance-pca`, through `refuse_dimension_mismatch` in
  `feature_library/helpers.py`) declares every space (`TRACK_SPACES`). A feature whose
  `Inputs` take no tracks declares it too: it is never refused for a space, since the
  step that reads the tracks is checked, and the declaration sets only where the catalog
  lists it (every space for a feature that interprets no coordinate, the planar set for
  one that fits on crops cut in pixels). `refuse_unsupported_track_space` in
  `core/pipeline/track_space.py` checks it, and `test_feature_conformance.py` pins the
  declarations and fails a feature that reads no tracks and declares none.
  A feature whose output is a track table in another unit than its input defines
  `output_track_space()` (`DeclaresOutputTrackSpace`), answering `plane_cm` or
  `body_lengths` (`mode="convert"` of `scale-to-cm` and `scale-to-bl`) or `None` for the
  input's space. `run_feature` records it in `params.json`, and the declarations above
  decide who accepts it: every space includes `body_lengths`, the planar default does
  not. No feature version moves and no run id changes.
- **A feature may declare `keywords`**, a tuple of lowercase phrases a person may search
  for that its name and summary lack, a class attribute outside the protocol. The
  catalog search reads them as summary words, and `CatalogEntry.keywords` carries
  them. Declare a phrase only when a search for it does not already find the feature,
  and keep the tuple short. They enter no run id or version, and a feature
  definition's keywords are not read (its sidecar has no such field).
  `test_declared_keywords_are_distinct_lowercase_stripped_phrases` pins the shape.
- **A feature that writes no rows under some params declares `empty_output_when`**, a
  `ClassVar[ParamIs]` outside the protocol (`global-tsne` with `map_rows` off).
  Validation and `run_feature` both check it through `writes_no_rows`
  (`core/pipeline/column_contract.py`) and refuse a step that reads those rows.
- **A feature that reads labels as multi-label bouts declares `multi_label_reader =
  True`**, a class attribute outside the protocol (`multi-head-classifier`).
  `reads_multi_label` (`core/pipeline/loading.py`) answers it, `True` for a declared
  `True` alone. A scoring revision named in the feature's labels source then opens as a
  `multi_label_v1` entry of bouts and scored ranges in place of one label per frame,
  as it does for a source that sets `behavior`. A feature definition may declare it,
  and its sidecar records the flag at format version 3, which an older toolkit refuses
  by its version. The sidecar format versions are listed in the
  [core.pipeline guide](../core/pipeline/AGENTS.md#identifiers). The field is
  a bool (`test_a_declared_multi_label_reader_is_a_bool`).
- **A feature that reads scoring revisions declares `"behavior"` in `consumed_roots`**
  (`BEHAVIOR_ROOT`, `core/pipeline/behavior_reads.py`), which makes the cache check
  compare each entry's part of the revisions it read. Twelve readers declare it:
  `calibrate-probabilities`, `evaluate-labels`, `event-response`,
  `extract-labeled-templates`, `fit-label-map`, `label-statistics`, `lightning-action`,
  `multi-head-classifier`, `overlay`, `probability-ensemble`, `sequence-classifier` and
  `tune-threshold`. `feral` and `label-predictions` do not, and refuse a source with
  `revisions`. A reader of a label file takes a `LabelInput`, a path or a
  `RevisionLabels` that `open_label_arrays` (`core/revision_labels.py`) opens. A reader
  of files by path calls `path_lookup` (`core/pipeline/types/feature.py`), which refuses
  an entry whose value is a revision (`test_revision_reads.py`).
- **A feature registers only when its module is imported.** `@register_feature` keys
  `FEATURES` by class name, and a class whose `name` holds `__` by its `name`
  (`feature_library/registry.py`). A recipe or the CLI finds it by its `name` slug. A
  new module joins the imports of `feature_library/__init__.py`, or
  `visualization_library/__init__.py` for media. A second class cannot take a held key
  or `name`, unless it has the first's module and qualified name.
- **Installed packages declare features** in the group `mosaic.features`, under
  `<namespace>__<name>`. `ensure_features_registered` loads them once, after the
  built-ins, through `mosaic/entry_points.py`, and a refused entry point is recorded
  (`refused_features`) and never raised. Every lookup by name and both step catalogs
  call it, so a new reader of `FEATURES` calls it too. `builtin_features` is the set
  that the generated reference and the README counts read. A built-in slug holds no
  `__` (`tests/meta/test_feature_slug_names.py`). The feature index records an
  installed feature's package in `feature_distribution`, never hashed. A feature
  that another group's module decorates, as a converter's or a head's may, follows the
  entry points of `mosaic.features`, loaded or not
  (`tests/behavior/feature_library/test_installed_features.py`).
- **Two flavors.** A per-frame or per-sequence feature is a stateless transform. A
  global feature fits over a collection of sequences, then applies per sequence
  (`global-kmeans`, `xgboost`, `arhmm`, `kpms`, `vame`, `feral`, the identity models).
  `docs/reference/features.md` lists every registered feature.
- **A choice a converter could make is a feature, and its parameters enter the run
  id.** `heading` derives `ANGLE` under a chosen `method`. `scale-to-cm` and
  `hidra` hash an explicit scale (`cm_per_pixel`, `pix_per_cm`). The scale they read
  from the media index is recorded on each row (`consumed_media_scale`) and compared
  on reuse, so a recalibrated entry recomputes under its run id, and so does an entry
  of a feature reading its output (`input_part`). A feature that reads the media scale
  declares `reads_media_scale(scope)` (`ReadsMediaScale`,
  `core/pipeline/types/feature.py`) and reads it through
  `core/pipeline/media_scale.py` (`tests/behavior/feature_library/test_scale_to_cm.py`).
  The scale is that of the camera of the tracks behind the entry, and of every camera,
  which must then agree, where they name no one camera. A named camera that the media
  index does not list for the entry is refused. A feature takes the map through
  `set_tracks_cameras` (`SetsTracksCameras`), which process workers call.
  A feature that reads the video behind its input's coordinates (the crops, the overlay
  and `feral` over a sequence video) declares `set_mixed_cameras` (`ReadsEntryVideo`),
  takes the same map, and reads the camera that `camera_of_coordinates`
  (`core/pipeline/entry_cameras.py`) returns. An entry of several cameras without one
  known camera is refused with `camera_unknown`
  (`tests/behavior/visualization_library/test_media_camera.py`,
  `tests/behavior/feature_library/test_feral_feature.py`).
- **A memory check and its `memory_need` use one function.** A feature that refuses a
  run for lack of memory and can work out the figure before it runs has one private
  function that returns a `MemoryNeed` (`core/pipeline/memory_need.py`). The run's check
  passes its `n_bytes`, `what` and `advice` to `check_memory_headroom`, and
  `memory_need` uses the same function. Where the plan cannot know a part, `memory_need`
  leaves it out and sets `bound` to `at_least`. The hook is internal: no package
  `__all__`, `Feature` docstring or docs page names it
  (`tests/behavior/feature_library/test_feature_memory_need.py`).

## Relating individuals

- **Every feature declares `relates`**, `none`, `arena-aware` or `arena-blind`
  (`RelatesLevel` in `core/pipeline/feature_levels.py`), a class attribute outside the
  protocol. `test_feature_conformance.py` pins the aware and blind sets.
- **Pairs come from `individual_pairs`** (`core/individuals.py`), with each id's arena
  from `id_arenas(df)`. A vectorized pairing filters with `same_arena_mask`. No feature
  module calls `combinations` or `permutations` (`test_no_feature_pairs_ids_without_the_arena_rule`).
  A table without `arena` pairs as before (`test_arena_pairs.py`).
- **`run_feature` fails an `arena-blind` feature's entry** that holds two arenas, or
  whose recording's layout names several while the input names none
  (`core/pipeline/arena_guard.py`, `tests/core/pipeline/test_arena_guard.py`). A
  feature migrated to `individual_pairs` declares `arena-aware`.
- **A registered feature that sets `subgroup_col` writes a pair key only as a
  guaranteed column.** Validation drops an `id1`, `id2` or `perspective` that is only
  possible from the columns of such a step (`_column_problems` in
  `core/pipeline/graph/validate.py`). `label-statistics` declares all three, and
  refuses `subgroup_col` beside pair keys when it runs
  (`test_column_contract_conformance.py`).

## Category

- **`category` is an optional class attribute outside the protocol.** The values in use
  are `per-frame`, `global`, `summary` (per-sequence aggregations such as
  `frame-aggregate`), `tag` (`id-tag-columns`, `sequence-tag-columns`) and `media`. It
  colors the pipeline diagram (`core/pipeline/viz.py`) and fills a column of
  `mosaic features list`.
- **It also places a run.** A feature with `resource_class = "gpu"` and category
  `global` is offered to the GPU training lane (`lane_for` in
  `core/pipeline/graph/lanes.py`). A GPU feature that fits a model declares `global`
  and `fitted_model_fields`, the params fields that name a fitted model to apply
  (`("model",)` for a feature that fits and declares none, and `feral` also
  `model_dir`). A step that sets one applies a model and fits nothing, so it is offered
  to the inference lane and `declared_fit` reports no fit.
  A feature whose GPU use depends on a param declares
  `gpu_when = GpuWhen(field=..., values=...)` instead of `resource_class`
  (`xgboost` and `global-kmeans` on `device="cuda"`), and the lane follows the
  step's params. It declares `fitted_model_fields` too when it can fit a model, so a
  CUDA run that names its model goes to the inference lane.
- **Every `global` and `media` feature declares `costly_fit`**, a bool outside the
  protocol (`test_every_global_and_media_feature_declares_costly_fit`). `True` when a
  refit costs a GPU or hours. The superseded-run cleanup keeps every run of such a
  feature, and the catalog's `Declaration.costly_fit` carries it.
- **A feature may declare `temporal_reach`**, the frames on each side that one output
  row depends on. It is a class attribute or a static function of the validated params,
  returning an int (`0` computes within a frame) or `None` for a reach no params bound
  (interpolation over any gap, a bidirectional GRU). Declare only what the code shows
  and measure it (`test_temporal_reach.py`). A feature that declares nothing is
  *undeclared*, which is not `0`: the block cross-validation gap check cautions on it
  until a positive gap covers the reach that is known (`core/pipeline/graph/reach.py`).
  `pair-position` and `pair-egocentric` smooth and difference, so they stay undeclared
  until their reach is measured. A head of `sequence-classifier` declares its reach
  with `HeadSpec(reach=...)`, and none declared is unknown.
- **A feature that reads each individual's series across a recording implements
  `ReadsSeriesContext`** (`core/pipeline/types/feature.py`) and takes a `series` param,
  `Literal["entry", "recording"]` defaulting to `"entry"`. `identity_dump` drops the
  field at its default, and every existing run id stays. `series_context(core)` returns
  `None` under `"entry"`. Under `"recording"` it returns a `SeriesContext` of a `width`
  or of `until_break`, with `breaks_on` naming the columns whose non-finite value ends a
  run. `apply_window` then receives the entry's rows with those beside it and a
  `SeriesWindow`, and returns its rows, which may lie beyond the entry's frames. Core
  trims them through the entry's selector. `run_feature` refuses `overlap_frames` beside
  it, and validation reports that at `run.overlap_frames`.
  The class also declares `series_walk`, `"width"` or `"until_break"`, which says
  which of the two its context sets. A plan counts from it the member reads of tracks
  that are not stored (`core/pipeline/graph/source_reads.py`).
  `arhmm` and `individual-wavelet` implement it. They share the series key through
  `series_columns` and `iter_series` in `mosaic.core.individuals`, and `arhmm` reads its
  runs through `iter_runs` in `helpers.py`. The `arhmm` model bundle gains `excluded`,
  the rows its runs left out, only on a `"recording"` fit
  (`tests/core/pipeline/test_series_context.py`).
- **Every `global` or `scope_dependent` feature declares `fits`**, a bool outside the
  protocol (`test_every_global_or_scope_dependent_feature_declares_fits`). `True` when
  the feature learns something from its inputs, whether its scope names its run
  (`extract-labeled-templates`, `arhmm`) or not (`xgboost`, the `global-*` fitters).
  `evaluate-labels` depends on scope and declares `False`, because it only scores. A
  feature that fits only without a `model` or with `weights="fit"` declares `True` on
  the class. It narrows `self.fits` in `__init__`, beside `self.scope_dependent` when
  that narrows too
  (`test_a_feature_that_clears_scope_dependent_per_instance_clears_fits`). A
  feature whose `fits` is False and whose params decide its scope dependence declares
  `scope_dependent = True` on the class and the static `scope_dependent_for(params)`,
  which `__init__` calls to set `self.scope_dependent` and a plan asks before the feature
  is built (`test_a_feature_that_never_fits_declares_the_rule_it_narrows_by`). A
  `scope_dependent` fitter with a `model` param narrows `fits` and `scope_dependent`
  together (`arhmm`, `kpms`, `vame`, the identity models;
  `test_a_fitting_feature_given_a_model_param_narrows_fits_per_instance`). The class
  keeps `scope_dependent = True`, which describes the fit. An apply step then hashes the
  model and no scope, so the test groups join its scope without a second run, and
  without `fits` cleared the held-out guard would refuse it. Such a feature's
  `load_state` raises `FileNotFoundError` for a `model` that did not resolve
  (`named_model_file` in `feature_library/named_model.py`), because a step that fitted
  in its place would store a fit of this scope under the missing model's id. A run that
  applied a model is refused before that, for every feature whose reference is pinned
  to itself (`core/pipeline/applied_model.py`), which also refuses a reference without a
  run id over more than one fit, so a feature adds no check of its own. A
  scope-free fitter given a `model` narrows `fits` alone (`global-kmeans`,
  `global-scaler`, `global-tsne`, `global-ward`, `xgboost`, `lightning-action`) and
  refuses an unresolved `model` the same way
  (`tests/behavior/feature_library/test_unresolved_model.py`). Its apply is then not a
  fit to the held-out guard, and the run skips the fit-input record and comparison. The
  catalog's `Declaration.fits` and `StepTypeDetail.fits` report the class value. It is
  not hashed.
- **A feature may declare `run_tables`**, a tuple of parquet file names its `save_state`
  writes into the run root through `write_parquet_atomic`, beside `report_file` and
  outside the protocol and the run id (`evaluate-labels` declares `confusion.parquet`).
  One naming rule covers a declaration (`run_table_name_problems`,
  `core/pipeline/run_tables.py`), and a registered feature that declares tables also
  declares `fits` or `scope_dependent` true, because only a fit pass calls `save_state`
  (`test_feature_conformance.py`).
- **Every feature declares `follows_ids`**, a bool on the class itself outside the
  protocol (`test_every_feature_declares_whether_it_follows_ids`). `True` unless `apply`
  reads each row alone: a feature that differences, smooths, windows or groups by `id`
  across frames, or labels a row by its ids (`labels_for_rows`), needs ids that name one
  animal over time, and the ids of tracks that carry no tracklets restart each frame.
  `heading`, `collective-motion-metrics`, `frame-aggregate`, `sequence-aggregate` and
  `feral` are `False`; `individual-aggregate` groups by `id` and is `True`
  (`test_these_features_declare_follows_ids`). The catalog's `Declaration.follows_ids` and
  `StepTypeDetail.follows_ids` carry the class value, and a feature that declares nothing
  reads `True`. It is not hashed.
- **A fitter that streams its inputs hashes its scope, unless it pins its fit set.**
  `fit()` that reads its stream is `scope_dependent = True`
  (`test_stream_fitting_features_declare_scope_dependent`). `sequence-classifier`,
  `multi-head-classifier`, `lightning-action`, `probability-ensemble`, `tune-threshold`,
  `calibrate-probabilities` and `feral` instead declare `scope_dependent = False` and
  `fit_set_pinned_by`, the `Params` field or `"inputs"` that names the training entries
  outside the request scope (`templates`; the input's `cv_folds.parquet`). Their fit
  skips every other entry before it touches state. A wider scope is the same run that
  applies the stored fit to the new entries. The first run must be asked for over a
  scope that contains the training entries, and `refuse_entries_outside_scope` says so.
  Each of the seven reports the entries its fit trains on in the instance attribute
  `fitted_entries` (`tuple[Entry, ...] | None`), which its `load_state` sets when it
  returns `False`, and the engine records them as the fit's training set
  (`reported_fit_entries`, `fit_scope.py`). `feral` reports its train and test entries
  together, and a fit that reports `None` leaves its record without entries
  (`test_a_fit_pinned_to_its_training_set_reports_the_entries_it_streams`).
- **A `load_state` that returns `False` leaves its `run_root` alone.** It neither keeps
  the directory for `fit` nor writes there. A fit run again is offered an empty
  directory outside the dataset, and the engine raises `CannotFitAgain` when `fit`
  writes into it. A feature that writes into its run root during `fit`, or keeps a log
  there, takes the root from `bind_run_root(run_root)` (`BindsRunRoot`). The engine
  calls it with the real run root right after `load_state` returns `False`, for a first
  fit and a fit run again, and verification calls it with its scratch directory.
  `feral`, `kpms` and `vame` implement it. A feature that resumes work from its run
  root, such as a training checkpoint, takes `bind_fit_inputs(digest)` (`ResumesFits`)
  and resumes only for the same inputs digest. `feral` writes
  `training_checkpoint.inputs` beside its checkpoint. A `load_state` that returns `True`
  for an empty directory loads its state from elsewhere and cannot be fitted again.
- **A templates limit is two hooks.** A feature that writes `templates.parquet` and
  knows the most rows from its params answers `most_template_rows`
  (`BoundsTemplateRows`), and a fit that needs rows answers `fewest_template_rows`
  (`NeedsTemplateRows`). Validation compares them. `extract-templates` and
  `global-kmeans` implement them. A test keeps a fit within the declared limit
  (`test_extract_templates.py`).
- **A rendered artifact is `media`.** `overlay`, `egocentric-crop` and
  `interaction-crop-pipeline` live in `visualization_library/` and use the feature
  protocol and its caching. Their videos and crops are addressed by run id. mosaic has
  no `visualization` category. `overlay` draws its `labels` source as ground truth and
  declares `optional_labels = frozenset({"labels"})`: a dataset whose source resolves
  to no file runs the feature without a lookup, and an entry the lookup lacks is drawn
  with a warning.

## Label converter registration

`register_label_converter` is called in `label_library/__init__.py`, which imports each
converter module and rebinds the class to the registrar's result. Importing a converter
module registers nothing. A new converter adds a call to that file. A format whose file
names carry a suffix that is not part of the sequence overrides the classmethod
`sequence_from_stem`, which a labels scan looks up by format
(`label_sequence_from_stem`).

## Imports

- **torch is imported lazily under `behavior`.** `model_library/__init__.py` imports
  no network, each network imports torch inside its methods, and every `nn.Module`
  subclass is defined in a factory function.
  `tests/meta/test_behavior_import_is_torch_free.py` enforces it.
- **`feral` runs in process, unlike the sandboxed runners below.** `feral_feature.py`
  declares the `FERAL` prerequisite but imports `feral` directly inside its methods.

## Sandboxed runners in `feature_library/external/`

- **mosaic does not import keypoint-MoSeq or VAME, or declare either as a dependency.**
  For keypoint-MoSeq the process boundary is a license requirement (see NOTICE).
  `tests/meta/test_external_tool_separation.py` checks the imports, the declared
  dependencies, and that no runner program imports mosaic.
- **One wire serves both runners.** `external/runner_wire.py` imports only the standard
  library and pydantic, and its module docstring gives the messages and the exchange of
  arrays as files. `kpms_protocol.py` and `vame_protocol.py` declare the payloads, and
  `kpms_server.py` and `vame_runner.py` are the programs. A program calls
  `claim_stdout()` first in `main()` and imports its tool only inside a handler.
- **`RunnerProcess` (`feature_library/runner_client.py`) is mosaic's side.** It starts
  the runner at the first request, keeps it across requests and starts a new one after
  any exit. A feature that owns one implements `close()` (`ClosesResources`).
- **A cancel stops the runner.** A fired `cancel_token` sends SIGTERM to the runner's
  process group, then SIGKILL after 5 s, and the request raises `Cancelled`. Both tools
  discard a fit's state on any exit. A signal loses what a stop request would lose.
  `tests/behavior/feature_library/test_runner_client.py` covers it.
- **The kpms license is checked per request, and in `load_state` when it finds a model
  to apply.** `KpmsFeature._request` calls `check_license_accepted()`
  (`MOSAIC_KPMS_LICENSE_ACCEPTED=1`), which raises `ToolUnavailable` with the cause
  `license`. `__init__` skips the check because `mosaic reconcile` constructs features
  without running them. `tests/behavior/feature_library/test_kpms_license.py` tests it.
- **A feature that needs a tool refuses with `ToolUnavailable`, in `fit` or `apply`
  and never in `__init__`.** `RunnerProcess` raises it, with the cause `environment`,
  when its interpreter cannot be located or started; `lightning-action` and `feral` do
  so when their package does not import. A feature names its tool in a `tool` class
  attribute, which the pipeline's refusal for an unavailable step reads. `__init__`
  must construct without the tool, because a worker plans the steps beside an
  unavailable one, and that builds them.
- **Each runner's interpreter comes from a `ToolEnv` ladder** (`KPMS_ENV` in `kpms.py`,
  `VAME_ENV` in `vame_feature.py`). The user builds both environments from
  `external/README.md` and `external/vame-env/README.md`. Both are excluded from the uv
  workspace and share one basedpyright execution environment (`pyproject.toml`).

## Notebooks

The notebooks under `notebooks/` are examples that the test suite does not run. A
change to a feature name, parameter or public signature updates every notebook that
uses it.
