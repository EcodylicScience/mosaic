# mosaic.core.pipeline.graph

This directory owns pipelines as documents, from validating a JSON recipe through
planning it against a dataset to running each step of a submitted request. A test module
named without a path is in `tests/core/pipeline/graph/`.

## Files under `<dataset>/.mosaic/`

`pipelines/<digest>.json` is a recipe (`recipe_store.py`, a leaf the rollup reads),
`pipelines/requests/<rid>.json` one submission of it and
`pipelines/computes/<rid>.json` the runs that submission computes (`store.py`).
`selections/<name>.json` is a saved selection, a frozen entry set that a save and a
delete write under the lock on `selections/.guard` (`core/selections.py`).
`runs/<execution_id>.jsonl` is a step attempt's run-log. `claims/` keeps the failure
records (`claims.py`), the one part of a step's status that is stored instead of derived
from artifacts. `drivers/<rid>.lease.json` is the lease of the process driving a
request, and `drivers/<rid>.log` the output of that driver and its steps
(`driver_lease.py`). `reconcile/renames.json` lists the run ids that `mosaic reconcile`
renamed (`rename_history.py`, outside this directory), and `reconcile/moves/` the moves
that it has not finished.

## Recipe and request

- A recipe names neither a resolved `run_id` nor an entry list. A submission's choices go
  in `Request` (`model.py`), and `submit_request` assigns every step its execution id and
  pins `step_versions` before anything runs (`test_pipeline_submit.py`).
- `plan_fingerprint` (`serialize.py`) is the digest of the dataset uuid and each step's
  `run_id`, target size, drift count and asked entries, then, when the plan reuses any
  run, a `.` and the sorted ids of the complete steps that have a run, as base64url of a
  JSON list. The digest leaves out `reason` and a step's status, finished flag and
  coverage count, so another request finishing a shared step keeps a reviewed
  fingerprint valid, while a run over part of the plan's own entries still changes it
  (`test_a_run_over_part_of_the_entries_changes_the_fingerprint`). A step is asked for
  the same entries and has the same `run_id` whether its run exists or not, so the
  digest cannot tell a removed run from a reused one. `plan_matches_fingerprint` is the
  one comparison: the digest must be equal and every step the reviewed fingerprint names
  as reused must still be complete, a subset check that accepts another request's
  progress (`test_another_recipe_finishing_a_shared_step_leaves_a_reviewed_fingerprint_valid`)
  and refuses a removed run
  (`test_a_reused_run_removed_after_review_is_a_conflict_and_writes_nothing`). Given
  `expect_plan`, `submit_request` and the MCP `submit_pipeline` compare it before
  writing either file and raise `PlanChanged`, a `conflict` and not a `RefusalReason`
  (`test_pipeline_plan_fingerprint.py`). The score plan's fingerprint is its own: a
  dry run or a moved plan compares it by equality, and any other score run leaves the
  comparison to `submit_request`'s subset check. A caller that tells one plan from
  another across calls compares `fingerprint_digest` and not the whole string, as the
  `plan_recipe` paging cursor does
  (`test_a_cursor_survives_another_request_finishing_a_step_the_plan_shares`).
- A bound step (`Request.bind`, `BoundRef`) is the run it names and is never executed
  (`test_pipeline_bind.py`). The plan gives it that `run_id` and storage and the status
  `bound` (`BOUND_STATUS`, in `COMPLETE_STATUSES`; `model.StepStatus` spells it flat
  because the `plan_recipe` output schema has no room for an `anyOf`), and its
  descendants resolve from it. `_bind_problems` refuses, at `bind.<id>`, an op step,
  a storage other than the step's own and a run the dataset does not hold, and at
  `bind` a key naming no step, quoted in the message alone because a refusal prints
  `where` as is. `execute_step` plans a bound step, so the same check refuses a bind
  that a request submitted before it holds, and otherwise records a cache hit of the
  pinned run (outcome `bound`). Both drivers call it in their own process and start no
  step process for one. `ancestors_of` and `descendants_of` take
  `cut=request.stand_ins`, the bound and pinned steps, so `pinned_parents`,
  `blocked_by` and the driver's GPU lease neither enter such a step nor walk past it,
  and it pins nothing: a failure above it does not reach the steps below.
  `request_rollup` reads it through `bound_attempt` unless its run-log records a
  refusal, so the verdict and a wait end. The held-out guard and `reach_findings`
  skip it, since it fits nothing.
  A step that no step which runs reads is `unread` (`topo.unread_steps`): every step
  below it is bound or unread in turn, and a step without children is read. Only
  `Request.bind` makes a step unread, since a pin keeps its inputs. `PlannedStep.unread`
  and the optional `unread` field of `PlannedStepFields` carry it, `asked` reads 0 on the
  wire, `computed_runs` leaves the step out, and `Plan.pending` and `Plan.is_complete`
  skip it. `execute_step` records it as a finished cache hit with no run id (outcome
  `unread`, `settle_step` state `unread`), and `run_request` and `run_pipeline` settle
  it in their own process and start no step process. `pinned_parents` pins nothing for
  it, and the plan exempts it from the checks of a step that runs
  (`test_pipeline_unread.py`).
- `submit_request` plans once, with the request it records before that has ids
  (`planning_request`: the binds, the variant and the pins), so the returned plan, its
  fingerprint and an MCP `plan_recipe` given the same choices agree. `plan_pipeline`
  also takes each choice as an argument, and an unset one falls back to the request's.
  Given `reviewed` (`ReviewedPlan`, the plan and the `InventoryCache.generation` it
  read), it records that plan and plans nothing again while no index has moved since,
  as the MCP `submit_pipeline` does after it reviews the plan
  (`tests/core/pipeline/graph/test_pipeline_submit.py`).
  The request records the runs that plan leaves to compute (`computed_runs`), which a
  bound step is not among, in `computes/<rid>.json` (`save_computes`), under
  `submission_lock` and before the request file. The request file gains no key, so an
  older mosaic still reads it.
  An empty list is a request that computes nothing, and no file is a request an older
  mosaic wrote. Nothing removes the file, and one whose request file is gone is never
  read. `open_duplicates` (`store.py`) returns the requests whose rollup verdict is
  `running` and that compute one of those runs, of any recipe: a run computed whole
  (`ComputedRun.whole`) over any entries, another where both sides' scopes and step
  scopes overlap pairwise. A request without the file is matched by recipe digest and
  `Scope.overlaps`. A duplicate names at most `DUPLICATE_STEP_SAMPLE` shared steps and
  counts the rest. A verdict of `orphaned`
  is not open, read as the status wires read it. `submit_request` reports them in
  `duplicates` and, given `refuse_duplicates`, raises `DuplicateRequest`, a
  `conflict`, before writing either file. The check runs after planning, with the
  write under `submission_lock` (`test_pipeline_duplicate_requests.py`). A request
  file that cannot be read is skipped with a warning, so one damaged file leaves
  submission available.
- `requests_matching` summarizes the `running` and `orphaned` requests of one recipe
  over an overlapping scope, which retirement reads. `PlanWire.open_requests` is
  `plan_open_requests` (`request.py`) over `requests_sharing` (`store.py`): the `running`
  requests of any recipe that `open_duplicates` finds for the plan's `computed_runs`, so
  a plan names the requests a submission then reports in `duplicates`, plus the
  `orphaned` requests of the plan's recipe over an overlapping scope. Each item keeps its
  `recipe_digest` and `verdict`. The list stays outside the fingerprint
  (`test_pipeline_duplicate_requests.py`, `test_pipeline_plan.py`). A request whose
  digest differs is matched by what its saved recipe digests to now, so a request saved
  under an earlier canonical form is still found.
- A step whose intended entries are all left out, as a request that proceeds without
  quarantined entries leaves them, is `emptied` (`plan._nothing_left`, the one
  predicate). Its identity stays unresolved, and `execute_step` records a finished cache
  hit with no run id (outcome `cached` over no entry) under `overwrite` and refit too.
  `pinned_parents` pins nothing from such an attempt, and `step_input_size` reads it as
  nothing to compute. A step that reads an emptied step through `inputs`, `tracks` or a
  params reference (`PlannedStep.data_parents`, not `after`) is refused `upstream_empty`
  (`step_preflight.emptied_parents`), also after its own quarantine narrows the plan,
  and `step_input_size` gives the same reason. No step runs while one it reads has no
  run (`refuse_unresolved_parents`, `parent_unrecorded`), since a reference to no run is
  read as the latest run of its storage. A pinned step serves its run below an emptied
  one. `submit_request` refuses a request scope that names what the dataset lacks and
  over which the plan has no entry (`request._refuse_unheld_scope`), unless the recipe
  holds a conversion step, whose raw files can add entries. A plan does not check names.
  An unset scope means every entry, so a step that has intended entries is never run
  under one (`PlannedStep.has_intended_entries`, checked in `step._run`).
  `planning_request`, and `plan_pipeline` given a scope, refuse an empty list, as
  `run_feature` does (`test_pipeline_partial_failure.py`).
- A step's `params` are normalized at parse (`canonical_params`, the RFC 8785 number
  rule), and `save_recipe` writes `canonical_recipe`, so the bytes on disk are what the
  name digests. `load_recipe_for_request` also accepts the digest of the saved document
  as written, so a request whose file an earlier canonical form wrote still loads. A
  defaulted field added to a recipe model moves every digest; old requests load through
  that rule. Do not delete a `pipelines/<digest>.json` that a request names
  (`test_pipeline_recipe.py`, `test_pipeline_step.py`).
- A `repeat` item (`expand.py`) is expanded by `Recipe`'s `before` validator, so every
  reader gets the expanded steps and the canonical form, the digest and the saved file
  hold no `repeat`. `read_recipe` expands first and places a structural fault at the
  expanded step's id, and a `repeat` fault at the declared step. `schema_version` did
  not move (`test_recipe_repeat.py`).
- `pipelines/<digest>.json` is written by `submit_request` and by the MCP's
  `patch_recipe`. `patch_recipe` (`patch.py`) edits the canonical expanded document, and
  `resolve_saved_recipe` (`saved.py`) reads a recipe named by digest, in either canonical
  form, or by a `name` one saved recipe has (`test_recipe_patch.py`).
- A cross-step reference is written at the site it substitutes. Do not add a stored
  `edges` array. `edges()` in `topo.py` derives one, and `after` is the one explicit list,
  for ordering only (`test_edges_are_derived_from_the_bodies_with_their_sites`). No
  rule restricts where an `after` edge goes.
- A `convert-labels` step is ordered after every op step that writes tracks
  (`TRACK_WRITING_OPS` in `topo.py`), unless that step references it, whatever its
  converter. `parents_of` adds those parents, so ordering, `ancestors_of`,
  `descendants_of` and `blocked_by` see them, and `edges()` does not list them. The
  list is a constant because a status read walks the graph and loads no registry
  (`tests/meta/test_status_imports.py`), and a meta test pins it to the registered ops
  that write tracks (`tests/meta/test_track_writing_ops_listed.py`). Like `after`, the
  parents carry no term in any identity
  (`tests/core/pipeline/graph/test_pipeline_label_order.py`).
- A params field typed as a `LabelsSource` is the `labels` reference site
  (`ReferenceKind`). A `{"step": ...}` there names a step whose declaration
  `writes_labels` (`convert-labels`): the field gets its label kind and
  `StepSpec.labels_run_id` pins the variant it writes, through the plan and
  `run_feature` (`test_pipeline_converting_graph.py`, `test_pipeline_validate.py`).
  `Request.labels_run_ids`, keyed by label kind, fills `StepSpec.labels_run_id` of a
  step whose built feature reads that one kind and whose spec has none, so a labels
  reference keeps the variant its conversion mints (`_request_labels_variant`). A
  step reading two kinds beside a name is a problem at `labels`. With no name, an
  entry of two labeled variants raises `AmbiguousLabelsVariant` while the step
  resolves its identity: the step is unresolved with a problem at `labels`, and the
  exception is kept in `Plan.ambiguous_labels`. `plan_pipeline` raises it as
  `variant_ambiguous` after the walk when `refuse` is set (`labels_variant_refusal`),
  and `_plan` raises it for its own step alone, so a step that reads no labels still
  runs. `save_request` leaves the key out when it is empty
  (`test_pipeline_label_variant_pin.py`).
  The reference may carry `remap`, `mask` and `behavior`, which the field's labels
  source takes beside the kind. A params reference is a `ParamsStepRef`; a step's
  `inputs` and `tracks` stay `StepRef`, which takes none of them, and a params
  reference to any other site is refused for carrying one.
- A params field typed as `CameraViews` is the `views` reference site. A
  `{"step": ..., "cameras": "all"}` there, or a list of cameras, names a feature
  step or an op that writes tracks, and becomes a mapping of camera to that
  camera's run or tracks variant (`resolve_step_spec`). `canonical_params` sorts
  a written list, so two orders are one recipe. A recipe read without a dataset
  has no camera, so `"all"` becomes a stand-in mapping (`types/views.py`)
  (`test_views_reference.py`).
- A feature that declares `Provides(view_columns=True)` writes the identity columns of
  its views and each other column of a view as `<column>__<camera>`
  (`_with_view_columns`, `columns.py`), and a step over views reads them by the form of
  each view (`viewed_sources`, `joined_cameras.py`): a feature step's output, the tracks
  of the converter behind an op step, the tables of a literal variant in a plan, and
  unknown columns for a literal run. Every camera (`"all"`) without a dataset is an
  unknown set of cameras, so its columns are unbounded. Symmetry is carried under the new
  names, and a symmetric family stays one only where no view holds anything else under
  its prefix. An `as-input` views step has the level of its first view. For a literal run
  of an `as-input` feature a plan follows the recorded inputs (`_recorded_view_levels`,
  `plan.py`). Without them the level is unknown: it refuses no join, in validation or in
  an editor's insert and input answers, and the inputs of known level are still compared
  (`_level_verdict`, `validate.py`). In a plan, a table without rows of a view's variant
  has the variant's columns, as the run fills it (`read_view_tracks`)
  (`test_views_columns.py`).
- Which fields are reference sites is decided by `_reference_site_of` in `resolve.py`,
  and `params_reference_site`, `run_reference_fields` (cleanup) and the catalog's
  `reference_fields` all read it. A feature field is a site only as a `Result` or
  `ArtifactSpec` (`result`), a `LabelsSource` (`labels`) or a `CameraViews` (`views`),
  and a `def:` field only as its `model: DefinitionModel` (`result`), the one reference
  a definition can hold; the bare `str` fields of both hold columns, modes, paths and
  text and are no site. Only an op's bare `str` field is the `identifier` site. It names
  a model, or a tracks variant in the field that `Op.tracks_reference` declares. A new
  `str` field of a feature changes nothing here; `test_run_reference_fields.py` pins the
  sites of every registered feature.
- `Op.tracks_reference` is read through `tracks_reference_field` (`resolve.py`). A step
  reference in that field gets the upstream's `tracks_variant`, and stays as written
  while the upstream has none, because `""` names real tables. Validation refuses one to
  a step that writes no tracks, as for a feature's `tracks`
  (`_tracks_reference_problems`). `source_table_problems`, `JoinedCameras` and
  `written_tracks.py` find an op's source through the same field. An op without the
  declaration gets none of these checks and takes the run id of the step it names
  (`test_pipeline_tracks_reference.py`, `tests/meta/test_tracks_reference_declared.py`).
  `resample-tracks` and `assign-identities` are not `scope_dependent`, since their params
  name the run. `assign-arenas` is, since its run id covers the arena layouts of its
  entries, and it has no id while its source has no row in scope.
- The `model` of a `def:` step typed `DefinitionModel | None` is a reference site that
  names a fit of the step's own definition (`definition_model_field`, `resolve.py`). A
  `{"step": ...}` there substitutes as a `Result` does, `{feature, run_id}` of the fit's
  storage, and takes no `pattern`, which validation refuses before the build
  (`_definition_model_reference_problems`). The step it names must write the storage of
  the referring step, be a fit and not an apply, and run the same version
  (`_definition_model_problems`, which also refuses literal params that name no run).
  Whether the run exists is the plan's question, asked of a bound or pinned fit through
  the lookups, and an unreachable link is a `link_unreachable` problem
  (`_definition_model_run_problems`, `plan.py`). The refusal texts are in
  `definitions/fit_run.py`, and a plan and a run word each case alike
  (`tests/core/pipeline/definitions/test_planning.py`).
- A `def:` step's run reference (a top-level `Result | None` field) is substituted as a
  built-in's `Result` field is, and the step waits for the one it names. Validation
  refuses a `{"step": ...}` there that names an op step
  (`_definition_op_reference_problems`), since an op does not write a feature table, and
  one that names a step without inputs or views
  (`_definition_entryless_reference_problems`). It also refuses literal params without a
  run id, and every reference of a step without inputs
  (`_definition_reference_problems`). Whether a named run exists is the plan's question,
  asked of a literal and of a bound or pinned step through the lookups
  (`_definition_reference_run_problems`, `plan.py`), where an unreachable link is a
  `link_unreachable` problem. A reference to a step the
  request runs is not checked. A literal does not add a dependency edge. A literal run
  id of another step of the request is therefore refused while that run does not exist.
  The texts and the check of the run are in `definitions/fit_run.py`.
- A built-in's `model` or `init_from` that names a step which applies a model is a
  validation problem (`_applied_model_problems`). A run id is the plan's question
  (`find_unusable_model`, `core/pipeline/applied_model.py`), which the plan asks before
  `resolve_references` pins, so that an unpinned reference over several fits, or whose
  latest run is an apply, is a problem and no `AmbiguousTrackLeaf` escapes. A fit that
  the recipe's own steps are still to write is not counted, so such a recipe is refused
  at the apply step. A `{"step": ...}` to a step neither bound nor pinned is
  not checked by the plan (`_models_to_fit`): the run it names is that step's to write,
  and a refusal would stop the fit that repairs a run root left without a model.
- A step's `scope` (`RecipeScope`, `model.py`) names split roles and sequence tags.
  `recipe_scopes.py` is the one place that resolves them, to groups or entries, and
  `plan_pipeline` calls it only for a plan with no `step_executions`. It skips a step
  that the caller scopes or that is held (`held_ids`). Everything after reads the merged
  step scopes. `submit_request` records `Plan.step_scopes` and the tag revision. A
  later plan of the request looks no name up, and `open_duplicates` compares the
  recorded scopes. The held-out guard reads today's roles on every plan. A step whose
  names do not resolve has no `run_id`, and neither have those below it. A caller's
  `<step>` scope replaces the recipe's and an empty one leaves the step no key, while
  `<step>@<camera>` narrows within it. `ScopeNotes` holds the cautions, outside the
  wire's fields and plan equality (`test_pipeline_recipe_scopes.py`).
- A new recipe key is left out of a dump while unset (`exclude_if`), as `scope` is, so
  `SCHEMA_VERSION` and every digest stay. The docs and `CHANGELOG.md` name the first
  version that reads it.
- `Request.step_scopes` narrows single steps, and `save_request` leaves the key out
  when it is empty, so such a request file reads in an older mosaic. A step's target
  is the plan's entries narrowed by its scope (`step_target`), and its identity,
  coverage, asked entries, stall and shortfall are measured over it. The fingerprint
  includes the step scopes only when there are any (`test_pipeline_step_scopes.py`).
- A request names a step that the plan expands per camera by the recipe's id or by
  `<step>@<camera>`. In `step_scopes` and in `refit` the recipe's id names every planned
  id of the step that is neither bound nor pinned. `<step>@<camera>` names one. With a
  scope under both, an id takes the entries that both select. In `bind` and `pins` a key
  names one run, so the recipe's id is a `Problem` at `bind.<id>` and a
  `pin_unknown_step` refusal.
- A bound or pinned step takes no step scope (`step_ids.held_ids`, the pins of an apply
  included), and the rule that a step stays within its inputs' entries does not apply to
  it. A key whose ids are all bound, or a `refit` key that names no step left to fit, is
  a `Problem`. A scope key whose ids are all bound or pinned, at least one of them
  pinned, is dropped from the plan and the request. A key that the caller wrote and that
  names a pinned id has a caution at `step_scopes.<key>`, except in a plan of a submitted
  request (`recipe_scopes.py`). A recipe `scope` alone has none, and a step whose every
  planned id is held loses its scope, its lookup problem and its cautions
  (`drop_served_scopes`, `test_pipeline_recipe_scopes.py`). Such a step leaves no tag
  revision behind, and a damaged tag table does not refuse the plan for it. In an apply
  only a bind spares a step the lookup, because an apply can pin a step's own id beside
  its ids per camera. An unread step is not
  refused for a scope that selects no entry or for the entries of its inputs, and has no
  run id when its identity covers its entries and its scope selects none
  (`test_pipeline_unread.py`). The request and
  `Plan.step_scopes` otherwise keep the keys as written, so read the scope of a step
  through `Plan.step_scope`, `Request.step_scope` or `step_scope_of`, and a refit
  through `id_is_named` (`step_ids.py`), never by its id. A scope that selects nothing is
  a `Problem` when it leaves every id it names without an entry, counted before a
  quarantine (`test_pipeline_camera_addressing.py`).
- `Request.selections` names the saved selection each scope came from (`""` for the
  request's scope, a step id for a step scope), for display. `scope` and `step_scopes`
  hold the resolved entries, and `plan_fingerprint` leaves the names out, so a selection
  replaced after a plan changes the asked entries and `expect_plan` raises
  `PlanChanged`. `save_request` leaves the key out when it is empty. A request made
  through a selection is a request file an older mosaic refuses, as it refuses one that
  records a cleanup, because `GraphModel` forbids an unknown key
  (`test_pipeline_submit.py`).
- `Request.pins` maps a step that fits over its scope (`fits` and `scope_dependent`)
  to a finished run of its storage (`pins.py`). `plan_pipeline` merges the pins over
  `recorded`, reads each pinned run from an unscoped inventory built once per plan, and
  reads the step complete over any scope when `pinned_run_complete` holds. The step is
  asked for no entries, and `execute_step` serves it from the cache under the pin, under
  `overwrite` too. A pinned step is exempt from the held-out guard, the reach check and
  the tracks variant check as a bound one is, a cleanup keeps a run another request pins
  (`_RunLabels.record`), and a step reading it through `inputs` is a `Problem` at
  `inputs`.
  `refuse_unusable_pins` raises a `pin_*` `StepRefused` after the walk, whatever
  `refuse` says, so `submit_request` writes nothing, and its plan and fingerprint are
  those a step makes. `save_request` leaves `pins` out when empty, and the fingerprint
  covers them only when there are any (`test_pipeline_pins.py`).
- `Request.refit` lists the feature steps to fit again under their run ids, by step id.
  A refit belongs to one request and is named there alone. A `Problem` at `refit` marks
  an unknown step id, a step that is not a feature step, a feature without recorded fit
  inputs (`records_fit_inputs`), or a step the request pins or binds. The plan marks
  each named step with a `RefitWire` whose `asked` is true, reads it incomplete, and
  asks for its whole target. `save_request` leaves `refit` out when empty. The
  fingerprint adds the sorted ids only when there are any, and adds a step's `refit` key
  only for a step whose fit is due a refit or asked for one. A plan without a refit
  keeps its fingerprint, and a plan reviewed before a fit drifted reads stale
  (`test_pipeline_plan_fingerprint.py`, `test_pipeline_plan.py`).
- A planned `def:` step's `StepSpec.feature` names the full digest of the version it
  resolved to (`resolve_step_spec`). `submit_request` records the digests of the bare
  `def:<name>` steps in `Request.definitions`, read off the plan it records and never
  resolved again, since a step naming a digest needs no pin, and reads `step_versions`
  off the planned specs. `execute_step` and `run_request` enter the dataset's definition
  scope with them as pins. A version made current after submit therefore changes no
  step. Planning, submitting, the live `Pipeline`, the detached driver, `execute_step`
  and `run_pipeline` run under `load=False`. Only a `def:` step's run loads code, its
  own definition's, when `_run` (`step.py`) builds the feature. `run_feature` loads
  nothing and reads a `def.` input's producer from the sidecar of the version its run
  recorded. A step therefore leaves every other definition of its recipe unimported.
  `save_request` leaves `definitions` out when empty
  (`tests/core/pipeline/definitions/test_planning.py`).
- `Request.applies_request_id` names a finished request whose fit the request applies
  (`apply.py`). `derive_applied_fit` locks every feature step that fits and sets no
  field of its `fitted_model_fields` (`fitting_steps`, `resolve.py`, beside
  `declared_fit`) and every step it reads (`ancestors_of`), refuses a locked step that
  differs from the named request's recipe in any field but `id` and `after`, params
  compared as written (a key restated at its default is a change), pins each locked
  step that fits over its scope to the run its attempt recorded, and takes the named
  request's tracks variant. A locked step whose reference is written `"cameras": "all"`
  is equal in both recipes for any cameras, so `plan_pipeline` also compares the cameras
  of its expansion with those that the named request's `step_executions` record for the
  referenced step, and refuses other ones, or a record of fewer than two,
  `apply_step_changed` (`refuse_other_cameras`). A submission makes that check, so a plan
  of a submitted request neither makes it nor reads the named request.
  `plan_pipeline` derives the fit only when given
  `applies_request_id` as an argument; given a request, it reads the recorded `pins`,
  `tracks_run_id` and `locked`, so a step's re-plan never reads the named request. `submit_request` derives once and records all four on the
  `Request` through `planning_request`. `pins` beside `applies_request_id` as arguments
  raises `ValueError`, which the CLI turns into a usage error and the MCP input models
  into an invalid argument before they call. `Plan.locked` fills
  `PlanWire.locked_steps`, outside the fingerprint, and `save_request` leaves
  `applies_request_id` and `locked` out when unset (`test_pipeline_apply.py`). The pins
  name planned ids, one for each camera that the named request fit, and the recipe's id
  for the entries of one camera, which a caller's own pin cannot name. A pin of an id that
  the plan lacks is dropped, and a locked fit without a pin is refused
  `apply_request_unfinished` (`refuse_unfitted_apply`, `test_pipeline_camera_run.py`).
- `plan_with_cleanup` (`cleanup.py`) is the one planner of superseded feature runs,
  which the CLI's `pipeline plan`, the MCP tools and `submit_request` share.
  `plan_cleanup` only reads: no lock, no write (`test_planning_a_cleanup_writes_nothing`
  in `test_pipeline_cleanup.py`). Its candidates are the other runs of the plan's
  feature storages and the runs of retired recipes (below), never tracks, models or
  another recipe's storages, and its rules, in the order they decide, are in the module
  docstring. Two recipes are versions of each other by digest, the current canonical one
  included, or by non-empty `name`. A run that a request of another recipe recorded or
  binds is kept as `recipe_uses` after that request's hold lapses
  (`test_a_run_another_recipe_recorded_is_kept_after_its_hold`). It does not import
  `FEATURES`; `run_reference_fields` in `resolve.py` answers for it.
- The steps of several cameras share a storage, so the coverage rules compare an entry of
  several cameras by camera (`CoveredCameras`, `covered_cameras.py`): the cameras of the
  tracks that a stored run recorded against those that `Plan.row_cameras` gives the
  steps. Tracks of unknown camera of such an entry are never covered, so the run is kept.
  An entry of one camera is compared without it (`test_pipeline_camera_cleanup.py`).
  The rows of a views step, and of every step below it, cover the cameras that its views
  name: of a planned one the union over its views' steps, variants or runs
  (`JoinedCameras.of`), of a stored one those that its record names, whatever the tracks
  rows hold now.
- A submission may **retire** saved recipes by digest (`retire`, `retirement.py`). The
  runs their requests wrote become candidates in any storage, and a retired request
  stops keeping them as `recipe_uses`; the runs it only found done or bound, and a run
  a feature attempt outside every request also names, keep their protection. A run in
  a storage no step names has no keeper, so `keeper_unresolved` and the coverage rules
  skip it (`test_pipeline_cleanup.py`, "retiring a recipe"). `_request_holds` detects a
  retired request before the version rules, so retiring a same-named earlier version
  works. `plan_with_cleanup` and `submit_request` validate the retirement and
  `plan_cleanup` never does, because `run_cleanup` calls it again with
  `CleanupSpec.retired` and a `created_at` cutoff, and a request of the recipe made
  after the cleaning request is not retired. A written run is one whose attempt names
  it, is not a full cache hit and ran in a process (`pid`), because a stalled or cached
  step records the run it found.
- A **standalone retirement** (`retire.py`) retires recipes without a submission.
  `plan_retirement` only reads and refuses no digest; a keeper that does not plan
  raises. A digest that is malformed, names no readable recipe (`recipe_unreadable`) or
  is a keeper's own `recipe_digest` (`keeper_recipe`) goes to
  `RetirementPlan.not_retired`. Its candidates are the runs the retired requests wrote,
  so a keeper's storages add none and the runs a keeper's plan expects are never
  candidates, where a submission's cleanup judges every other run of its plan's storages
  too. Keepers are planned with `refuse=False`, so an unresolved keeper step keeps its
  storage (`keeper_unresolved`). `judge_runs` is the judge `plan_cleanup` also calls,
  and `remove_approved_runs` the removal loop `run_cleanup` also calls, so nothing of
  the rules is copied. `RetirementPlan.planned_at` is the cutoff: a request of a retired
  recipe made after it is not retired. A keeper carries an optional `tag_revision`, the
  revision of the tag table its plan reads, which the CLI keeps from `--tag`, and an
  optional `tracks_run_id`, the tracks variant its steps read, which the CLI takes from
  `--tracks-run-id`. `plan_retirement` and `run_retirement` pass both to
  `plan_pipeline`. Each is left out of a dump when unset
  (`test_pipeline_retire_plan.py`). The tag revision enters `retirement_fingerprint`
  beside its keeper's `plan_digest`, and the variant enters through that digest. The
  keeper's reused steps stay out (`plan_digest`, not `plan_fingerprint`), so another
  request finishing one does not make a confirm stale
  (`test_a_keeper_step_finishing_in_full_leaves_the_fingerprint`). Without a variant a
  keeper over an entry of two variants is `keeper_unresolved`. `retirement_fingerprint`
  leaves out `planned_at`, sizes and the kept runs. `RetirementSpec` (`model.py`) is the
  approved form and the params of the `retire-recipes` op
  (`core/pipeline/retire_recipes.py`), which a worker receives, so a keeper's recipe
  travels as a document. `run_retirement` writes the op
  attempt's run-log and refuses a `ctx.run_log` of `None`. It enters
  `definition_scope(ds, load=False)` and holds `submission_lock`, the nearest thing to a
  dataset lock, over the replan and the judging alone, with a `RemovalWatch` guarding
  the removals. A run that left the candidates since the plan is kept as `absent` when
  its rows are gone, and as `no_longer_candidate` when the feature index still lists it,
  unless an attempt or a run that reads it keeps it with that reason. `retire-recipes`
  is in `EXCLUDED_KINDS`, so no recipe runs it (`test_pipeline_retire_plan.py`,
  `test_pipeline_retire_run.py`, `test_pipeline_retire_op.py`).
- `plan_fingerprint` covers the cleanup's policy and removable runs only when a plan
  was asked for a cleanup, so every other fingerprint is unchanged
  (`test_pipeline_plan_fingerprint.py`). Given a policy, `submit_request` needs
  `expect_plan` (`CleanupNeedsPlan`), refuses a managed dataset
  (`CleanupOnManagedDataset`), and records `Request.cleanup`: the approved runs less
  the submission's binds. `save_request` leaves the key out when it is `None`, and
  `cleanup.retired` out when it is empty, because an older mosaic cannot read a request
  file that has either. The fingerprint adds `cleanup.retire` only when something is
  retired.
- `reject_unless_valid` (`validate.py`) runs before the dataset is touched and reports
  every problem. It refuses an `overwrite` key in `params` (`OVERWRITE_PARAM`) and the
  `extract-frames` op (`EXCLUDED_KINDS`), as `test_pipeline_validate.py` checks.

## Planning

- `plan_pipeline` (`plan.py`) resolves every step in one topological walk and submits
  nothing. A `scope_dependent` step's entries come from `intended_scope` (`scope.py`).
  Unless the selector names entries, they are those of the tracks index, and for a
  recipe with a step that writes tracks from videos (`writes_tracks` and `reads_media`,
  executed, `convert_to_tracks` not off) also the videos of entries with no tracks table
  of any variant or camera (`tracked_entries`,
  `test_pipeline_new_video_scope.py`). An entry whose raw files are still to be converted
  has no table, so its video is one of them. A submitted request records the entries of
  its plan and those that its `convert-tracks` steps have yet to convert
  (`Request.submitted_entries`, where `Plan.video_tracking_steps` is not empty), and
  every plan of it takes them as the universe, a pending one once it is converted
  (`_with_conversions`). A video or export added later stays out whoever tracks or
  converts it, and an entry whose video or tracks are gone stays in, unless it has no
  video and its converted table is gone (`test_pipeline_request_videos.py`). The entries
  of a raw file that names no sequence are added whenever it was indexed, since only
  converting it lists them. A step of such a request never runs with an unset scope,
  which would cover every video (`has_intended_entries`). `submit_request` refuses a
  plan that tracks videos and covers no entry, unless the recipe converts tracks
  (`_refuse_nothing_to_track`). An older mosaic refuses a request file with the key.
- A plan refuses, at `tracks`, every executed feature step with no `tracks` reference
  when a conversion, of the recipe or run earlier, and a tracker both give an entry
  tracks (`_two_variant_problems`,
  `test_pipeline_two_variant_readers.py`), whatever the step order and the reader's step
  scope, since the reader's identity covers every entry's variant. Its remedies are a
  reference and, for entries of one camera, a step scope on the conversion, or a step
  scope on the tracker where the entry is converted already.
- A plan names a nameless video by its file's stem. `_as_indexed` hands a tracker or an
  `infer-*` op the key that the media index holds it under
  (`core/nameless_entries.py`), and `_part_camera_problems` refuses a scope that names
  some cameras under one key.
  `preprocess` keeps the stem, because it records the entries of its scope as given and a
  batch refuses a blank sequence (`test_pipeline_nameless_video.py`).
  A selector that names cameras resolves to its pairs, and `ResolvedScope.cameras_named`
  narrows the expansion to those cameras. `_op_scope` hands the named cameras to an op
  that declares `scope_camera = "narrows"` and pairs to every other. A camera that an
  entry does not list is a problem at `scope`. A step scope that names a camera is
  refused through the `Request` validator and a plan problem.
- `plan_pipeline` walks `CameraExpansion.recipe` (`cameras.py`) and reads the document
  only for its digest, its applied fit and `intended_scope`. An op step whose params are
  `MediaInputParams` with no `camera` is planned as `<step>@<camera>` for the entries of
  several cameras, and as the step itself for the entries of one. The steps that read it
  follow, except a step that reads several cameras through a `CameraViews` field
  (below). `expansion_targets` gives the entries of each id, among them an entry whose
  tracks are all of unknown camera, which `Plan.scope` leaves out. Read a step's entries
  through `step_target` and the plan's through `covered_entries`. `Plan.expansions` lists
  the planned ids of each expanded step. A request with `step_executions` is planned over
  the ids and the `camera_targets` that it recorded (`recorded_expansion`), and a camera
  indexed after the submission adds no step. An entry that the request itself would
  convert and that no planned id has is therefore a `Problem` at `scope` of a plan
  before the submission (`_unplanned_camera_problems`), as is a pending raw file that
  names no sequence, unless the step tracks and all media is planned. Its remedies are a
  conversion in an earlier request and a step scope that leaves the entry out. Where a
  feature step expands over tracks, an entry of several cameras stays out of the
  conversion itself, because its converted table names no camera and refuses every later
  plan. A step scope that leaves an id without an entry sets `emptied`, and a read of
  that id through a params field or a stacked input is a `Problem`
  (`test_pipeline_camera_fan_out.py`).
- A feature step reading `tracks` with no `tracks` reference, bind, pin or request
  variant expands likewise when an entry of several cameras holds two or more variants
  and those of all such entries are one per camera of one recipe (`camera_variants`,
  read through `unpinned_candidates`). `CameraExpansion.pinned_variants` gives the
  variant of each id, the bare one included, and `_plan_step` passes it as the step's
  `tracks_run_id`. An id with no one variant is in `CameraExpansion.unsettled`: its
  identity is unresolved, and the plan is refused `variant_ambiguous` or has a problem at
  `tracks`. The bare step's variant is that of the entries it covers after a quarantine
  and its step scope. A plan whose own entries hold no choice is judged over the whole
  index, which an unpinned read hashes, so a scope gives the run ids of the full plan. Any
  other choice between variants leaves the step unexpanded and refused.
- A step whose `CameraViews` field names a step with `cameras` reads several cameras and
  never expands. `expand_cameras` writes the reference with the step of the first camera
  and the explicit camera list, and adds the other cameras' steps to `after`, so each
  reference of a planned recipe names a planned step. Read the steps of a params
  reference through `referenced_step_ids`, and data parents through `data_parents`
  (`model.py`). A step below one with no planned id has none. A reference to fewer than
  two planned cameras or to an unplanned one, and another reference or media that would
  expand the step, are a `Problem` of the step (`CameraExpansion.refused_views`). It is
  planned with an unresolved identity, and `check_planned_steps` reports nothing more for
  it. The check runs where nothing expands too. `resolve.py` refuses to build a
  `CameraViews` field that still holds `"cameras": "all"`, which is also a valid mapping
  of two cameras (`test_pipeline_camera_views.py`).
- A views step, and every step that reads one entry by entry, at any depth, takes its
  entries from the steps of the cameras and not from the plan (`view_entry_sources`): any
  of them for the views step, all of them below it. A literal camera mapping reads no
  step, so its step keeps the plan's entries. These ids are in `Plan.expansion_targets`,
  and `Plan.expansion_awaited` gives each the unconverted entries of those steps.
- A plan asks each camera's step of a views reference for the entries of the views step
  that have the camera, those of the camera's step before step scopes
  (`_coverage_findings`), so a step scope that leaves one out is a problem at the field.
  Each other entry of the views step fails `view_missing` in the run, and
  `_view_camera_findings` says which of two it is. The media index lists no such camera
  for it: a caution in `Plan.view_cautions`. The index lists it and it has no tracks: a
  caution, and a problem of a views feature that depends on its scope, which would cover
  fewer entries than its run id names. The index is compared before the submission
  alone, so a camera indexed later refuses no running request. A scope that leaves out a
  camera that the index lists is the problem below, and one that it does not list gets the
  caution whether the scope names it or not (`test_views_coverage.py`).
- At its start a scope-dependent views step asks each camera's step for the views step's
  entries that have the camera, with those that a conversion above that camera's step has
  yet to convert and each unnamed raw file of one (`_view_targets`), and names the step
  with what it lacks. A run of a view is read as the run of an input
  (`_refuse_unread_runs`, `_reported_above`), and the variant that each camera's op wrote
  is checked against the predicted one (`_refuse_variant_disagreement`).
- `tracks_read` (`resolve.py`) lists what a planned feature step reads of the tracks: its
  `tracks` input, or the variants and runs of its views. The checks of schema families,
  track spaces, tracklets and tables that are not stored read it, and name the params
  field for a views step. A view over a run shows spaces only when the run is
  track-shaped, and the tracks behind it are read over the entries that its run holds,
  as in `build_manifest`. A view of a producer without an identity names nothing
  (`named_views`). The source figures of a views step are taken over all cameras of an
  entry, the bytes summed (`test_views_coverage.py`,
  `test_pipeline_plan_source_reads.py`).
- A literal camera mapping of a feature step that is not complete is judged in the plan
  by the rule of its run (`view_camera_refusal`, `core/pipeline/manifest.py`), as a
  `Problem` at the field (`_view_run_problems`). `validate` reads no dataset and reports
  none (`test_pipeline_camera_views.py`).
- A feature over views that declares `refused_individual_views`
  (`IndividualViewsRefusal`) has a `Problem` at the condition's params field when its
  run refuses every entry it computes for rows of individuals (`individual_views.py`).
  The level of a view alone does not decide it: the tracks behind the view must count
  ids, or a tracking op of the recipe must still be to write them. The table of a view
  over a feature run must have an identity column too, read from its footer where it is
  written, and else guaranteed by its declarations (`planned_columns`)
  (`test_individual_views.py`).
- A scope that names cameras and leaves out one that the views of a step name, of an
  entry of that step, is one problem at the field (`unread_view_problems`). A submitted
  request is not asked again. A step scope that leaves the entry out clears it. For a
  step that the recipe scopes, the remedies of these problems and cautions change the
  recipe's `scope` (`leaving_entries_out`), which a step scope would replace. So do the
  other camera and tracks-variant refusals that offer a step scope
  (`recipe_scope_remark`, `test_pipeline_recipe_scope_advice.py`).
- Cleanup reads the runs that a camera mapping in the params of any step names, op steps
  included (`_literal_reads`).
- `submit_request` keys `step_executions` and `step_versions` by the planned ids, and
  records in `camera_targets` the entries of `Plan.camera_targets` with those that the id
  awaits from a conversion (`expansion_awaited`), before any step scope. A step that only
  follows its parents records none.
- `request_recipe` (`cameras.py`) gives the steps that a submitted request runs, and
  returns the document itself when every recorded id is one of its steps. Read them there
  to order the steps of a request, to look one up by a recorded id or to walk its
  parents. `plan_pipeline`, the digest and `check_recipe` take the document. Recorded ids
  that are no expansion of it are refused as `recipe_invalid`
  (`RecordedExpansionUnreadable`, `test_pipeline_camera_run.py`).
- `recorded_variants` derives the same pins for a submitted request, which records no
  variant. `request_expansion` (`plan.py`) gives them to a step before it plans, for
  `refuse_mixed_schemas`. A
  quarantine keeps the pin, and an id whose recorded entries no longer share a variant is
  refused.
- `JoinedCameras` (`joined_cameras.py`) refuses a feature step that joins rows of two
  cameras of one entry, as a `Problem` at the first input that brings a second one. A
  row's camera is that of the tracks variant or the op step it comes from, of the inputs
  of the step it comes from, or, for a bound or pinned step, of the tracks that its stored
  run and the runs behind it recorded (`DriftReads.supplied_cameras`). A `tracks` input of
  a stored run is of one camera per entry: that of the table whose digest the row
  recorded, or unknown. A recipe that names both cameras itself is refused too. A params
  reference, an `after` and tracks of no known camera bring none. A step that reads such a
  step has the problem too.
- A definition's run reference joins no rows either, but its code may look the referred
  table up by frame. `JoinedCameras.reference_cautions` compares, per entry, the frame
  cameras of the referred step or run (`run_reference_fields` without `model`) with those
  of the step's inputs, and states a caution in `Plan.view_cautions` at `params.<field>`
  where both are known and differ. It states none for a bound or pinned reading step, a
  built-in feature or a side of unknown camera
  (`test_pipeline_camera_candidates.py`).
- A views step whose feature states on which camera's frames its rows are
  (`frame_camera`, `_views.py`) counts as of that camera in that check, and a stored run
  as of its `SuppliedCameras.frame_cameras`. The plan reads a planned step's camera from
  its params (`written_frame_camera`), so a step that cannot be built yet states it
  too. Two such inputs are judged: on one camera they join, on two they are refused
  (`test_views_frame_camera.py`).
- Any other views step pairs its cameras on purpose, so its rows, and those of every step
  below it, bring no camera to that check. They are on a frame axis of their own, which
  `apply_views` chose, so a step that joins them with rows or tracks of a known camera has
  a `Problem` at the later of the two inputs: "this step joins rows on different frame
  axes". Two inputs of such views steps are not judged, nor is a join with tracks of unknown
  camera. A planned views step is one that `_planned_views` (`plan.py`) finds by the type
  of its field. A bound or pinned step is on such an axis where a views run is behind its
  data inputs (`SuppliedCameras.over_views`, which counts views runs without a recorded
  frame camera), and where a stacked run lost the row and the inputs that could have
  supplied it differ on its frame axis. The records of the runs say so whatever rows
  they hold now, except where the folder or the readable `params.json` of the views run,
  or of a run between it and the bound run, is gone: then no record leads to the views,
  and the entry is of unknown camera, which a plan does not judge.
  `JoinedCameras.of` answers the coverage
  question alone, so no caller reads it as a join
  (`test_pipeline_camera_addressing.py`).
- A bind of `<step>@<camera>` to a run whose tracks are known to be of another camera is
  a `Problem` at `bind.<id>`, over the entries that the step covers
  (`JoinedCameras.of_served`, `test_pipeline_camera_addressing.py`). A pin is not
  checked, because cameras may share one fit.
- `Plan.untracked_cameras` holds the cameras of `DatasetInventory.untracked_cameras` that
  no step of a whole-dataset plan tracks, and a caution counts their entries
  (`test_pipeline_camera_candidates.py`).
- A `<step>@<camera>` that joins an expanded step has a `Problem` at `tracks` for each
  entry which that step covers and which holds no tracks of the camera.
- Tables that an op derives per camera, such as those of `resample-tracks`, are not camera
  variants, and a step reads them through a `tracks` reference.
- `tracks_camera_problems` reports a step, or a `convert-labels` step that
  `_op_reads_unpinned` names, that would read the table of another camera than its own or
  than the scope names, and a camera that the scope names of an entry with tracks of
  other cameras alone. A table of no known camera is read under any scope. A bound,
  pinned or unread step is exempt
  (`test_pipeline_camera_candidates.py`).
- `resolve_feature_identity` (`core/pipeline/run.py`) decides a step's `run_id` for the
  planner and the live `Pipeline` alike (`test_the_live_pipeline_and_the_planner_agree`).
- `Request.tracks_run_id` is the variant a feature step reading `tracks` without a
  `tracks` reference reads (`resolve_step_spec`), and the variant `intended_scope`
  measures the plan's entries against. A step with a `tracks` reference keeps its
  upstream's. `save_request` leaves the key out when it is `None`, and the fingerprint
  includes it only when it is set (`test_pipeline_plan_fingerprint.py`).
- `Request.tag_revision` is the revision of the dataset's tag table that every step
  reading it plans and runs with. `submit_request` resolves a passed reference once
  (`resolve_tag_ref`) before it plans, and otherwise records `Plan.tags_read`, the
  revision the plan read. A step passes it to `run_feature`. A table imported after the
  submit changes neither the run id of a step nor the tag values it reads.
  `plan_pipeline` and `plan_with_cleanup` also take `tag_revision` as an argument, which
  wins over the request's. A caller that plans without a request can name the revision
  this way. `pipeline verify` rebuilds each step from the revision its stored run
  recorded, and from the revision its plan read where the step has no stored run or its
  run records none. `save_request` leaves the key out when it is `None`
  (`test_pipeline_tag_revision.py`).
- `Request.scoring_revisions` is the revision of each scoring that a step reads without
  naming a `revision`, by the scoring's key in the `behavior` series. `submit_request`
  records the revisions it was given and, for each other such key, the one
  `Plan.scorings_read` records, and a step passes the record to `run_feature`. A revision
  saved after the submit changes neither the run id nor the labels. A key read from a
  `series_payloads` entry of the `behavior` series has no revision and is not recorded.
  `plan_pipeline` and `plan_with_cleanup` take `scoring_revisions` as an argument that
  wins over the request's. A keeper's `scoring_revisions` goes to `plan_pipeline` as its
  `tag_revision` does and joins `retirement_fingerprint`. Each is left out of a file
  while empty. A labels source with `revisions` that the step refuses, or whose input
  rows name no individual, is a problem at `params.<field>` of the step, and a revision
  not yet indexed leaves the step unresolved. The drift of a planned step follows the
  revision or payload it reads and not the latest revision (`_over_revisions_read`), so
  the plan over a payload and the plan after its write have one fingerprint
  (`test_pipeline_scoring_revisions.py`).
  A revision's links name one tracks variant, so a step whose inputs read two or more
  planned ones is also a problem at `params.<field>` before any run (`_PlannedVariants`),
  with the message that the run raises. A bound, pinned or unread step is not checked,
  and a part whose variant the plan does not know is not counted
  (`test_align_views_recipe.py`).
- `refuse_mixed_schemas` (`step_preflight.py`) runs in `plan_pipeline` before the walk
  when `refuse` is set, and in `execute_step` for the starting step alone (`only`). A
  step answers for the variant it reads and no other. With no variant, a feature step
  reading `tracks` with no `tracks` reference, no bind and no pin hashes every entry's
  variant, so over such a step both checks read the whole dataset whatever the scope,
  except for a step that its expansion pins to a variant, which `refuse_mixed_reads` asks:
  mixed families raise `schema_family_mismatch`, naming `tracks_run_id`
  (`--tracks-run-id`) and a `tracks` reference as the ways out, and an entry of two
  variants `variant_ambiguous`. Given a request variant, the family check reads it over
  the scope. With neither, and for a step that reads no tracks, such as a tracker or a
  converter, it asks nothing, so a recipe whose readers all carry a `tracks` reference
  plans over entries of two families. `refuse_mixed_reads` asks those readers once the
  plan has resolved their variants, in `plan_pipeline` (when `refuse` is set) and in
  `_plan` for the starting step: it reads each resolved variant over the step's target,
  and refuses a variant of two families, the one reading that stays refused. Under
  `refuse=False` the ambiguity stays a `Problem` at `tracks`, so a step recording its
  run keeps it
  (`_ambiguous_tracks_problem`, `test_pipeline_step.py`).
- `source_table_problems` (`source_refusals.py`) runs in `plan_pipeline` once the walk
  ends and reports what a row of storage `source` cannot serve: at `params.store`, a
  conversion that would keep no table and merges, or takes one of several sequences from
  a raw file; at the step, an op that opens stored table files (`Op.opens_tracks_files`,
  `Op.extra_tracks_entries`) over such a row or over the variant of a conversion step
  with `store: "source"`, and a step over a linked such row. A step is judged by the
  entries it still reads (`feature_reads`, `_op_reads`): a feature by the entries the
  plan asks it for, with their `overlap_frames` neighbors and the other members of a
  series read across a recording. An op that converts at the read is judged without the
  entries whose output its run holds, unless their sources moved. A label conversion is
  judged without the entries that the run keeps, by `label_entry_state`, the rule
  `convert_all_labels` shares (`Dataset.label_entries_to_convert`), so an entry whose
  label file changed, moved or lost its output, or that only a linked dataset holds, is
  judged. A done label conversion reads no table, and a done chained op opens its files
  again. A conversion step with `store: "table"` exempts the rows it makes again for the
  steps below it alone. It reads no raw file, only the indexes, the params and, for a
  label conversion, the label files. `assign-arenas` raises `SourceTableRefused` from
  `plan_identity`, which leaves the step unresolved and without a problem of its own, so
  this check words it. `resample-tracks` and `assign-identities` name their run from
  their params alone and read no row there, so such a step has its ids beside the
  problem of this check. A new op that opens a table file by its path overrides
  `opens_tracks_files` (`test_tracks_reads_through_reference.py`,
  `test_pipeline_plan_source_refusals.py`).
- `source_costs` (`source_reads.py`) runs after `source_table_problems` and fills
  `PlannedStep.unreachable`, `tracks_reads` and `converted_bytes` of the feature steps
  that read rows of storage `source`, or the variant of a conversion step with `store:
  "source"`. It reads no raw file and writes nothing. A plan without either makes no
  read of it. Its raw rows, conversion facts, converter lookups and one look per raw
  file are kept in `PlanReads`, and the looks run side by side. `tracks_reads` is a
  lower bound for one entry: the step's own read, a read per neighbor under
  `overlap_frames`, the members beside an entry for a feature whose `series_walk` is
  `"width"`, and one for a fit that the plan runs and whose run holds no fit record.
  `converted_bytes` is about, not at least: the rows times the widths of the recorded
  types, with 16 bytes for a type without a fixed width. A raw file that names no
  sequence counts only where no scope narrows the step's entries or the conversion.
  `select-frames` has no figures, because a converted row records no media frames and
  the op refuses each such entry from its row, before it converts it. A feature that
  reads a recording series declares `series_walk`, or its member reads are not counted.
  The figures are on `PlannedStepWire` only, and `source_cautions.py` states them as
  cautions, which is how `plan_recipe` carries them
  (`test_pipeline_plan_source_reads.py`).
- `track_space_refusals` (`step_preflight.py`) runs in `plan_pipeline` once the walk
  ends. For each feature step neither bound nor pinned, it reads the space of the
  tracks tables the step selects (`tracks_table_schemas`, `table_spaces`) and, for a
  step whose declaration `requires_track_shape`, `world_m` when a run it reads through
  `inputs` carries `Z` (`run_carries_z`) and the spaces of the tracks behind that run
  (`upstream_track_spaces`, the walk `build_manifest` makes), against
  `Declaration.track_spaces`. Each variant is read once per target
  (`variant_track_spaces`). A variant an op of the recipe mints, a parent run not on
  disk, an ambiguous entry and an unregistered schema whose rows record no space add
  nothing. Tables behind a stored run that cannot be read as one (mixed families, or a
  record that differs from the registered schema) make the step's refusal. Under `refuse` the
  first refused step raises `StepRefused("schema_family_mismatch")`. Otherwise each
  is a `Problem` at `inputs`, or at the params field of a views step, and its `TrackSpaceRefused` stays in
  `Plan.track_space_refusals`, outside the wire, the fingerprint and plan equality,
  and `_plan` (`step.py`) raises it at the step's start with the same reason, never
  `recipe_refused` (`test_pipeline_track_spaces.py`).
- A feature step that names `tracks` in `inputs`, whose declaration has `follows_ids`
  and that is neither bound nor pinned, is a `Problem` at `inputs` when
  `rows_without_tracklets` lists any entry it is asked for, in the variant it resolved,
  and the message names the variants of those rows. A blank cell, a step reading another
  step's output and a step that does not follow ids are not checked. A variant that an op
  of the same recipe mints has no rows yet, so the step's own plan at its start refuses it
  (`test_pipeline_plan_problems.py`).
- An op step's scope comes from the plan through `_op_scope`. An op with `scope_takes =
  "none"` is asked for no entry, and `check_scope_takes` (`core/pipeline/ops.py`) refuses
  a mismatch at plan time, a camera under `scope_camera = "refuses"` included. A
  `scope_dependent` step is asked for all of its scope and a
  scope-free one for the remainder (`_entries_for`, `test_pipeline_plan.py`). A
  `per_entry` op step is asked for its target less the entries that only a link covers
  (`ArtifactView.linked_only`), and an entry this dataset's own rows cover stays in
  scope (`test_plan_linked_coverage.py`).
- A `preprocess` step covers an entry when every camera that the variant's inventory
  record owes for it has a row and a file, in the plan and in the measurement after an
  attempt (`coverage_against`). An entry with some cameras written is short, and the
  step reads `partial` even when it covers no entry. `_refuse_empty_upstream` then
  refuses the step below it as a `coverage_shortfall`, which `allow_partial` answers,
  and not as `upstream_empty`. `is_stalled` compares the cameras of a variant. A camera
  that the recipe does not fit keeps its entry short
  (`test_plan_media_variant_coverage.py`).
- `_link_unreachable_problems` (`plan.py`) makes a `Problem` at `link_unreachable` for a
  step that is not complete when a link providing `LINKED_KIND` of its planned
  artifact's kind is unreachable, read from `Dataset.fresh_unreachable_links`
  (`lookup_order(kind, fresh=True)`, then `unreachable_links`). The lookup is fresh
  because a request run in one process plans every step on one dataset, which may keep
  a link that has since gone offline. Computing the step here would duplicate what the
  link holds. A step without a planned artifact, or whose kind no link provides, is not
  refused. Under `refuse` the problem raises `RecipeRefused`, and a step planned again
  at its start records `recipe_refused` while the other steps run
  (`test_pipeline_plan_problems.py`, `test_pipeline_step.py`).
  `linked_training_complete` also opens the models links again, so a link that goes
  offline after the step's plan raises `LinkUnreachableError` and the step records
  `link_unreachable`.
- An entry that every input of a feature run holds zero rows of is settled: the run
  writes no row and no output for it and owes none (`DriftReads.owes_nothing`,
  `index.py`). Zero rows is a tracks row that records a count of 0 beside its table, an
  upstream row that records 0 beside its output, or an upstream run the entry is settled
  for. The empty tables of a run that writes no rows under its params (`writes_no_rows`,
  an unmapped `global-tsne`) settle nothing (`_empty_by_params`). Those of a
  definition that sets `empty_output_when` do, because its sidecar does not record the
  attribute. A missing row, a blank count or a missing file settles nothing. A run that
  fits or depends on its scope settles nothing until it holds `fit_scope.json` or an
  index row, which is written after the fit. `_may_fit` builds the feature from
  `params.json` and counts one that cannot be built as fitting. A definition is built
  from its sidecar and counts only when it declares `fits`. The inventory and
  `run_coverage` count a settled entry as present, so the plan, `_measured` and the
  preflight read one answer, and `run_feature` finishes the run without it.
  `build_manifest` keeps such an entry in the scope of the run below
  (`_rowless_entries`), so its run id is the one planned. For a step that stacks its
  inputs, only the inputs that hold the entry are asked, and an entry that none holds
  is not settled. A run whose entries are all
  settled has no index row, and the inventory lists it from its `params.json`
  (`_rowless_runs`). A step that reads such a run reads no entry of it
  (`DriftReads.wrote_no_row_by_rule`). Which entries are settled is measured over the
  inputs of the reading dataset: a linked dataset's record joins the inventory without
  its settled entries. An entry whose load gave no rows, did not fail and holds no
  earlier output is not one the run computed, so it does not spare a run from
  `AllEntriesFailed`. An entry that a
  frame window or a pair filter empties is not
  settled, because no index shows it: `_measured` does not call the attempt stalled when
  every entry still missing is one it reported as having no rows, and the step stays
  `partial`. In `run_pipeline`, a step below that is not `scope_dependent` also takes
  as reported an entry that every input it reads either reported so or holds zero rows
  of (`_reported_above`, carried by `rowless_reports`). A queued step runs in a process
  of its own and knows only what its own attempt reported, so it stalls. A run whose
  every entry was so reported holds no row: `run_pipeline` reads it as holding no entry
  (`manifest.runs_without_rows`), and any other reader of its rows meets
  `RunHoldsNoRows`. `execute_step` refuses such a reader with `upstream_empty` before
  the attempt (`_refuse_unread_runs`), and a params lookup by entry, such as a pair
  filter, in `run_pipeline` too. A model or an artifact reference reads no rows and is
  not refused. A reader of rows cannot tell it from a run that lost every entry
  or has not written yet, since each recorded `params.json` and holds nothing
  (`test_pipeline_rowless.py`).
- A feature step reading `complete-but-drifted` with drifted entries in its target has
  drift work (`PlannedStep.drift_work`). It is not `is_complete`: it is pending,
  computed and asked for those entries (`_entries_for`), and `execute_step` calls
  `run_feature` without `overwrite`, which recomputes them under the same run id. A step
  below it shows drift once it recomputes, when it is planned again at its
  start. `has_complete_run` asks only whether a complete run exists, which `verify_plan`
  and `score_heldout` read. A bound or pinned step is served (`test_pipeline_run.py`).
  An entry that an input holds no rows for writes nothing, whether its load is empty
  or it fails with one of `EMPTY_INPUT_REFUSALS`, so it can keep the output of an
  earlier attempt. `run_feature` reports those entries (`job.report_empty_loads`).
  For one that holds rows, here or behind a link, the step raises `EarlierResultKept`
  inside its attempt, so its run-log reads `failed` in every driver. Under
  `allow_partial` or a subset it returns them as `StepOutcome.stale_entries`, with an
  `EarlierResultWarning`. A kept entry is not counted by backoff or quarantine, and a
  run that computed nothing raises no `AllEntriesFailed` when every entry it lost is
  kept. Do not decide this from drift: a step pinned to an earlier
  tag revision reads drifted and keeps its output rightly
  (`test_pipeline_stale_entry.py`, `test_pipeline_tag_revision.py`).
  A feature step that is not complete is asked for its drifted entries inside its target
  beside its missing ones (`_entries_for`), because `run_feature` serves or recomputes
  only the entries it is asked for. It has no drift work, and its reason stays
  `CoverageShort` once its parents are complete (`test_pipeline_plan.py`).
- An op that sets `compares_written_tables` (`resample-tracks`, `assign-arenas`,
  `assign-identities`) names, in `Op.stale_entries`, the tables of its variant whose
  source tables changed under a row that recorded the same composition. `_op_currency`
  asks it of a complete step and reads the step `complete-but-drifted` with those entries
  as drift work (`PlannedStep.currency_checked`), so a recipe runs the op, and the op's
  own reuse check writes those tables again. The op's reuse check and this hook share
  `chained_tracks.table_current`, which reads a row with no `table=` term (written before
  the term existed) as unknown: it matches while its first frame and, for `assign-arenas`,
  its earlier composition agree, so an upgrade rewrites no existing variant. The
  comparison digests every source table in full, once per process:
  `chained_tracks.open_table` keeps a digest while the open file's inode, size and
  `mtime_ns` hold, so a long-lived caller such as an API preview pays the read once and
  each `mosaic` command pays it again. A step that runs plans with
  `currency_of=(step_id,)`, so only the step's own start asks, and a queued recipe's
  later steps, each in a process of its own, read no source table. A run digests and
  reads each source table through one `open_table` handle, so a table that an upstream
  publish replaces between the two leaves the output built from the file whose digest it
  records. Any other op step is served whatever drift it
  reads (`test_assign_identities_op.py`, `test_assign_arenas.py`,
  `test_resample_tracks.py`).
- An entry that fails its feature's own `check_output` keeps a complete step from the
  cache. `graph/output_check.py` holds the rule: `step_failing_entries` names the
  covered entries that fail (an op, bound or pinned step, and a feature with no
  callable `check_output`, report none), and `asked_with_failing` adds them to what the
  step computes. `step.py` (`_cached` and the narrowed ask), `quarantine.py` (the
  `failing` keyword of `narrow_by_quarantine`) and `input_size.py` must agree through
  these two functions, so the queue sizes the job the attempt runs. A settle declines a
  step with failing entries (`not_attempted`, `entries_to_compute`) and writes nothing.
  A `def:` step is checked under `load=False` during a settle, so a settle imports no
  definition. Quarantined and excluded entries are never reported
  (`test_pipeline_step_output_check.py`).
- `_step_scope_problems` refuses a step scope naming no step, on an op that takes no
  scope, on a step whose ids are all bound, naming cameras, or selecting no entry, and a
  reader planned over entries a parent that it reads entry by entry is not: through
  `inputs`, `tracks`, the cameras of a views reference, or, for an op below a views step,
  the params field that names the tracks variant it reads (`_entry_parents`,
  `test_views_coverage.py`). An unread step is refused neither for selecting no entry,
  unless the request's scope alone leaves a conversion nothing to read, nor for its
  reads. A bound or pinned reader is not refused for its reads, and a key of pinned ids
  is dropped before the refusals. No step other than a conversion is refused for
  selecting no entry while a conversion defers the entries. Any other params reference
  and `after` carry no entry rule, so `refuse_shortfall` asks such a parent
  (`PlannedStep.status_parents`) only to be complete. A step that stacks its inputs
  (`ConsumerDecl.stacks_inputs`) is asked
  for the union of its `inputs` parents (`PlannedStep.stacked_parents`), because each
  entry comes from one of them (`test_a_stack_is_planned_over_the_union_of_its_inputs_and_no_more`).
  A problem for each refused reader stays at that reader. When its parent has a step
  scope, the message of every one of them names every step that reads entries outside
  it, found by a walk down the same reads that skips bound, pinned and unread steps and
  does not go on to a stacking reader. The first refused one in topological order carries
  the `step_entries` value and the `--step-scope` tokens: one mapping for the whole
  recipe, where each reader keeps its own scope intersected with the scope of every
  narrowed parent above it. They are left out when a scope names `entries`, an
  intersection is empty or they pass `MAX_SCOPE_SUGGESTION_CHARS`
  (`test_pipeline_step_scopes.py`). `core` builds both forms and the tests check they
  parse. A parent that the recipe's `scope` narrows adds nothing to them: its readers are
  told what to change in the recipe (`_recipe_advice`). So is a reader of a step that
  a recipe scope left without an entry (`_emptied_parent_problems`).
- `plan_pipeline` refuses a step that is `scope_dependent` and `fits`, both read off the
  built feature, when its target holds a group the manifest's `splits` gives the role
  `test` or `sealed` (`held_out_fit_problem`, `heldout.py`). It does so with no step scope
  too, and leaves `Plan.splits` for the whole-dataset caution to name. A scope-free fitter
  is not flagged, because its `templates` step is. A graph that converts first has no
  entries to check (`Plan.deferred_by`), so `deferred_fit_cautions` cautions each unscoped
  fitting step instead, and the step is refused when it runs. A scope that names a
  held-out group is refused by the plan already (`deferred_scope_problem`), the
  request's only when the step scope names no group. `refit_set` answers which
  steps a joining group would refit or only re-score, and `assume_added` reports it
  through cautions alone, since `PlanWire` has no room for a field. `refit_set` walks the
  document, so `step_facts` answers for the recipe step of an expansion too
  (`test_pipeline_held_out.py`, `tests/agent/mcp/test_plan_recipe_held_out.py`).
- `reach_findings` (`reach.py`) checks each `fits` step planned with `cv_unit="block"`
  that is not bound to a run: the `temporal_reach` of the steps above it, summed along a
  path of data edges (not `after`) with the maximum taken over paths, against its
  `cv_gap_frames`. The step's own reach is not counted, because a fold model trains on
  pieces cut out of the runs. A gap below a reach every step declares is a `Problem`. A
  step above that is `unknown` (declared, unbounded) or `undeclared` makes it a caution
  kept in `Plan.reach_cautions`, which `plan_wire` appends, so `PlanWire` gains no field,
  unless the gap is positive and covers the reach that is known. An op passes the reach
  above it through. The sequence unit is never checked. A step above an unresolved parent
  takes `fits` from its declaration and its reach from its own params (`recipe_reach`),
  so the first plan of a recipe is checked as the later ones are
  (`test_pipeline_temporal_reach.py`).
- `score_heldout` (`score.py`, `mosaic pipeline score`) scores a finished recipe on
  held-out data on a copy of the study, and never writes the study. It converts the new
  data with `convert_all_tracks` and `convert_all_labels` called with the params of the
  recipe's own convert steps, not by running those steps, because their plan counts
  converted entries as the target and reports them complete. It compares `Plan.run_ids` of
  the planned steps before and after the data joins, and runs nothing when one that fits
  moved or was not planned before: a step that learns nothing (`evaluate-labels`) moves
  too, since it covers the held-out entries, and is reported as a warning. Where the
  study holds videos without tracks outside the held-out data, the plans and the request
  name the other entries (`score._plan`, `test_pipeline_score_new_videos.py`). The
  train-only plan, the entries before the conversion and a digest of the held-out data
  and step scopes are saved in `scoring/state.json`, so a `reuse` still compares with
  it, counts what a failed first attempt converted, and refuses other inputs. The
  conversion also converts the study's own raw files without a table, so a new entry is
  held out only when the held-out tracks source claims its raw files
  (`_heldout_entries`), which a `reuse` works out again. It refuses an entry that the
  study had converted with a claimed file, one merged from claimed and other files, one
  made from a file that the study indexes, and one whose source cannot be told, and
  `_check_heldout_labels` refuses a held-out entry whose labels are from a file that the
  held-out labels source does not claim. A group
  selector takes entries of every variant, so `_heldout_scope` names a group only when
  all its tracked and media entries are held out
  (`test_pipeline_score_heldout_entries.py`). A held-out
  file is declared as a directory source matching its exact name, because the raw scans
  do not walk a `files` source. The module imports nothing from `behavior` and reads the
  report through `read_run_report` (`tests/cli/test_cli_pipeline_score.py`).
- `score_heldout` scores each camera of a recipe whose steps expand. The answers name
  steps of the recipe, and `_evaluations` reads the planned ids of each evaluation from
  `Plan.expansions`, less the `emptied` ones. An item of `ScoreResult.models` is one name
  and one camera, and no figure is over cameras, since they film the same animals.
  `ModelScore.camera` is absent from the dump for a step that does not expand, and `""`
  for the kept bare step of one that does (`test_pipeline_score_cameras.py`). The report
  files of a recipe without expanded steps are pinned by
  `tests/data/pipeline_score_report.json`. When the evaluations expand, a step error that
  `run_pipeline` handed to `on_step_error` is a warning and the finished evaluations are
  scored, less those that failed or are below a failed step, whose earlier run may be
  stale. Every other error of the run, and each step error of a recipe that does not
  expand, is raised.
- Labels name no camera, so `score_heldout` warns for each name of the answers with
  lined-up views behind a step, with the reference camera (`_reference_cameras`). The
  walk follows inputs and params references up to each feature that states
  `_frame_camera_param`. From a params value that names a run it follows the recorded
  `_output_frame_camera` of that run and of the runs upstream of it, fits included
  (`test_align_views_recipe.py`).
- A held-out entry that lacks a camera ends in one of two ways. An entry that no step
  over camera views is planned over, such as one of a single camera, is left out of the
  score of the other entries, and `_left_out_warning` names it. An entry that such a
  step has still to compute, missing or drifted, and that lacks a camera
  (`Plan.view_gaps`) fails `view_missing`. A drifted entry keeps its earlier rows,
  which are read. A step that reads a missing one and covers it is refused
  `coverage_shortfall`, which ends the scoring unless the evaluations expand per
  camera. A step whose every entry still to compute is such a gap fails as a
  whole (`AllEntriesFailed`), whether or not a step reads it (`_fail_as_a_whole`). A
  warning says that a score is lost only where one is (`_gaps_that_cost_scores`). The
  same rules cover an entry outside the held-out data, such as a training entry that an
  `allow_partial` run left short, because the scoring run computes what a step still
  lacks. An entry that the step has computed is reused, whatever cameras it has now, and
  is not warned of (`_gaps_to_compute`). A scoring has no `allow_partial` and sets the
  scope of its evaluations itself, so its warnings and refusals name neither
  (`test_align_views_recipe.py`).
- A step scope and the request's scope narrow a `convert-tracks` step, and the step's
  effective scope is what both select. `_scoped_conversion` resolves them as
  `resolve_op_scope` does, against the raw rows of the step's format
  (`Dataset.track_conversion_sources`) and not the media index, so the request scope of
  a dataset with no tracks, or of one whose tracks lack new entries, still converts its
  raw entries. `PlannedStep.selected_entries` holds the entries it selects among the
  rows that name a sequence, and `asked_of` returns it for a scoped conversion without
  reading `spec.entries`. `_op_scope` hands the op those entries, or the selector itself
  when a row of the format names no sequence. `takes_no_entries` answers false for an
  `entries_from_sources` op whose `spec.entries` is set, so `ComputedRun.whole` is false
  and `open_duplicates` compares scopes with `Scope.overlaps`. `conversion_remainder`
  measures within the scope, and counts an entry done by `conversion_is_done` under the
  step's `store`. `_step_scope_problems` refuses a step that the scopes leave nothing to
  read, at `scope` for the request scope alone and at `step_scopes.<id>` otherwise,
  naming the scope: none selects a row that names a sequence, and no file that names
  none can be read under them (`unnamed_file_selected`). The kind-level tests
  (`plans_without_scope`, `unscoped_writers`, the deferral guard in `_plan_step`) stay
  as they are (`test_pipeline_step_scopes.py`, `test_pipeline_duplicate_requests.py`).
- A writer of tracks that a recipe plans with no scope (`plans_without_scope`: `scope_takes =
  "none"` or `entries_from_sources`, as `convert-tracks` declares) does not make the media
  universe the target. On a dataset with no tracks, a graph holding one leaves its
  `scope_dependent` features and its scoped ops unresolved with an
  `IdentityUnresolved` naming the conversion; scope-free features keep their identity
  (`test_pipeline_converting_graph.py`). A plan over a dataset with no converted tracks and no
  converting step covers no entry, and its whole-dataset caution says to convert first
  (`_plan_cautions`, `tests/agent/mcp/test_dataset_tools.py`). A plan covering a dataset that holds
  tracks records what each of its `convert-tracks` steps adds to the tracks universe in
  `Plan.conversion_adds` (`ConversionAdds`, filled from the remainders `conversion_view` measures,
  so the raw index is read once per step), outside the fingerprint, the wire and plan equality, and
  the whole-dataset caution names it. A step whose artifact reads complete after its
  attempt is not stalled, and `_measured` measures a `convert-tracks` attempt through
  `conversion_view` too, so a step that writes entries outside the plan's scope, such as
  the second of two formats, is complete once every raw row of its format is converted
  (`test_pipeline_conversion_resume.py`). A held entry that a raw row of the format names
  is missing again when its row records a composition that differs from the raw source's
  now (a companion that appeared, vanished or changed, or an edit of the source, after a
  rescan), by `ConversionFacts.is_current`, the rule `convert_all_tracks` skips on, read
  once per plan through `Dataset.conversion_facts`. An entry no raw row of the format
  names is not compared, because its composition may come from another format's rows. A
  blank recorded or current composition is current, and the run id is unchanged
  (`test_pipeline_conversion_resume.py`).
- A `convert-labels` step is measured against the raw files its converter selects
  (`_label_conversion_view`, `label_conversion_remainder`). A selected file that no row of
  the labels variant names as its source with the checksum the raw row has now stands in the
  target, so a file scanned after the conversion, or edited in place since, reads the step
  partial and a run converts it. `label_source_state` is the comparison that
  `convert_all_labels` shares. A file that parses to no entry has no row, so the
  conversion records it with its checksum in the variant's `empty_sources.json`
  (`recorded_empty_label_sources`), and the plan holds it at that checksum. A step with no
  such file keeps the whole-variant lookup, because a variant covers the annotated entries
  and not the dataset's. Its stand-ins are not in `Plan.conversion_adds`
  (`tests/core/pipeline/graph/test_pipeline_conversion_resume.py`).
- `Plan.growth` (`GrowthNote`, `_growth_notes` in `plan.py`) is filled for a plan asked for
  no narrowing, from the inventory the plan already holds, so it adds no index read
  (`test_pipeline_plan_scale.py`). For each feature step neither bound nor pinned it names a
  finished run covering a non-empty, strict subset of the step's target: the step's own run for
  a scope-free step, the newest other run of its storage for a scope-dependent one whose own run
  does not exist yet. A run covers `RunParams.asked_scope()` united with its index rows, never
  `feature_run_target`, which returns the whole target for a run recorded `asked_all`.
  `_plan_cautions` words one caution naming five steps and counting the rest. It is outside the
  wire, the fingerprint and plan equality (`test_pipeline_plan.py`).

## Estimates

- `plan_estimates` (`estimates.py`) reads a finished plan and writes nothing, takes no
  lock and does not import a definition. A missing or broken file gives a reason and no
  error. Only a caller that asks calls it: a plan without it opens the same files and
  has the same JSON, and neither a submission nor the fingerprint covers an estimate
  (`test_plan_estimates.py`). `plan_wire(estimates=...)` places the figures and the
  cautions.
- A step that is complete, bound, pinned, unread or emptied gets no estimate. A step
  waits while a step reached through `data_parents` computes something, and then has no
  rows, calculated memory or time for its entries. `_memory_need` asks the feature's
  `memory_need` hook (`core/pipeline/memory_need.py`), and `_due_fit` says whether a run
  would fit (`test_plan_estimates_memory.py`).
- `last_run.py` picks the earlier attempt: finished, no cache hit and no probe, with an
  entry fitted or computed, of the feature version, and for a definition of the same
  digest. Its `params.json` records the step's frame range, time range, overlap and join
  (`RowsRead`), because footer rows do not show a filter and the params digest covers
  none of the four. A step that fits or depends on its scope finds candidates through
  `fit_scope.json` of the runs in its index, any other step through the first lines of
  the newest run-logs (`test_last_run.py`).
- The reads are bounded: `FILE_LIMIT` input files, `FIRST_LINE_LOGS` first lines,
  `LOGS_READ_PER_STORAGE` whole logs and `COUNTED_RUNS` counted runs per step, and
  `FIT_RUNS_READ` fit records per version. They are spent in plan order up to the last
  wanted step. A step therefore has the same figures and reasons on every page. A new
  limit is a count and not a time, because a time limit changes the answer from call to
  call.
- A `because` of a hook is a lowercase fragment without a final period, unless it starts
  with a name in its own spelling. The reasons of `estimates.py` have the same form,
  because the note of the CLI puts them inside a sentence.
- One call builds each manifest once (`ManifestMemo`, `input_size.py`). Its key holds
  every argument of `build_manifest` that a manifest reads: the inputs and whether they
  are track-shaped, the entries, the tracks variant, stacking, the join and the views. A
  new argument of `ManifestMemo.build` joins the key
  (`test_step_input_size.py`).

## Running a step

- `execute_step` (`step.py`) is the step body that `mosaic run --graph-request <rid>
  --step <id>` and `run_pipeline` (`run.py`) both call. Preflight, parent pinning and
  failure recording belong there and in no driver.
- `execute_step` fits a step that `Request.refit` names, whichever driver runs it. A
  driver builds its command line without the flag, and `step_argv` omits it. `mosaic run
  --graph-request --step --refit` runs a complete step again. A bound or pinned step is
  served instead. `mosaic run` refuses `--refit` with `--probe`, `--step-entries` and
  `--kind`. `overwrite` does not fit (`test_pipeline_request_driver.py`).
- A step re-plans its identity at its start. A `run_id` resolved at plan or submit
  time drives the preview, the estimate and the decision to enqueue. Execution and a
  downstream job's payload do not read it.
- `pinned_parents` pins every feature ancestor, immediate or not, to the `run_id` that
  its attempt's run-log recorded. Preflight checks an op parent by the tracks variant it
  produced (`variant_for_producer_run`). An ancestor with no run-log is a cache hit
  (`test_two_requests_on_one_dataset_each_bind_to_their_own_upstream`).
  In attempt mode a log that is not visible is waited for up to the visibility limit
  first (`wait_until`), and a log that still shows none is read as a cache hit
  (`tests/core/pipeline/test_attempt_mode_reads.py`).
- `mosaic run` finds the request from `--manifest`'s parent (`cli/run.py`). A second path
  flag would name a path that a queue cannot rewrite for another mount.
- A step declines by raising `StepRefused` (`core/pipeline/refusal.py`, published as
  `graph.StepRefused`), a `Refusal` naming a `RefusalReason` from the same module. A
  new reason is a wire addition. The attempt exits `REFUSED_EXIT_CODE` (65) with status
  `failed` (`test_the_cli_exits_with_the_reserved_code_on_a_refusal`).
- `allow_partial` answers only a coverage shortfall, from a short upstream of a
  `scope_dependent` step or from quarantined entries (`test_pipeline_partial_failure.py`).
- A conversion that lost an entry reads `partial`, and the plan's scope can lack it: the
  scope holds the entries that have a table, and those of videos without one only where
  the recipe tracks. `Plan.conversion_lost` keeps the entries each measured
  conversion has yet to convert (the remainder's `missing` less its stand-ins, from the
  remainder `conversion_view` already measured), and `Plan.conversion_unnamed` the
  groups of its pending files that name no sequence (`UnnamedFiles`). `refuse_shortfall`
  measures a `scope_dependent` step over its target, those entries and the stand-in of
  each such file that the step's scope could select (`unnamed_file_selected`), for the
  conversions it reads through its `inputs` and `tracks` parents
  (`_awaiting_conversion`), so the refusal names the file and `allow_partial`. An id of
  an expanded step awaits the entries whose indexed cameras give them to it
  (`expansion_awaited`), and the stand-in of every such file.
  `step_target` is unchanged, so a scope-free reader computes the entries that converted
  and its output arrives under the same run id once a later attempt converts the rest. A
  file that holds several sequences and loses only some of them keeps its table, so the
  remainder cannot see the lost sequence: its `entry_error` and the run's `partial`
  status report it, not coverage. A scope by sequences alone reads every such file, and
  one that holds no selected entry keeps its stand-in, so the reader is refused until
  `allow_partial`, as the conversion's own rerun is
  (`test_pipeline_partial_failure.py`).
- A step that runs after a batch's commit (`MOSAIC_AFTER_BATCHES`, `mosaic run
  --after-batch`) waits for it first (`await_parent_batches`, `parent_commits.py`):
  `_before_run`, `step_input_size` and so `settle_step` call it before they plan or
  measure. It reads the commit run-logs until each is visible and ended, gives a commit
  that read `failed` the visibility limit to show a newer `started`, verifies the
  highest generation of each index the commits reached and returns their
  `entries_dropped`. It then checks each commit's accounting (`_unaccounted`): an entry
  of the batch's expected record in the step's scope that the verified generation of
  each judged index holds no row of (for the entries the pair is owed for, as the
  attempts' `rows_in` declare), that the commit does not list, and that no attempt of
  the batch recorded `entry_error` or `no_row` is read as dropped with the reason
  `unaccounted` and named on standard error. The check is skipped for a batch with no
  record visible here, for a batch with an attempt whose run-log cannot be read here
  (named on standard error), and for a commit whose terminal event has no `expected`;
  `input-size` alone skips it, because it discards the entries, and `settle` runs it. A
  commit that did not finish, or a generation not visible within the limit, refuses
  `parent_uncommitted` under `allow_partial` too, since that flag answers a shortfall
  the parents reported. A commit names each run by the id it had then. The recorded
  ids of a feature index, a label index, the tracks index and a tracker's run index are
  therefore resolved through the rename history before they are looked up. Each returned
  entry names the present id, or `""` where the module docstring of `parent_commits.py`
  says that no id can be told. A history that is needed and does not read refuses
  `parent_uncommitted` with the state `rename_history_unreadable`. With
  `accounting=False` the recorded ids are returned and the history is not read.
  `preflight` reads the returned entries of a parent's own index
  and run as that parent's failed entries in `refuse_shortfall` (an entry with no index
  belongs to every parent whose run it names, and one with no run to every parent): a
  `scope_dependent` step refuses them unless it allows partial input, and a step
  computed per entry refuses the ones in its target by the same rule, whatever its
  parents' coverage says. Under `allow_partial` a step that runs records them in a
  `parents_dropped` event (`parents_dropped_in_scope`, `parents_dropped_for_job`). A
  sized step's own attempt also waits for the batches of its work rounds and of its
  probes (`work_round_batch`, `probe_batch` and their recognizers in `runlog.py`) and
  verifies their generations, and neither refuses nor records their dropped entries
  (`_await_parents`, `tests/core/pipeline/graph/test_parent_commits.py`,
  `test_child_drops.py`). A plain `mosaic run --feature` or `--kind` makes the same wait
  in `cli/run.py` and does not refuse: it prints the entries its scope selects
  (`dropped_in_scope`), records them in a `parents_dropped` event through
  `parents_dropped_for_job`, and lists them as `parents_dropped` in its payload (always
  present, empty for none), which reads `"status": "partial"` when any is listed. The
  run-log's fold counts each entry of a `parents_dropped` event once in
  `entries_failed`, so `mosaic status` and the queue read the run `partial` too, and no
  `entry_error` feeds a backoff or a quarantine for it
  (`tests/cli/test_cli_run_rows_batch.py`, `tests/core/test_runlog_readers.py`).
- An entry inside its backoff only narrows this attempt. An entry with `QUARANTINE_AFTER`
  failed attempts (`failures.py`) is quarantined and keeps the step back until
  `allow_partial` excludes it. Waiting does not exclude an entry
  (`test_pipeline_partial_failure.py`).
- An exclusion holds for the whole request and names no camera. Each step's own attempt
  records the entries that it is computed without in an `entries_excluded` event, right
  after `started`, whether it runs, is cached, is emptied or stalls. A subset records
  none. `_unheld_exclusions` in `step.py` alone decides which: the entries that the
  quarantine took from the step's target (`PlannedStep.excluded_entries`), without those
  that its run holds with a file and an index row (`PlannedStep.held_exclusions`). An
  entry that has drifted where drift is work, or whose table an op of
  `compares_written_tables` names as stale, stays listed and is no work of the step. So
  does an entry that a feature step excluded itself, but an op does not list its own
  exclusion of a current table. The view that gives a step its status leaves the
  quarantined entries out, so that a file of one without a row is no damage of the run.
  The run-log counts the last process's event in
  `entries_excluded`, without the entries that `entries_failed` counts. A `finished`
  attempt with either count reads `partial`, and so does its request. An `entry_error`
  of an earlier process hides no exclusion (`tests/core/test_runlog_readers.py`).
- Failure attempts per `(storage_name, run_id, group, sequence)` accumulate across
  resubmits, and exclusions belong to one request (`test_pipeline_failure_record.py`).
  Each failure and each exclusion is a file created once with an exclusive create and
  never rewritten: `claims/entries/<storage>/<run_id>/<entry key>.facts/<execution_id>.<n>.json`
  (and `steps/<storage>/<run_id>.facts/` for a step; the folder is the record file's name
  with `.json` replaced by `.facts`, so it never equals any record file), and
  `claims/exclusions/<request_id>/<step_id>.<execution_id>[.<n>].json`. A record is
  derived from its files: `attempts` counts the whole ones, and `not_before` is the
  backoff of that count from the failure with the latest recorded time. A clear removes
  the files it listed, so a failure recorded during it survives. A rename by
  `mosaic reconcile` moves the records of a feature run to the new id and removes the
  folders that it emptied (`move_failure_records`), and the count goes on. Exclusions do
  not move. The single files of
  earlier releases are read beside the new ones and a read never migrates them.
  A file that does not parse counts for nothing
  (`tests/core/pipeline/graph/test_failure_facts.py`).
- A subset run (`execute_step(subset=...)`, `subset.py`; `mosaic run --probe N` or
  `--step-entries`) computes some of a step's entries under an execution id other than
  the step's own. That id is a `ValueError`, and a usage error in the CLI, before
  anything is recorded. After `_plan` and before the bound and cached answers it refuses
  `subset_refused` with the `cause` `op_step`, `stand_in` (bound or pinned), `unread`,
  `refit` (a step `Request.refit` names, which fits over its whole attempt),
  `scope_dependent` or `outside_target`. A probe takes this attempt's entries after quarantine and backoff,
  the largest `count` (at most `MAX_PROBE_ENTRIES`, 5) by `by_rows`. A feature that is
  not process-capable computes at most `PROBE_THREAD_ENTRIES` (3), in `PROBE_WORKERS`
  threads behind the gate: one alone and one pair, measuring one worker's base. A
  process-capable feature asked for 5 runs two phases of one attempt (`phases` of
  `run_feature`): the largest 3 in threads, then the last 2 as a pair of two worker
  processes at `admission_margin=0`, both through `effective_parallel`. A probe of 4 or
  fewer runs threads only. The `probe` event lists the entries largest first. Its last
  two tokens are the process pair. A phase writes its levels, peak and worker bases in
  its final `resources` event. The attempt's thread levels and peak then read apart from
  its process ones. The fit, the process tree's memory and CPU and `admission_waits`
  span the attempt, and `peak_rss_bytes` does not fall below an earlier report's.
  `apply_wall_seconds` is the phase's. `rows_per_second` is the process pair's rows over
  the pair's apply time. The pair starts together, with no gate and no first entry
  alone, but the second loads just after the first. The process phase then reports a
  short level 1 beside level 2. On a host of one processor both phases run one entry at
  a time in threads, which `run_feature` takes as one phase. The levels and the peak
  then cover all five entries. The worker-base measure is dropped when the process pair
  runs in processes, and kept otherwise. A named subset takes the caller's settings.
  Both write a `probe` event and count failures as any attempt does. Status reads only
  the attempt the request assigned the step (`rollup._attempt`), whose run computes the
  remainder and serves the subset's entries from the cache
  (`test_pipeline_step_subset.py`).
- `step_input_size` (`input_size.py`) reports each entry's covariates and the step's
  `feature_version`, `emits`, `params_digest` and `params_default` beside its rows, for a
  step the plan refuses as well. The covariates come from `tracks_covariates`, which reads
  the tracks index once over the variants the step reads (`step_tracks_variants`: `None`
  is every variant, an empty set the unlabeled tables). An entry with no row or two
  candidate rows reads every covariate `None`
  (`tests/core/pipeline/graph/test_step_input_size.py`).
- `settle_step` (`settle.py`) sizes a step with `step_input_size`, then records a step
  that has nothing to compute through `execute_step(settle_only=True)`. A cancelled
  token raises right after the size read, so no report returns past a signal. The checks
  then run in this order: an op step, inputs not ready, entries to compute, an existing
  run-log of the step's execution id, the token again, then the attempt. The first four
  return `not_attempted` or `declined` before `execute_step` is called. A settle-only
  attempt answers `_bound` or `_cached` and raises `SettleDeclined` otherwise. A step
  that `Request.refit` names reads incomplete in its plan, and its settle declines
  `would_compute`. A settle given `refit` raises `ValueError`, as one given `overwrite`
  does. `SettleDeclined` is not a `Refusal`: it is raised before any run-log opens, and
  every `Refusal` of the attempt becomes one with reason `refused`. A settle calls
  neither `preflight`, a run nor `run_feature`. A refusal, a decline and a cancel leave
  every file as it was (`tests/core/pipeline/graph/test_step_settle.py`).
- A request is one-shot, and a driver does not drive one whose rollup has ended. A
  failed branch is not terminal while a sibling runs: `request_rollup` (`rollup.py`)
  reads a failed request with an unstarted step `running` while its driver lease file
  exists, live or not, unless every unstarted step is below a failed one
  (`blocked_by`, which the drivers share), and then `failed` at once. A recipe that
  does not read leaves it `running`. `request_verdict` reads neither the lease nor the
  recipe (`test_pipeline_step.py`, `tests/cli/test_cli_wait.py`).
- `status.py` builds `RunStatusWire` and `RequestStatusWire` from run-logs and driver
  leases. Their `partial`, `pending` and `orphaned` are derived words, and none joins
  `runlog.TERMINAL_STATUSES`. `orphaned` is a running request whose driver lease is
  stale and none of whose step processes may still run, or that has no lease and
  every one of whose started, unended steps is `dead` (`request_verdict_of`,
  `live_step_process`, `test_pipeline_status_wire.py`). A same-host pid counts only
  when its process began by the attempt's recorded start, which rules out a pid
  reused after a reboot.
- `request_status_wire` also waits (`wait_seconds`, at most `MAX_WAIT_SECONDS`): it
  reads the rollup every `WAIT_POLL_SECONDS` and returns when a step ended since the
  call began, or the request ended or reads `orphaned`. A request already in either
  state is returned at once, and `brief` lists the running, failed, cancelled and
  partial steps and the ones that ended in the wait, and counts the rest
  (`test_pipeline_status_wait.py`, which injects `sleep` and `monotonic`).
- `wait_for_requests` (`request_wait.py`, `mosaic wait`) reads several requests
  through that wait, a share of `MAX_WAIT_SECONDS` each per round, until any or all
  read other than `running`. `orphaned` ends it without joining `TERMINAL_STATUSES`
  (`test_request_wait.py`, which injects `sleep` and `monotonic`).
- `../process_liveness.py` is the one rule for whether an attempt's process may still
  run (`alive`, `unknown`, `dead`, `ended`): an earlier boot of this host, then a local
  pid, then ten declared intervals of silence. A job's `started` event declares the
  interval, and a thread in `JsonlRunLog` writes `alive` after each silent one.
  `liveness.py` applies that rule to a rollup step (`step_liveness`), and
  `may_still_run` keeps the pre-liveness answers for a run-log without an interval:
  `unknown` on another host may run, here it may not (`test_pipeline_liveness.py`).
  A stale lease of another host that names an unstarted step counts it running for
  the liveness window the request's run-logs declare (`lease_step_may_run`, the
  longest `liveness_interval` among them, `STALE_STEP_SECONDS` when none declares
  one), so a site that raises `MOSAIC_LIVENESS_INTERVAL_SECONDS` does not read a step
  dead early (`test_pipeline_driver_lease.py`). `lease_is_live` and
  `lease_step_may_run` judge a lease's pid only where `is_local(host, pid_ns)` holds,
  so a lease of another pid namespace is judged as one of another host.
- `run_request` (`run.py`) runs each unfinished step's `step_argv` as a process of its
  own session, with output to the driver log and never to inherited streams, and
  submits nothing. It skips a finished step, which makes running a request again a
  resume. A failed step ends the branch below it: its descendants are recorded `failed`
  with the error type `ParentFailed` (`PARENT_FAILED_TYPE`, reason `parent_failed`,
  as the mosaic-queue gate records it) and listed in `RequestRun.blocked`, and the
  other steps run. A `version_moved`, `recipe_missing` or `digest_mismatch` refusal,
  which every step would meet, ends the run. A saved recipe that `check_recipe` no
  longer accepts starts no step: `run_request` records every step without a terminal
  record `failed` with a `recipe_invalid` refusal (its `problems` detail has the shape of
  `recipe_refused`), and `execute_step` turns a `RecipeInvalid` at step start into the
  same refusal, which also ends a run of the other drivers
  (`test_pipeline_request_driver.py`, `test_pipeline_step.py`). A cancel forwards SIGTERM to the running
  step's group and records every step without a terminal record `cancelled`
  (`record_step_ended`). The rollup then closes.
  `start_detached_driver` reaps each driver it starts with a daemon waiter thread, so
  an exited driver leaves no zombie of a long-lived server
  (`test_pipeline_request_driver.py`).
  The driver deletes its lease when the request ends and keeps it when it raises
  (`test_pipeline_request_driver.py`, `test_pipeline_driver_lease.py`). The lease
  names the running step's process, which a killed driver leaves running in its own
  session, and a resume is refused while that process runs, even before it has
  written a run-log. A lease refresh that raises is reported and retried, and the
  driver stops with `LeaseNotRefreshed` before a step once its lease has gone
  unrefreshed for half the grace.
- `run_request` leases one GPU card to each step on a GPU lane (`step_lane`) through
  `core/pipeline/gpu_lease.py`. A GPU step takes no card when neither its run nor the
  run of any step above it (`ancestors_of`) is among the runs the submission recorded
  (`load_computes`), since they were all complete at submit. A step below a conversion
  has no run id at submit, so its ancestors decide, and a request without
  `computes/<rid>.json` leases one to every GPU step. The driver hands the lock's
  descriptor to the step's process and closes its own copy after `Popen`, so it holds no
  card. The step's `CUDA_VISIBLE_DEVICES` is narrowed to the card's UUID, and every
  other step keeps the driver's and loses the lease variables. With every allowed card
  held the driver waits, named in its lease (`gpu_wait_step`) and not in a status
  (`test_pipeline_request_driver_gpu.py`).
- `run_pipeline` (`run.py`) holds an `in_process` lease that names its own pid as the
  running step's, deletes it when the request ends, and keeps it after a shortfall
  until a later call in the same process takes it over. It catches an error of
  `execute_step` alone, and a lease error still stops it. A failure that the step's
  run-log records in this call ends the branch as in `run_request`, and a later call
  skips that branch when the step fails again. A raise with no recorded end, and a
  stall without `allow_partial`, leave the branch unrecorded and keep the lease, so
  the request resumes, unless every step left unrecorded sits below a recorded
  failure: the lease is then released and the request reads `failed`. It raises the
  first error after the other steps ran. A refusal that every step meets
  (`_REFUSALS_OF_EVERY_STEP`) ends the run at once and is raised in place of an earlier
  error. It stops before a step that a cancel recorded `cancelled`, and records its
  unended steps `cancelled` on `Cancelled` or `KeyboardInterrupt`
  (`test_pipeline_run.py`).
- A request's cleanup runs in its driver after every step finished, in `run_request`
  and `run_pipeline` alike (`run_cleanup`, `cleanup.py`), under the driver's lease; it
  records no step. It removes only the approved runs that are still removable. Before
  each removal it rereads the attempts that may still run or ended since it began, an
  attempt that has not named its run among them, and the requests submitted since
  (`RemovalWatch`), and it begins that watch before it judges the runs. It records every
  run in its own run-log (`kind` `feature-cleanup`). `request_rollup` reads `running` until that
  run-log ends, and a failed or cancelled cleanup leaves the verdict to the steps.
  `request_verdict` reads the steps alone, because mosaic-api calls it. A killed
  driver leaves the request `orphaned`, and a resume finishes the cleanup. A queue
  that dispatches steps runs no cleanup (`test_pipeline_cleanup_run.py`).
- `cancel_attempt` and `cancel_request` (`core/pipeline/cancel.py`) send SIGTERM to
  the pid that a run-log or a driver lease records. They record an attempt
  `cancelled` only when its process has exited or is provably `dead`, or when its
  step has not started and the request's driver has exited. A request with a live
  driver is cancelled through the driver alone, and an `in_process` one step by
  step. A process on another host is not signalled, and its request is left as it
  is unless liveness proves it gone or the caller passes `assume_exited`
  (`mosaic cancel --assume-exited`, CLI only), which is refused for a current
  heartbeat (`tests/core/pipeline/test_cancel.py`). `record_only` (`mosaic cancel
  --record-only`, CLI only) is for a copy, whose records name processes of the
  original: it signals and looks up no process, records every unended step and a due
  cleanup `cancelled`, and refuses while a record is recent by its time alone
  (`heartbeat_deadline`, `lease_deadline`, `lease_step_deadline`), which are the same
  windows that the pid-asking rules use for a process they cannot ask
  (`tests/core/project_file/test_copied_request.py`). Only a lease of this host and pid
  namespace names a pid to check here: a lease records `pid_ns` beside its host
  and pid, `process_liveness.is_local` decides, and a lease of another container
  that shares the host name is neither signalled nor judged by its pid, so cancel
  reports it as running elsewhere. A lease without `pid_ns`, written by an older
  mosaic, matches any namespace. A pid held by a process that began after the
  attempt's `started` record is reused and is not signalled. A queue that dispatches a
  request's steps holds no lease, so a step it starts after the cancel records its
  own ending after `cancelled`.
- `entry_errors_wire` (`entry_errors.py`) joins an attempt's `entry_error` events with
  the failure records keyed by its `target` and `run_id`. `held_back_by_quarantine`
  is true when any entity that the attempt lost is quarantined, listed or not. Every
  lost entity also leaves the run short for a `scope_dependent` consumer
  (`test_pipeline_entry_errors.py`).
- A request id is a ULID (`REQUEST_ID_PATTERN`, `store.py`). `request_path` and
  `computes_path` raise `RequestIdMalformed` for any other id, so an id cannot name a
  file outside `requests/`, and `load_request` reads a malformed id as no request.
  A request file whose `request_id` is not its file name does not read, because
  that id is joined into the computes and driver-lease paths. `request_ids` leaves
  out a file whose name is not a ULID, and cleanup still counts one as unreadable
  (`test_pipeline_request_ids.py`).
- `list_requests` (`store.py`) and `list_runs` (`mosaic.runlog`) sort file names, which
  are ULIDs, newest first, and read only the page that they return
  (`test_pipeline_request_listing.py`, `tests/core/test_runlog_readers.py`).
  `changed_since` keeps the records created, started or ended at or after an
  instant (`changed_at_or_after`). It skips a run-log last written before the
  instant, and `list_requests` then reads every request file.
- `__init__.py` binds every public name on access, and `status.py`, `store.py`,
  `claims.py`, `entry_errors.py`, `driver_lease.py`, `liveness.py`, `request_wait.py`,
  `retirement.py`, `saved.py`, `expand.py` and `patch.py` (which `agent/mcp/spec.py`
  imports), and `core/pipeline/gpu_lease.py`, import nothing that loads pandas, cv2, av
  or the feature library (`tests/meta/test_status_imports.py`). The editor wires in
  `wire.py` import the op registry and the inventory, which do.

## Declarations and the registries

- A `Declaration` (`compatibility.py`) holds an op's `scope_takes`, `scope_dependent`
  and `scope_camera`, which `resolve.py` reads from the op class. A feature keeps the
  empty defaults.
- `declared_fit` (`resolve.py`) answers `(fits, scope_dependent)` for a step without
  building its feature. A feature class whose `scope_dependent` is True may declare the
  static `scope_dependent_for(params)` (`NarrowsScopeDependence`,
  `core/pipeline/types/feature.py`), which narrows that answer by the params the step
  writes, built as `recipe_reach` builds them (`written_params.py`). A step reference is
  left out, and a rule that cannot be asked or that raises leaves True.
  `StepTypeDetail.scope_dependent` keeps the class value
  (`test_pipeline_fitting_steps.py`).
- Only `resolve.py` imports `FEATURES`, and only inside functions. Parsing, ordering,
  lane decisions and status views do not pay the feature-library import
  (`tests/meta/test_graph_imports.py`). Its import of `mosaic.tracking` is listed under
  [Upward imports](../../AGENTS.md#upward-imports).
- `builtin_declaration_catalog()` and `builtin_editor_catalog()` are built once per
  process, and a test that changes a registry or a prerequisite clears them.
  `declaration_catalog()` and `editor_catalog()` join them with the definitions of the
  definition scope in force (a `def:<name>` entry per definition, derived from its
  sidecar and cached with the declared class), on each call, and are the built-in
  catalogs under no scope and under a disabled one. `DeclarationCatalog.get` of a `def:`
  slug reads the scope at the lookup. A catalog handed to another caller therefore
  answers for that caller's dataset (`tests/core/pipeline/definitions/test_catalog.py`).
- `can_connect` and `can_join` (`compatibility.py`) answer from `declaration_catalog()`
  with no dataset. `can_join` refuses a join of mismatched entity granularity unless the
  consumer cross-joins (`alignment_verdict`, `CROSS_JOIN_FEATURES`), or expands
  individuals and reads a pair-level input 0 (`ConsumerDecl.expands_individuals`).
  `merged_input(widen=...)` then names the widened columns as the merge does.
- Where `can_join` allows a join, `join_problem`, `level_caution` and
  `subgroup_cautions` (`validate.py`) read the columns that the inputs declare.
  `_edge_problem` and the child check of `insert_candidates` call them. They fold the
  inputs left to right as `merged_input` does. At a position where no `ALIGN_COLS`
  column may be in both sides they read `fallback_join` over the guaranteed columns, the
  function the merge reads. `join_problem` refuses only what the run refuses for
  certain: an unidentified side that guarantees a summary key the other side cannot
  have, where the other side guarantees an `ID_COLS` column or a summary key. It is
  silent for an unbounded input, a shared alignment column or summary key that is only
  possible, and a side that only may be ineligible, and the run decides by rows.
  `level_caution` is the caution for an `as-input` step whose input 0 names nobody,
  or may name nobody, while a later input names individuals. `subgroup_cautions` is
  the caution for a producer that names nobody and sets `subgroup_col` where the merge
  joins by the entry: the run refuses the join where both sides have more than one
  row, so the plan only warns (`test_pipeline_compatibility.py`).
- A registered feature that sets `subgroup_col` has its `id1`, `id2` and
  `perspective` dropped from the recorded columns where they are only possible
  (`_column_problems`), so the join checks and every step below read a subgroup
  table without them. A definition's columns are left as they are
  (`test_pipeline_columns.py`).
- `StepRun.join` (`InputJoin`, `core/pipeline/input_join.py`) is a run argument beside
  the frame range and `overlap_frames`, and it enters a step's run identifier. It is
  left out of a dump while unset, which keeps every recipe digest
  (`tests/core/pipeline/graph/test_pipeline_golden.py`). `_join_problems`
  (`validate.py`) reports a problem at `run.join` from `join_refusal` (`loading.py`) for
  a step of one input, a stacking feature and the frame-only join, and `run_feature`
  raises `ValueError` with the same sentence. It also reports one from
  `widening_join_refusal` where the declared columns guarantee a position that widens
  individual rows onto pair rows (`widening_position`, `columns.py`). `run_feature` does
  not raise for that case. Each entry fails as `JoinRefused`, and the run ends
  `partial`. `plan.py`, the step runner, `verify.py` and the input-size estimate pass
  the declaration to `build_manifest` and the loads. `_collision_caution` is a caution
  at `inputs` where a params field names one column that two inputs may write
  (`column_holders`, `columns.py`). It is a caution because reading input 0's column is
  the documented rule (`test_pipeline_validate.py`).
- `_template_rows_problems` (`validate.py`) refuses a fit whose
  `fewest_template_rows` (`NeedsTemplateRows`) is above the `most_template_rows`
  (`BoundsTemplateRows`) of the step whose templates file a params reference names. A
  step with no hook, a literal run and another file of the step are not checked. The
  recipe is judged as written, and a request's `bind` is not read
  (`test_pipeline_validate.py`).
- `_series_overlap_problems` (`validate.py`) reports a problem at `run.overlap_frames` for
  a step whose built feature reads `series: "recording"` (`reads_recording_series`),
  in the sentence of `series_overlap_refusal` that `run_feature` raises
  (`test_pipeline_validate.py`, `test_series_context.py`).
- A step over views is refused in validation as its run would refuse it: each answer of
  `views_refusals` (`core/pipeline/_views.py`) is one problem with the run's sentence
  (`_views_refusal_problems`). `filter_*` and `overlap_frames` are at `run.<name>`, a
  `tracks` reference is at `tracks`, and `inputs` and `params.<field>` stay. A
  stand-in is no problem. `inputs` beside views is one problem, in the sentence of
  `inputs_beside_views`, and the rest of the step is checked without them
  (`_check_step`). An omitted `inputs` reads `["tracks"]`, because the stored form
  cannot tell it from a written one, so the problem says to write `"inputs": []`. A
  `tracks` reference of such a step is not also judged by the step that it names.
  `input_candidates` refuses every input of such a step and answers its requirements
  from its views. Such a step is judged by neither `_series_overlap_problems` nor
  `_time_filter_problems`. Its `requires` is checked against the columns of each view
  and not against a merged input (`_view_need_problems`): a column that a view cannot
  hold is a problem at the views field, and one it may hold or whose presence is
  unknown a caution. A view of a step that writes no rows is a problem at that field
  (`test_views_refused_options.py`).
- `merged_input` names the merged columns by `merge_step`, the merge's own decision. A
  summary key that both sides have is one column, and one that a side alone has keeps
  its name, so no possible set holds `<key>__<position>`. A cross-join consumer
  numbers it (`cross_join=`). The tracks may hold `arena`, which `tracks_provides`
  lists from each schema's `optional_text`, so validation, the plan and
  `may_share_summary_key` read one answer (`test_pipeline_columns.py`).
- A feature step that names the step writing its tracks (`tracks`) reads that step's
  columns where the chain of explicit references ends at a `convert-tracks` step
  (`written_tracks.py`, `_Walk.tracks_of`): the converter's declared schema guarantees
  its required columns, and `TrackConverter.writes_keypoints` its `pose` families. The
  chain passes only through `resample-tracks`, `assign-arenas` and `assign-identities` by
  the step reference in their `Op.tracks_reference` field. The three are a private set
  beside `TRACK_WRITING_OPS` and not an `Op` declaration. A step with no `tracks`, or a
  broken chain, reads `tracks_columns`, and a plan's measured columns win
  (`test_pipeline_columns.py`).
- A feature declares `requires` and `provides` with the references of
  `core/pipeline/column_contract.py`. Validation checks them with no dataset
  (`columns.py`), the plan against the tracks parquet footers, and `run_feature` per
  entry (`MissingInputColumns`). Each registered feature declares both
  (`tests/behavior/feature_library/test_column_contract_conformance.py`). An empty
  `Provides()` (`Provides.is_empty`) declares a feature that writes only a sample, and
  its table for each entry is empty. A class that sets `empty_output_when` writes empty
  tables under the params that meet its condition (`writes_no_rows`), and a definition
  is planned as if it had not set it, because its record does not hold the attribute.
  Validation refuses such a step as an input (`_empty_input_problems`), and refuses a
  params reference to it in a field that holds a `Result` or a `CameraViews`
  (`_unwritten_reference_problems`, `test_pipeline_validate.py`). `run_feature` applies
  the same test to the recorded params of each run it reads per entry, before it writes
  a run root (`InputWritesNoColumns`, `test_pipeline_run.py`). An `ArtifactSpec` and a
  `DefinitionModel` read a file of the run root, and are accepted.
- `_tag_key_problems` (`validate.py`) checks a step that reads tags (`ReadsTags`)
  against its merged input: a field whose output column is one that `provides` copies
  (`copied_columns`, the `kept` entries) and outside `TagRead.writes` is a problem where
  the input guarantees the column, also over an unbounded set, and a caution where it
  may have it, and an unbounded set that does not guarantee it draws none. `apply`
  refuses the same names at run time. A name in `writes` is left to `tag_read_problems`,
  and a definition under a `load=False` scope has no `tag_read`
  (`test_pipeline_tag_revision.py`).
- `providers_of` (`columns.py`) names the inputs that would supply a missing column,
  for `input_candidates` and the problem message. It leaves out an input the step
  cannot read (`can_connect`), and a feature whose `Declaration.track_spaces` is
  disjoint from the step's when both read tracks: one recipe's tracks are in one space.
  A step that reads only features is offered providers in every space
  (`test_pipeline_columns.py`).
- A feature's `prerequisites` (`mosaic/optional_dependency.py`) are evaluated once per
  process, without importing, into `Declaration.unavailable`. Validation, the plan and
  `attach_candidates` refuse with that sentence (`test_pipeline_availability.py`).
- A prerequisite that implements `RestrictedUse` supplies `CatalogEntry.license_note`,
  which the catalog lists whether the prerequisite is met or not. `kpms` declares one.
  `catalog_index` summarizes the editor catalog without params schemas, and
  `describe_step_type` returns one entry whole (`test_pipeline_catalog_index.py`).
- `CatalogEntry.ground_truth_fields` lists the fields whose type takes the
  `GroundTruthLabelsSource` class itself, which leaves out the subclass
  `PredictionsLabelsSource`. `needs_ground_truth` marks an entry with such a required
  field whose only form it is, or a `LabeledTemplatesRef` field. A field that also
  accepts `None` does not (`event-response`, `probability-ensemble`). mosaic-app hides
  that form and leaves those entries out of its picker
  (`test_the_catalog_flags_each_field_and_entry_of_ground_truth_labels`).
- `CatalogEntry.revision_fields` lists every field of `ground_truth_fields` of a class
  that declares `behavior` in `consumed_roots`, and none of any other. A definition
  lists none, because it cannot type a field `GroundTruthLabelsSource`. An editor
  offers the revisions form on those fields alone (`test_catalog_revision_fields.py`).
- `step_type_detail` extends an index row with one `ParamRow` per wired params
  field, nested models as dotted paths, and gives the compacted schema only under
  `detail="schema"`. Unwired fields stay in that schema and on the reference pages.
  A row carries its field's descriptive name, read off the schema key, and in
  `help_card` the help card that covers it (`help_cards_of`, `parameter_help.py`), and
  leaves either out of a dump when there is none. The CLI and the MCP print the detail,
  and mosaic-api reads `CatalogEntry` and `EditorCatalog`, which `step_type_detail`
  leaves unchanged (`test_pipeline_step_type_detail.py`).
- `read_help_cards` (`parameter_help.py`) joins each help card of
  `mosaic.core.help_cards` to the unit, default and `required` of its parameters,
  read from the params schema through `param_fields`, the walk that `param_rows`
  builds its rows from. `test_pipeline_parameter_help.py` checks that every card
  names parameters of the catalog and records the default of each.
- `param_table.py` reads rows off a JSON Schema with the standard library only,
  because `agent/mcp/spec.py` imports its schema walker. The docs generator
  renders its parameter tables with the same helpers and Markdown markup, so a
  change there must keep `scripts/gen_docs_reference.py --check` passing.
