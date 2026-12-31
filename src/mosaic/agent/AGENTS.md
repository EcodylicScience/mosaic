# mosaic.agent

This package serves the agents of mosaic's users. `SKILL.md` is the guide that
`mosaic agent guide` prints, `consolidate-into-mosaic.md` is the skill for keeping a
finished analysis in a dataset, and `__init__.py` installs both into a project. `mcp/` is
the MCP server behind `mosaic agent serve`. The user documentation is
`docs/agents.md`.

## Layering

- `mosaic.agent` is an adapter beside `mosaic.cli`. It imports `core`, `behavior` and
  `tracking`. A module under those three does not import it
  (`tests/meta/test_agent_layering.py`).
- `mcp/spec.py` declares the tool contract. It imports neither the MCP SDK, pandas,
  cv2, av, `mosaic.behavior` nor `mosaic.tracking`. A server outside this repository
  can then import it. An output model from a module beyond that budget is named by a
  `ModelRef` and imported on use (`tests/agent/mcp/test_tool_spec.py`).
- `mcp/_binding.py` is the one module that imports the SDK. `mcp/server.py` loads
  `MCP_SDK` before importing it, which names the `mcp` extra when the SDK is absent
  (`tests/agent/mcp/test_mcp_extra.py`). The modules beside the server leave the SDK
  unloaded.
- `mcp/local.py` imports the library inside the methods that use it. Building a
  `LocalBackend` loads neither pandas nor the feature library.

## Tool contract

- `TOOLS` in `spec.py` declares each tool once, and a backend answers it through the
  `ToolBackend` method of the same name. The set contains at most 16 tools
  (`tests/meta/test_shared_tool_cap.py`), and each schema stays under
  `MAX_SCHEMA_BYTES`, 10040 bytes of compact JSON.
- A tool wraps a library function and its wire model, which live beside their concept
  with a CLI verb printing the same model under `--json`. Compute in the library and
  keep the adapter to addressing, paging and the confirmation gate.
- A failure returns the error envelope (`core/pipeline/error_envelope.py`). Dataset
  content (notes, tags, names, error text) is returned in typed fields only.
- `plan_recipe` calls `plan_estimates` only when `estimate` is true, outside the cache
  lock. The first page estimates every step, so that it holds every memory caution. A
  later page estimates its own steps, with the figures that the first page was based
  on. `submit_pipeline` computes none
  (`tests/agent/mcp/test_plan_recipe_estimate.py`).
- `get_inventory` returns `InventoryPage` (`mcp/outputs.py`), which counts the two
  camera summaries of `InventoryWire` and names `CAMERA_SUMMARY_SAMPLE` entries of
  each, none for a `ref`, since `limit`, `status_not` and `ref` do not narrow them.
  The `inventory` resource and `mosaic inventory --json` keep both lists whole.
- `call_tool` refuses a read tool's result above `MAX_RESULT_CHARS` with
  `result_too_large`, naming `request.narrowing(spec.narrowing)`, less a flag the call
  already set true. `ToolInput.narrowing` returns the static list unless an input
  overrides it: `preview_output` names `columns`, `max_columns` and `limit` in `entry`
  mode and `where`, `columns` and `by` in `summary` mode.
  `ToolInput.whole_result_advice` adds the route that returns a result whole, which
  `PreviewOutputInput` overrides in `summary` mode to name the CLI and Python. A write
  tool's result is returned whatever its size, unless `ToolInput.reads_only` says the
  call reads, as `ManageDatasetInput` does for `list_sequence_tags`. A new argument
  that shrinks a result joins its tool's `narrowing`, and a new `limit` must
  (`test_every_tool_with_a_limit_names_it_among_its_narrowing`).
- A tool has one output model, except `preview_output`, whose `PreviewOutput`
  (`core/pipeline/run_summary.py`) is the `anyOf` of `ArtifactPreview` and
  `RunSummaryWire` under `"type": "object"`. The backend returns the member, and the
  required fields tell them apart.
- `ToolSpec.always_load` becomes the tool's `anthropic/alwaysLoad` meta in
  `_binding.py`. A success returns the summary, the output as JSON text, and the
  structured content.
- A step type's projection (`step_type_detail`, `param_rows`) lives in `graph/`, and
  `mosaic features describe` and `mosaic pipeline catalog <name>` print it. Each step
  type's detail stays under `MAX_STEP_TYPE_DETAIL_CHARS`, which a test measures over
  the catalog, so a new feature or op with a large params model must fit it.
- `submit_pipeline`, `cancel_request` and `manage_dataset` are the tools that change
  a dataset, and each declares `confirm_when`. `patch_recipe` writes only a content-addressed
  recipe file through `save_recipe`, is idempotent, asks nothing and is refused on a
  managed dataset. No tool takes `overwrite` (`test_tool_spec.py`).
- A recipe argument is a document, a saved recipe named `{"digest": ...}` or
  `{"saved": ...}` (`graph/saved.py`), or a file named `{"path": ...}`.
  `LocalBackend._recipe` resolves each, so a tool that takes a recipe takes a `dataset`
  for a saved one. A path is confined to the operator's `recipe_roots` by
  `confined_path` (`dataset_tools.py`) and read by `read_json_file`
  (`graph/recipe_file.py`), once per call, and a submission saves what it read by
  digest (`test_recipe_references.py`). Without roots it is refused.
- The confirmation conditions are the ones `test_tool_spec.py` pins. A whole-dataset
  or large plan is a `PlanWire.cautions` entry, not a condition. In `_binding.py` an
  elicitation's `cancel` is `confirmation_unanswered` and a decline or an unticked
  accept is `confirmation_declined`.
- A confirmation question ends in the line
  `[mosaic-confirm tool=<tool> conditions=<a>,<b>]` (`spec.confirmation_tag`), which
  `read_confirmation_tag` and operators' Claude Code hooks (`mosaic agent
  confirm-hook`) parse. Changing its grammar is a contract change. Finding text is
  put on one line, and a finding quotes dataset content with `repr`, so nothing in a
  dataset can forge the tag. `confirm_hook` answers a confirmation whose tag it cannot
  read with its fallback, as it answers an unapproved one (`test_confirm_hook.py`).
- `get_request_status` waits when given `wait_seconds`, at most `MAX_WAIT_SECONDS`.
  `request_status_wire` polls the run-logs, and `LocalBackend` blocks on the worker
  thread that `_binding._run_tool` gives each call, never on the event loop, and holds
  no dataset lock while it waits. `brief` shrinks the result, defaults to true and is
  among the tool's `narrowing`, which a refusal leaves out once `brief` is true.
  `wait_seconds` delays the result and is not among them
  (`test_mcp_server.py`, `test_mcp_stdio.py`, `test_tool_spec.py`).
- A run's report is a resource, not a tool: a feature declaring `report_file` has it
  served at `.../artifacts/feature/{name}/{run_id}/report` through
  `read_run_report`. A table a run declares in `run_tables` has its bounded preview at
  `.../artifacts/feature/{name}/{run_id}/tables/{table}{?limit}` through
  `preview_run_table`, and only a declared table, read from the declaration of the
  version that wrote the run.
- `manage_dataset` (`dataset_tools.py`, `LocalBackend._manage_dataset`) creates a
  dataset inside the operator's `dataset_roots` and declares a source inside its
  `source_roots`, each path resolved through links and `..`. It writes the manifest
  only through `Dataset.declare_scan_source`, `undeclare_scan_source` and
  `update_tags`, which take the manifest's lock, and never `splits`. It also writes the
  tags series: `import_sequence_tags` reads a CSV inside `source_roots` or
  `recipe_roots` (`confined_file`; a tags table is written by the analysis author, not
  raw data, so a server with read-only sources keeps its client's CSV in a recipe root),
  asks `replace_sequence_tags` when `replace` removes tags, and is refused on a managed
  dataset whatever `allow_managed_writes` says. `list_sequence_tags` is answered before
  `_changeable`, so a managed dataset lists its tags. A dataset below a dataset root is
  served without a restart (`_serve_new_datasets`), and `mosaic agent serve` starts with
  none when it has a root. A change reopens the served dataset (`_reopened`)
  (`tests/agent/mcp/test_dataset_tools.py`).
- `manage_dataset`'s `save_selection` action writes a saved selection through
  `save_selection` (`core/selections.py`), which takes the selections directory's lock,
  after `_changeable`, so a managed dataset refuses it unless `allow_managed_writes`. It
  asks no confirmation, and returns the selection without its entries in
  `DatasetChange.selection`. Null `entries` save every entry of `Dataset.nameable_entries`: the tracks index, the
  media index and the raw tracks rows that name a sequence. A `groups` or `sequences`
  selector enumerates the same set through `scope_entries` (`core/selections.py`), as
  `mosaic selection save` does. `get_inventory` resolves them through `_entry_scope`
  over `reportable_universe` and the entries of the inventory's camera summaries,
  which may hold no tracks table.
  A selection is frozen and deleting one is the user's. `{"selection": name}` in
  `entries`, `step_entries` and a summary-mode `preview_output` resolves through
  `selection_scope` inside `_scope`, `_entry_scope` and `_step_scopes`, which take the
  dataset, and a submission records the names in `Request.selections`.
- `docs/agents.md` lists the operations the server leaves to the user, such as
  deletion, `--apply` on a sweep or prune verb, and the other manifest writes. Do not
  add a tool for one. The one deletion the tools make is removing superseded feature runs: the
  `cleanup` argument of `submit_pipeline`, refused (`cleanup_not_allowed`) unless the
  server runs with `--allow-cleanup feature-runs`, and asked about through the
  `cleanup` condition. The policy comes from the server's configuration, never from a
  call (`test_confirmation_gate.py`). `plan_recipe` takes `cleanup` as a read. `retire`
  widens the same deletion to the runs of retired recipes in any storage. It needs
  `cleanup`, applies to one call, and shares the flag and the condition, so its
  finding names the retired recipes.
- Feature definitions are the operator's to allow: `allow_feature_definitions`
  (`mosaic agent serve --allow-feature-definitions`, `ServerConfig`), off by default
  because a definition runs as the server's account. A tool that reads a catalog or
  a recipe (`describe_step_types`, `validate_recipe`, `suggest_steps`,
  `patch_recipe`, `plan_recipe`, `submit_pipeline`, `manage_dataset`) runs in the
  definition scope of the dataset it names through `LocalBackend._scoped`, with
  `load=False`. No tool imports a definition. Off, the scope is disabled: the
  catalogs list no `def:` step type, and a recipe naming one is refused with
  `feature_definitions_not_allowed` before it is validated
  (`refuse_disallowed_definitions`, `graph/validate.py`). A caller's disabled scope
  stays disabled. The `mosaic://catalog` resources take no dataset and list
  built-ins; the report and run-table resources enter their dataset's scope
  (`tests/agent/mcp/test_feature_definitions.py`).
- `manage_dataset`'s `define_feature` action stores `source` as the definition
  `name` through `define_feature`, returns the `DefinitionRecord` in
  `DatasetChange.definition`, is refused without the flag and on a managed dataset
  unless `allow_managed_writes`, and asks no confirmation. It is idempotent for
  identical source. It takes no helper files: a source with a relative import is
  refused with a `helpers` finding, and a definition with helpers is stored through
  `mosaic features define` or `define_feature` in Python.
- `_declarations` and `_catalog_index` hold `_catalog_lock` around the built-in
  catalogs only, which are built once, and join the scope's definitions outside it,
  so calls on two datasets do not wait on each other's reads.
- The agent tools never write `splits`, the manifest roles (`train`, `test`, `sealed`)
  that mark a group held out. An agent that could set a role could unseal what it
  protects, so only the operator's `mosaic splits` verbs write them. The tools read
  them (`tests/meta/test_agent_never_writes_splits.py`).
- Parallelism limits (`max_workers`, `allow_process_mode`, `min_free_memory_fraction`)
  are the operator's. Unset, `max_workers` is the physical cores the process may use (a
  container's CPU quota counts), `allow_process_mode` is true and the floor is 10%
  available memory (`ServerConfig` and `ParallelLimits` share one default). A submission
  naming no mode runs in `thread` workers, and `process` is chosen on purpose.
  `submit_pipeline` takes `workers` and `parallel_mode` within the limits and
  `ParallelLimits.settings_for` refuses a request over a limit (`parallel_limit`,
  `test_confirmation_gate.py`). `plan_recipe` takes neither. The settings reach the
  driver through `DriverStarter` and then argv flags, and are not part of a recipe, a
  request or a run id. `gpu_cards` is the operator's too, and no tool takes it:
  `LocalBackend` hands it to `DriverStarter` as its fourth argument, and it reaches the
  driver as `--gpu-cards`. `mosaic agent serve` refuses to start on a card the host does
  not show (`test_cli_agent.py`).
- An accepted confirmation confirms only the conditions it named. `_binding.py` runs
  the call again without `confirm` first and asks again when it meets another
  (`test_mcp_server.py`).

## HTTP

- `serve_http` (`server.py`, `mosaic agent serve --http`) serves the same tools over
  streamable HTTP, stateful, so a client that declares elicitation is asked during the
  call. It needs a bearer token from a 0600 file (`http_auth.py`), checked by
  `BearerGuard` in constant time before the SDK sees the request, even on loopback,
  because other users of a shared host reach it. It imports `uvicorn` inside the
  function. Over HTTP `bind_server(model_confirm=False)` drops a model's `confirm` and
  refuses a call that needs one from a client that cannot elicit
  (`confirmation_unavailable`), unless the operator passes `--allow-model-confirm`
  (`tests/agent/mcp/test_mcp_http.py`).
- A network listener puts the server under AGPL section 13: a user who interacts
  with a modified server over the network is offered its source. Keep the version the
  server reports at initialization accurate.

## Standard output

Standard output is reserved for JSON-RPC. `serve` enters the SDK's `stdio_server`
before it imports the binding and the library. A submitted request runs in a detached
driver whose streams go to a log file. `tests/agent/mcp/test_mcp_stdio.py` plans,
submits, polls and previews over a real stdio pipe and checks the stream. `_serve` also
redirects `sys.stdout` to standard error for the session: the SDK moves descriptor 1
only while it serves, so a print that `sys.stdout` still buffers would reach the wire
when the descriptor is restored.

## Tests

Tests are in `tests/agent/mcp/`. The CI `test` job installs `.[mcp]` and sets
`MOSAIC_CI_MCP=1`. `tests/conftest.py` then fails a run that cannot import the SDK
instead of skipping its tests.
