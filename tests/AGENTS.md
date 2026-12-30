# tests

This directory owns the test suite, its shared helpers, and the meta tests that check
the repository's conventions.

The placement, import and conftest rules are "Where a test goes" in
[CONTRIBUTING.md](../CONTRIBUTING.md), and the commands are "Running the tests" there.

## Running

- Use `-n0` also to bisect a failure caused by another test in the same worker.
- Keep `--dist worksteal`. A case costs anywhere from microseconds to a video
  encode, and a static split leaves workers idle at the end of a run.
- `tests/conftest.py` freezes the objects that outlive collection, and again every
  100 tests, so that the collections that `run_feature` makes between entries walk
  only what the current test made. Without it a pipeline test runs about three times
  slower late in a worker.
- `--shard=K/N` (`tests/helpers/shards.py`, registered in `tests/conftest.py`) keeps
  the tests whose node id hashes to shard K of N, and deselects the rest. The hash
  depends on the id alone, so the shards are disjoint under any `-m` or `-k` and
  across xdist workers. CI's `test` job runs `--shard=K/3` for K in 1 to 3. Under
  xdist the deselected count is not in the summary. Add `-n0` to see it.
- Warnings are errors, every `xfail` is strict, and an empty parametrize fails
  collection (`[tool.pytest.ini_options]` in `pyproject.toml`).

## Shared code

- A helper imports the feature library only inside the function that needs it.
- A test of a tracks row of storage `source` makes one with `as_source_rows`, whose
  rows can be read, or with `mark_as_source` (`tests/helpers/source_rows.py`). Both
  remove the row's table.
- A new `importorskip` (or module-level `find_spec` probe) names a module that a
  CI job installs, listed in the `CI_*_MODULES` tuples of
  `tests/helpers/environment.py`. A guard on a base dependency fails too
  (`test_optional_dependency_coverage.py`).
- A golden file under `tests/data/` is read and written through `read_golden` and
  `write_golden`, and `MOSAIC_UPDATE_GOLDEN=1` rewrites it. A golden test's failure
  message gives `regenerate_command(__name__)`.

## Meta test failure conditions

CONTRIBUTING.md gives the conditions of `test_suite_layout.py` and
`test_repository_references.py`.

- `test_pytest_config.py`: drift in `addopts`, the markers, or the CI workflows'
  selection by marker, or a `test` job whose matrix lists other shards than 1 to
  the N of its `--shard=K/N`.
- `test_shards.py`: a node id mapped to another shard than the pinned one, shards
  that overlap, leave a test out or differ in size by more than a fifth, or an
  invalid `--shard` that does not stop the run with a usage error.
- `test_optional_dependency_messages.py`: an install hint or `require` call naming
  an undeclared extra, or a self-referential extra that does not resolve.
- `test_examples_imports.py`: importing `mosaic.examples.catalog` or
  `mosaic.examples.fetch` loading `mosaic.core`, numpy, pandas or cv2, or a module
  under `core`, `behavior`, `tracking` or `agent` importing `mosaic.examples`.
- `test_helpers_imports.py`: `import tests.helpers` importing the feature library.
- `test_fresh_interpreter.py`: `run_fresh` not failing a child that outlives its
  timeout.
- `test_no_entry_lost.py`: `no_entry_lost` passing a block that loses an entry, or
  failing one for an entry lost before it.
- `test_graph_imports.py`: `core.pipeline.graph` importing the feature library or a
  submodule at import, an exported name that does not resolve, or a module other
  than `resolve` importing `FEATURES`.
- `test_entry_task_imports.py`: `core/pipeline/entry_task.py` naming `run`, `job`,
  `mosaic.runlog`, `entry_claim` or an index module in its own imports.
- `test_status_imports.py`: the import or a call of a status reader, a request
  lister or the entry-error report, or the import of the cancel module, loading
  pandas, cv2, av or the feature library, or
  `import mosaic.core.pipeline.rename_history` loading one of them or
  `core/pipeline/graph`, or `import mosaic.runlog` or `import mosaic.run_cost` loading
  pydantic.
- `test_external_tool_separation.py`: an import across a separated tool's
  boundary, a declaration of the tool in mosaic's dependencies, Ultralytics runner
  subcommands that differ from `RunnerSubcommand`, or a subcommand's request or
  response declared outside the protocol module.
- `test_lmt_analysis_pin.py`: the install page, the import guide or the lmt-env README
  naming no 40-digit lmt-analysis commit or more than one, or naming different ones.
- `test_behavior_import_is_torch_free.py`: `import mosaic.behavior` importing torch.
- `test_core_lazy_exports.py`: `mosaic.core` binding a name at import, or a leaf
  import loading pandas or h5py.
- `test_pipeline_lazy_exports.py`: `mosaic.core.pipeline` importing a submodule at
  import, or importing it loading cv2, av or pandas.
- `test_tracking_lazy_exports.py`: `mosaic.tracking`, `tracking.common`,
  `tracking.frame_extraction`, `tracking.frame_predictions` or `tracking.ops`
  importing a submodule at import, an exported name that does not resolve, or an
  inventory read, a frame-predictions index or reader, or the selections index
  loading a tracker subpackage, a trainer, frame extraction, cv2, av or the
  feature library.
- `test_media_lazy_exports.py`: `mosaic.core.media` or `core.media.preprocess`
  importing a frame reader or a step at import, an exported name that does not
  resolve, or `import mosaic.core.dataset` loading cv2 or av.
- `test_lazy_export_identity.py`: a public name of a package that binds names
  through `lazy_export` that equals a submodule basename, or that resolves to an
  object other than the one its table names.
- `test_core_params_is_a_leaf.py`: `core.entry`, `core.individuals` or
  `core.strict_model` importing mosaic, `core.params` beyond `strict_model`,
  `core.regions` beyond pydantic, the standard library, `params` and `strict_model`,
  `core.region_geometry` beyond numpy, the standard library and `regions`,
  `core.session_clock` beyond numpy and the standard library,
  `mosaic.entry_points` or `core.length_columns` importing anything but the standard
  library, `agent/mcp/spec.py` importing `core.region_geometry`, `core/expressions.py`
  importing anything outside the standard library at module scope,
  `import mosaic.core.expressions` loading numpy, or `core.help_cards` importing anything
  beyond pydantic, yaml, the standard library and `strict_model`, or loading numpy or
  pandas.
- `test_identity_terms.py`: a payload function reading a `HASH_EXCLUDE` field, an
  `IDENTITY_TERM` field that no payload function reads.
- `test_set_only_terms.py`: a tracker or `infer-*` op that records a term only when it is
  set and does not declare it in `SET_ONLY_TERMS`, or a field no listed value changes.
- `test_params_declaration.py`: a parameter field without a description
  declaration, a declared fact or a `HASH_EXCLUDE` or `IDENTITY_TERM` marker missing
  from the schema, a field without a descriptive name, in a declared model or in
  a params schema's `$defs`,
  a malformed descriptive name, several descriptive names for one field name without an
  entry in `NAMES_WITH_SEVERAL_LABELS`, an entry there for a name with fewer than two, a
  focus list of more than five names or one that repeats a name or names an absent or
  unwired field, or a ratchet that grew.
- `test_unwired_fields.py`: a field declared `unwired=` that is now wired.
- `test_progress_reporting.py`: a job that declares a progress total and reports none.
- `test_docs_assets.py`: the two hero diagrams differing in words, geometry or
  palette rules, or a README count that no longer matches its registry.
- `test_agent_guide.py`: a site URL in `src/mosaic/agent/SKILL.md` with no page
  under `docs/`, a wheel without the guide, the consolidation skill or a help card, an unpacked wheel that
  cannot print a card, or a wheel that ships a `CLAUDE.md` or an `AGENTS.md`.
- `test_developer_guides.py`: an `AGENTS.md` without a sibling `CLAUDE.md` that
  holds only `@AGENTS.md`, or a `CLAUDE.md` without a sibling `AGENTS.md`.
- `test_guide_sizes.py`: `docs/guides/analysis/train-a-classifier.md` at 5,000
  characters or more.
- `test_tools_import.py`: a script under `tools/` that fails to import.
- `test_agent_layering.py`: a module under `core`, `behavior` or `tracking` that
  imports `mosaic.agent`.
- `test_behavior_tracking_layering.py`: a module under `behavior` that imports
  `mosaic.tracking`, or one under `tracking` that imports `mosaic.behavior`, by any
  statement, relative import, literal `import_module` or `__import__` call, or
  string naming a module of the other package.
- `test_core_upward_imports.py`: a module under `core` that imports `behavior`,
  `tracking`, `cli` or `agent`, by any of those spellings, at a file and scope that its
  `ALLOWED` does not list; or a listed site that no longer imports.
- `test_agent_never_writes_splits.py`: a module under `mosaic.agent` whose syntax tree
  stores an attribute or item named `splits`, calls `set_splits`, `remove_splits`,
  `mutate_manifest`, `write_manifest` or `save`, or updates `splits` through
  `model_copy` or `setattr`.
- `test_shared_tool_cap.py`: more than 16 tools in `mosaic.agent.mcp.spec.TOOLS`.
- `test_converters_do_not_unpickle.py`: a module under `core/track_library/` or
  `behavior/label_library/` other than `safe_load.py` that passes `allow_pickle`
  as anything but `False`, calls `load` or `loads` of `pickle`, `joblib`, `dill`
  or `cloudpickle`, or names `read_hdf`, `read_pickle`, `HDFStore`, `Unpickler`,
  `loadmat` or `whosmat`.
- `test_index_writes_go_through_commit.py`: a call that can write or replace a file
  (`atomic_write`, `os.replace`, `.to_csv`, `.write_text` and the like) or take an
  index lock, outside `core/pipeline/index_commit.py` and
  `core/pipeline/generations.py`, that its allow-list does not list by module,
  function, callee and target with its count, or a listed call that is gone or occurs
  a different number of times.
- `test_index_reads_through_view.py`: a call outside `core/pipeline/verified_view.py`
  that reads a file whose path derives from an index name (a pandas, polars or
  pyarrow reader, `open`, `Path.read_text`, `Path.read_bytes`, `csv.reader` over an
  opened index, or a read through a shared-file view) that its allow-list does not
  list by module, function, kind and target, or a listed read that is gone.
- `test_tracks_reads_through_reference.py`: a module other than
  `core/pipeline/stored_table.py` and `core/pipeline/parquet_reader.py` that calls a
  parquet reader on anything but the path that `opened()` binds, uses a reader as a
  value, tests a file in a function that uses a path resolver, or tests the `path` of
  a reference in a function that calls one that gives it, where its allow-list does
  not list the hit by module, function and callee; or a listed hit that is gone; or an
  op module among the openers that refuse a `source` row whose op does not override
  `Op.opens_tracks_files`.
- `test_storage_name_marker.py`: a feature slug or a literal input name that contains
  `~`, the shortened storage-name marker.
