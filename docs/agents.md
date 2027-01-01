# Work with an AI coding agent

Run this in your project directory to give an AI coding agent the mosaic guide:

```bash
mosaic agent install
```

The guide covers the dataset, the CLI, the Python entry points and the mistakes to
avoid. It ships with mosaic, and an agent reads it from your installation, which keeps
it matched to the version you have. Its source is
[`src/mosaic/agent/SKILL.md`](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/agent/SKILL.md).

## Files the install writes

`mosaic agent install [directory]` works in `directory`, or in the current directory
when you name none, and writes three things:

- `.claude/skills/mosaic/SKILL.md`, a short skill that tells the agent to read the
  guide that `mosaic agent guide` prints, section by section. It names your `mosaic`
  executable by its full path, which works in a shell where your environment is not
  active.
- `.claude/skills/consolidate-into-mosaic/SKILL.md`, the skill for
  [consolidating an analysis](#consolidate-an-analysis). It names the same executable.
- A short block in `CLAUDE.md` and `AGENTS.md`, pointing at the guide and at the second
  skill, since not every agent loads skills by itself. Each file that exists gets the
  block, and `CLAUDE.md` is created when neither does. `--no-memory` skips this step.

The command prints each file it wrote. Running it again replaces the skills and the
block and adds nothing beside them. Run it again after you move or rebuild your mosaic
environment, which changes the path of the executable.

## Removal

Delete the `.claude/skills/mosaic/` and `.claude/skills/consolidate-into-mosaic/`
directories, and the lines from
`<!-- mosaic-agent-guide:begin -->` to `<!-- mosaic-agent-guide:end -->` in
`CLAUDE.md` and `AGENTS.md`.

## Consolidate an analysis

Explore your data as you like, in Python or with the agent. When something is worth
keeping, say:

> consolidate this analysis into mosaic

In a later session, in the same project, say:

> pick up the analysis in this dataset

The dataset then holds the feature definitions for what mosaic had no step for, a
recipe in `recipes/`, saved selections of the recordings, the computed results, and
notes with the run command, the result, how it was checked and what was tried. The
original scripts and report are copied into a folder of the dataset.

What the agent did not move stays outside, and the notes list it. So do your raw
recordings if the dataset only points at them, and the mosaic environment itself.

An agent that can run commands on your files needs only `mosaic agent install` for
this. The MCP server below is for assistants that cannot.

## Tools for an MCP client

`mosaic agent serve` is an MCP server that gives an MCP client, such as Claude Code or
Claude Desktop, tools for your mosaic datasets. The agent can describe a dataset, find
and describe features, draft, validate and plan a recipe, submit it, follow it, cancel
it, diagnose its failures and preview its output. The server runs on your machine,
calls the mosaic library directly, and serves one client over standard input and
output.

### Installation

Install the `mcp` extra into the conda environment where mosaic is installed. `all`
does not include it.

```bash
conda activate mosaic
pip install "mosaic-behavior[mcp]"
```

The [one-ffmpeg rule](installation.md#one-ffmpeg-build-per-environment) applies to any
process that decodes media. The server reads datasets without loading OpenCV or PyAV,
but the steps it submits run in the same environment and decode video. Use the
environment built by the [installation](installation.md) page.

### Registration in Claude Code

```bash
mosaic agent install --mcp
```

`--mcp` adds a `mosaic` server to the project's `.mcp.json`, serving the datasets in
and below the project directory, or the dataset that encloses it. Name others with
`--dataset PATH`, once per dataset. The entry names your `mosaic` executable by its full
path, and the other servers in `.mcp.json` are kept. Run the command again after you
move or rebuild the environment. To remove the server, delete the `mosaic` entry of
`.mcp.json`.

Submitted steps run with the server's environment, and Claude Code passes the
environment of its shell to the server. Start Claude Code in a shell where the mosaic
environment is active, with `ffmpeg` on `PATH` and the variables of the
[tools mosaic runs](installation.md#tools-that-run-in-their-own-environment) exported.
A step started without them fails in the background. An `env` object in the `mosaic`
entry of `.mcp.json` sets them too, but `mosaic agent install --mcp` replaces the
entry and drops it.

### Registration in Claude Desktop

Quit Claude Desktop, then run:

```bash
mosaic agent install --desktop --dataset PATH
```

`--dataset` names a dataset's manifest or directory, once per dataset, as for `--mcp`.
Without it the command serves the datasets in and below the project directory
(`DIRECTORY`, default the working directory), else the dataset that encloses it. It
writes the `mosaic` entry of Claude Desktop's configuration file and keeps the file's
other servers. The entry names your `mosaic` executable by its full path and sets `env`
from the environment you ran the command in. The command prints the entry's `env`, drops
the `env` keys this run does not set and names each one. Start Claude Desktop again
afterward, and check Settings, Developer for the `mosaic` server.
[Try mosaic with Claude](try-with-claude.md) walks through it with an example dataset.

The command finds the file by platform:

| Platform | File                                                              |
| -------- | ----------------------------------------------------------------- |
| macOS    | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Linux    | `~/.config/Claude/claude_desktop_config.json`                     |
| Windows  | `%APPDATA%\Claude\claude_desktop_config.json`                     |

On macOS and Linux the file's directory must exist: open Claude Desktop once. On Windows
the Microsoft Store build can read one of two other files instead,
`%LOCALAPPDATA%\Packages\Claude_*\LocalCache\Roaming\Claude\claude_desktop_config.json`
or `%LOCALAPPDATA%\Claude-Data\Claude_*\claude_desktop_config.json`. The command writes
the one that exists, and refuses with the list when several do. Name the file with
`--desktop-config FILE` when the command cannot choose or Desktop reads another one.

`--trust-pickled-files` writes `MOSAIC_TRUST_PICKLED_FILES=1` into the entry, so the
server unpickles raw files such as CalMS21 `.npy` in every dataset it serves. Unpickling
can run code in the file: give it only datasets from sources you trust. A shell that
exports `MOSAIC_TRUST_PICKLED_FILES=1` when you run the command has the same effect, and
a run without either leaves the setting out of the entry. The command also copies the
`MOSAIC_<TOOL>_CONDA_ENV`, `MOSAIC_<TOOL>_BIN` and `MOSAIC_<TOOL>_PYTHON` variables that
your shell sets, and warns about a tool that your shell finds on `PATH` but the server's
`PATH` does not.

`--desktop` does not combine with `--mcp`. Run the two commands separately.

To register the server by hand, or to keep an `env` key that the command drops, edit the
file instead: Settings, Developer, Edit Config opens it. Add a `mosaic` entry. Its
`command` is the full path of your `mosaic` executable, as `which mosaic` prints it in
the activated environment:

```json
{
  "mcpServers": {
    "mosaic": {
      "command": "/Users/you/miniforge3/envs/mosaic/bin/mosaic",
      "args": ["agent", "serve", "--dataset", "/Users/you/data/study1"],
      "env": {
        "PATH": "/Users/you/miniforge3/envs/mosaic/bin:/Users/you/miniforge3/condabin:/usr/bin:/bin",
        "MOSAIC_TREX_CONDA_ENV": "trex"
      }
    }
  }
}
```

Claude Desktop starts the server without your shell's environment, where a bare `mosaic`
does not resolve. Submitted steps run with the server's environment. `env` therefore
puts the environment's `bin` directory, with `ffmpeg` and `ffprobe` in it, on `PATH`. A
tool named by `MOSAIC_<TOOL>_CONDA_ENV` also needs `conda` on that `PATH`, from the
`condabin` directory of your conda installation. A tool named by its absolute
`MOSAIC_<TOOL>_BIN` does not. `env` also sets the variables of the
[tools mosaic runs](installation.md#tools-that-run-in-their-own-environment) in use, and
`MOSAIC_KPMS_LICENSE_ACCEPTED` once you accept the keypoint-MoSeq license. A step
started without them fails in the background. Restart Claude Desktop after editing the
file.

### Datasets the server serves

The server serves only the datasets it is started with. Each `--dataset PATH` names
one dataset, by its manifest or its directory. `--config FILE` reads a YAML file
instead, whose relative paths are read from the file's directory:

```yaml
datasets:              # manifests, or the directories that contain them
  - ~/data/study1
discover:              # directories searched for datasets, three levels deep
  - ~/data/projects
allow_managed_writes: false
allow_cleanup: []      # [feature-runs] lets submit_pipeline remove superseded runs
                       # and, with retire, the runs of retired recipes
cleanup:               # which superseded runs a cleanup keeps
  keep_newest: 1
  min_age_hours: 24
max_workers: 8         # the most entries a parallelizable step computes at once
                       # unset: the physical cores the process may use, at most 32
allow_process_mode: true    # false: refuse process workers
min_free_memory_fraction: 0.10   # the share of host memory a parallel run keeps free
gpu_cards: [0, 1]      # the cards GPU steps may lease, by nvidia-smi index or UUID;
                       # unset leases every card the host shows
dataset_roots: []      # where manage_dataset may create datasets; those below are served
source_roots: []       # where manage_dataset may declare sources of raw files
recipe_roots: []       # where a recipe named {"path": ...} or a tags CSV is read from
allow_feature_definitions: false   # true: tools define and run a dataset's feature code
```

The tools name a dataset by the `uuid` in its manifest, which `list_datasets` reports.
The agent cannot open a dataset outside this list, except one it creates, or that
appears, below a `dataset_roots` directory: those are served without a restart. A
manifest without a `uuid`, or one that does not read, is left out and reported on the
server's standard error.

The server starts with no dataset when `dataset_roots` is set and `--dataset`,
`datasets` and `discover` name none: `list_datasets` returns an empty list until the
agent creates one with `manage_dataset`. A dataset root that does not exist yet is made
by that first `create`.

### The tools

| Tool | Result |
| --- | --- |
| `list_datasets`, `describe_dataset` | The served datasets, and one dataset's manifest fields, notes, tags, `splits`, saved selections, counts and recordings. With `raw: true`, a `raw_report` of duplicate raw files, files with no checksum, files a group or sequence pattern misses, tracks tables with an odd frame count or span, uneven time steps and missing source paths, as [`mosaic describe --raw`](dataset.md#check-the-raw-data) prints it |
| `list_sequences` | The entries of the media and tracks indexes, each with its recording and the tracks table it resolves to, filtered by group to list one divided recording's sequences. `tracks_note` says why an entry's tracks are left out when their [camera is unknown](concepts/tracks.md#tracks-of-unknown-camera) |
| `get_inventory` | A dataset's computed artifacts, each with its status and coverage, and one artifact in depth with its params |
| `describe_step_types` | The features and ops a recipe may run, listed by category or found by words in their name, summary or keywords and kept to one track space or one queue lane, and the ones named with their params as a table. The filters apply first: when no step type they keep has every word, it lists the kept ones with some, and `unmatched_words` names the words none of them has. Only a search none of whose words occurs returns a hint to write a [feature definition](#feature-definitions). With the server's `allow_feature_definitions` and a `dataset`, the dataset's [feature definitions](#feature-definitions) are listed beside them |
| `validate_recipe`, `suggest_steps` | A recipe checked against the step types, and the steps or inputs that may be added |
| `manage_dataset` | Creates a dataset, declares or removes a source of raw files, scans the sources, sets the dataset's tags, imports or lists its [sequence tags](dataset.md#sequence-tags), inside the roots you allow, or, when you allow [feature definitions](#feature-definitions), defines one. `save_selection` keeps a set of entries as a [saved selection](#saved-selections). Reports the dataset's `next_steps` |
| `patch_recipe` | A recipe changed by edits (add, remove or replace a step, set a param) and saved in the dataset, so the other tools take its digest instead of the document. Its validation report lists only the cautions the edits added, and counts the ones the base recipe already held (`cautions_unchanged`). `validate_recipe` gives the full list, with a caution that several steps share said once |
| `plan_recipe` | A recipe resolved against a dataset: each step's run id, status and coverage, the plan's cautions, and its fingerprint. `assume_added` names groups to treat as added, and the cautions then say which steps would fit again. With `cleanup: superseded`, the superseded runs of its storages and the saved recipes that `retire` can reclaim runs from. Its `recipe_digest` names the recipe by digest only once the dataset has saved it, which an inline `submit_pipeline` or a `patch_recipe` call with no `ops` does; planning saves nothing. The parallelism a submission may ask for, with the host's processors and memory. With `estimate: true`, the [estimates](#estimates) of its steps |
| `submit_pipeline` | Plans a recipe, or checks it against a reviewed plan's fingerprint, submits it and starts it in the background. Its result counts the steps by status and lists the first few to compute. With `cleanup: superseded`, removes the superseded runs afterwards, and with `retire` the runs that retired recipes wrote. Takes `workers` and `parallel_mode` within your limits |
| `get_request_status`, `list_activity` | How far a request got, and the dataset's requests and attempts, or only those that changed `since` an earlier read. Each step's workers and peak memory. `get_request_status` can wait for a step to end |
| `cancel_request` | Stops a request's running step and records the rest cancelled |
| `diagnose_failures` | Why a request or attempt failed, with the entries it lost |
| `preview_output` | One entry's table of a feature run, tracks variant or labels variant: its first rows, column statistics and file path, and a labels variant's events per class. With `mode: "summary"`, a feature run's rows counted and described by group across entries (`by`, `where`, `tests`), as `mosaic summarize --json` prints them. A key of `by` or `where` may name a sequence tag, `sequence_tags` selects the entries by tag, and `tag_revision` reads that revision of the tags instead of the latest, as `--tag-revision` does. The summary records the revision it read as `tag_revision`, null unless a tag key or `sequence_tags` read the tags. A `where` string also matches an integer, float or boolean key where its text reads as one, as `--where` does |

`entries` and `step_entries` of `plan_recipe`, `submit_pipeline` and `get_inventory`
take `{"selection": "<name>"}`, alone in its object, in place of a list of entries, and
`preview_output` takes `selection` in `summary` mode in place of `groups`. A selection
that the dataset does not hold is refused with `selection_not_found`, which lists the
ones it holds.

Only `submit_pipeline`, `cancel_request` and `manage_dataset` change a dataset.
`patch_recipe` saves a recipe file under `.mosaic/pipelines/` and runs nothing. A submission
that names a plan's fingerprint is refused when the plan has changed since, and a plan
made with other `entries`, `step_entries` or `bind` than the submission's has changed.
`plan_recipe` takes the `bind` you will submit. Without one,
`submit_pipeline` plans the recipe itself, and still asks you to confirm each condition
below. A cleanup always needs the fingerprint of the plan you reviewed. Ask the agent to
show you the plan of a new recipe before it submits. A submitted
request runs in a background process that outlives the server and the client. Follow it
with `mosaic pipeline status`, cancel it with `cancel_request` or
`mosaic cancel --request`, and resume a request that reads `orphaned` with
`mosaic pipeline run --manifest dataset.yaml --request <id>`.

An agent waits for a request with `get_request_status` and `wait_seconds` (45 at most).
The call returns as soon as a step of the request ends or the request does, and
otherwise when the time is up, so the agent needs no polling loop and no look at the
driver's process. It lists only the steps that are running, did not finish cleanly or
wait for a GPU card, and counts the others (`omitted_finished`, `omitted_pending`);
`brief: false` lists every step. A request reads `failed` as soon as a step failed and
every step left to start depends on a failed one.
`mosaic pipeline status --request <id> --wait-seconds 45 --brief` does the same from a
shell.

For a longer wait, an agent that can run a background shell job runs
`mosaic wait <request id> --manifest dataset.yaml --timeout 3600 --json` as one, one
job per request, with `--timeout` a little past the time the work should take. The
command reads the request again until it ends, for hours if need be, prints its
verdict and exits: 0 for `finished`, 1 for `partial`, `failed`, `cancelled` or
`orphaned`, 124 when the timeout ran out, and 2 for an unknown or unreadable request.
A request whose driver failed to start stays `running` and never ends a wait, so on
124 the agent reads the request's status and, when no step has started, its driver
log once. Each job wakes the agent once, when its request ends, and costs nothing
while it waits. Several ids wait for all of them, and `--until any` for the first. A
woken agent reads `list_activity` with `since` set to the `as_of` of its last read,
and gets only the requests made and the attempts started or ended after that read.

The driver log, `.mosaic/drivers/<id>.log` in the dataset, holds the output of
the driver and its steps. It explains a failure and does not report progress.

`get_request_status` also reports `poll_after_seconds`, how long to wait before reading
again without `wait_seconds`, and each step's phase and liveness. A request reads
`orphaned` when its driver stopped or its step's process is provably gone: the process
exited, its machine rebooted, or it wrote nothing for ten minutes. `plan_recipe` lists
the requests of the same recipe that are still running or orphaned. A step on another
machine whose liveness reads `unknown` was started by mosaic 0.17 or earlier and cannot
be checked.
Once you know its process has exited, record it with
`mosaic cancel --manifest dataset.yaml --request <id> --assume-exited`, then submit
the recipe again. The server offers no tool for this
([When a process is gone](guides/pipelines/run-and-see-what-ran.md#when-a-process-is-gone)).

A request that was running in the original of an imported dataset reads as running in
the copy. Clear it with the `mosaic cancel --record-only` command that `mosaic import`
prints, which signals no process. The server's `cancel_request` does not offer it, and
on the computer of the original it can stop the original's job
([Move a dataset](guides/pipelines/move-a-dataset.md#before-you-run-anything-in-the-copy)).

`plan_recipe`, `submit_pipeline` and `get_inventory` take `entries` as a list of
`[group, sequence]` pairs or as the scope `--step-scope` takes: `{"entries": [...]}`, or
`{"groups": [...], "sequences": [...]}` with either left out, or
`{"sequence_tags": {"genotype": ["wt"], "treated": []}}`, the entries that have those
[sequence tags](dataset.md#sequence-tags), with `[]` naming a label. The `sequence_tags`
object stands alone in its selector and reads the latest revision of the tags. A
submission records its entries and that revision. The tag values are not recorded.
`plan_recipe` and `submit_pipeline` also take `step_entries`, which narrows single steps
by step id: a classifier fitted on the training groups and scored on the test groups is
one request. A recipe can write that split itself, as `scope` on a step, naming split
roles (`train`, `test`, `sealed`), sequence tags (`[]` for a `label` tag) or both, which
combine with AND. A `step_entries` item replaces the recipe's scope of its step, and
`<step>@<camera>` only narrows within it. `null` under a step's own id removes the
recipe's scope (`{"score": null}`) and records nothing for a step without one. `null`
under `<step>@<camera>` is an empty scope for that camera. The recipe's scope still
applies to it, with a caution where that takes entries out. An unknown step or camera is
refused. A step bound or pinned to a run takes no scope. `plan_recipe` returns the cautions on
step scopes, and `submit_pipeline` does not. Plan first. See
[Step scopes](guides/pipelines/chain-steps.md#narrow-one-step-step-scopes). A step scope
is intersected with `entries`, so leave `entries` unset when steps are scoped to
different groups.

A long recipe is sent once. The agent writes a step repeated over seeds or classes once,
with `repeat` ([Repeat a step](guides/pipelines/chain-steps.md#repeat-a-step)), saves the
recipe with `patch_recipe`, and from then on passes `{"digest": "<digest>"}` (or
`{"saved": "<name>"}`) as the recipe and changes it with `patch_recipe` edits. With
`recipe_roots` in the server's configuration, the agent can instead keep the recipe in a
JSON file inside a recipe root, edit it there, and pass `{"path": "<file>"}`, a path
relative to the first root. Each call reads the file, and a submission saves what it read
under its digest, so a later edit changes nothing that was submitted. Without the roots,
the path form is refused with `roots_not_configured`.
Conversion is a recipe step too: `convert-tracks` and `convert-labels` convert the raw
files a scan recorded.

### Estimates

With `estimate: true`, each step of a `plan_recipe` page that still computes something
has a key `estimate`. A number is null when it is unknown.

| Field | Meaning |
| --- | --- |
| `rows` | Input rows of the entries still to compute |
| `memory_bytes`, `memory_source` | The memory figure, `calculated` from the input or `measured` in the last run. A measured figure is not scaled |
| `memory_bound` | `about` or `at_least`, for a calculated figure. `at_least` is a lower bound |
| `memory_reason` | Why there is no calculated figure |
| `fit_seconds`, `apply_seconds` | The time of the last fit and the time for the entries still to compute. A fit time is not scaled, and `fit_seconds` is null also when no fit is due |
| `runtime_reason` | Why a time is unknown |
| `last_run` | The run that was measured, or null: `run_id`, `finished_at`, `same_params`, `rows`, `wall_seconds`, `peak_rss_bytes`, `workers`, `parallel_mode`, `machine` |

Only a run over the same frames or times, with the same overlap and join, counts as the
last run.

The first page estimates every step and therefore contains every memory caution. [What a
step will
cost](guides/pipelines/run-and-see-what-ran.md#what-a-step-will-cost-and-a-probe-of-it)
says which figures there are, when they are blank and what a caution means.

### Datasets made by the agent

With `dataset_roots` and `source_roots` in the server's configuration, `manage_dataset`
lets the agent start from a folder of raw files: create a dataset inside a dataset root
(`create`), declare the folder as a source inside a source root (`add_source`), index it
(`scan`), then plan a recipe whose first step is `convert-tracks`. Without the roots,
`create` and `add_source` are refused with `roots_not_configured`, and the agent proposes
`mosaic init`, `mosaic sources add` and `mosaic scan` instead.

- Every path is resolved, symbolic links and `..` included, and must lie inside a root.
  A source's `patterns` and `files` are relative to its path and may not be absolute
  or hold `..`. Keep held-out and sealed data outside the source roots: the agent can
  declare anything inside them.
- Creating a dataset (`create_dataset`) and declaring or removing a source
  (`add_source`) ask you to confirm. Scanning and setting tags do not, and an import of
  sequence tags asks only when it replaces tags (below). A removed source's indexed rows
  stay, as `mosaic sources remove` keeps them.
- `scan` reads and checksums every file, and a large folder takes minutes.
- `set_tags` sets dataset tags; a tag not defined yet is typed by its first value.
- `set_arenas` declares `arena_layout` as the arenas of `recording`, or of each
  recording that the entries with `sequence_tags` belong to, as `{"setup": ["A"]}` with
  `[]` naming a label. `sequence_tags` is a separate field because `tags` is the field
  of dataset tags for `set_tags`. Give `recording` or `sequence_tags`. A divided
  recording that the tags select only in part is refused, and every recording is checked
  before any layout is written. See [Arenas](dataset.md#arenas).
- `import_sequence_tags` writes the CSV at `path`, inside a recipe root or a source root, as the next
  revision of the dataset's [sequence tags](dataset.md#sequence-tags). It takes `key`,
  `types`, `replace` and `dry_run` as `mosaic sequence-tags import` takes `--key`,
  `--type`, `--replace` and `--dry-run`. The answer lists the change to each tag, and
  the rows that name no entry as findings with their CSV line, while the matched rows
  are written. `list_sequence_tags` shows each sequence tag with its type, its values
  and their entry counts, and writes nothing. A listing above 40,000 characters
  answers `result_too_large`, and `mosaic sequence-tags list --json` prints it whole.
  It works on a managed dataset, and the import is refused there whatever
  `allow_managed_writes` says, as it is on a dataset whose tags came from a service's
  project or from another dataset. That refusal and a table that several datasets
  index answer `conflict`, as does an import that another import preceded, so the
  agent lists the tags and imports again. A CSV or key that cannot be read answers
  `invalid` with what to change.
- No action writes `splits`, and a managed dataset is refused.
- `describe_dataset` and `mosaic describe` list `next_steps` for a dataset that is
  not ready: a source to declare, sources to scan, raw files to convert.
- Files cannot be uploaded: the raw files must already be on the server's disk.

### Saved selections

A dataset that grows changes what an unscoped plan or read covers. The agent keeps an
entry set fixed with `manage_dataset` `save_selection`, giving `selection_name`,
`entries` (a list of pairs, `{"groups": [...]}`, or none for every entry the dataset
holds, including scanned entries that no conversion has written and entries that only the
media holds) and an optional `note`, and names it afterward as `{"selection": "<name>"}`.
Saving asks no confirmation and is refused on a dataset a service manages, unless the
server allows managed writes. A selection never changes, and a name that exists is
refused. [Save a selection](dataset.md#save-a-selection) describes it and the commands
that list and show one. The agent reads a selection and saves one, and it cannot delete
one: deleting is yours, with `mosaic selection delete`.

### Feature definitions

A dataset can contain a feature as Python source, which a recipe names as `def:<name>`
([Define a feature in a dataset](guides/analysis/write-your-own-feature.md#define-a-feature-in-a-dataset)).
The server reads and runs a dataset's definitions only when you start it with
`--allow-feature-definitions`, or set `allow_feature_definitions: true` in its
configuration. The default is off. Only the operator's configuration turns it on.

An agent that finds no step type for a measure writes a definition when the flag is
on. When it is off, the agent proposes `mosaic features define` to you.

**Turning it on lets the agent write and run arbitrary Python as the server's
account**, which equals giving it a shell. A definition runs with every privilege of
the process that runs its step, and it runs outside any sandbox. Turn it on only where
you would give the agent a shell, and read a definition you did not write before a
recipe runs it.

- **Off**, the catalogs list no `def:` step type. `validate_recipe`, `suggest_steps`,
  `patch_recipe`, `plan_recipe` and `submit_pipeline` refuse a recipe that names one,
  whether it is sent whole, read from a file or named by digest or saved name, and
  `manage_dataset` refuses `define_feature`, each with
  `feature_definitions_not_allowed`.
- **On**, `manage_dataset` with `action: "define_feature"` takes `dataset`, `name` and
  `source`, the file's text, and stores it as a version of the definition `name`. It
  does not ask for confirmation, because the flag is the gate. It is refused on a
  managed dataset unless the server allows managed writes, and defining the same source
  again reuses the version. The action takes one file. A definition with
  [helper files](guides/analysis/write-your-own-feature.md#share-code-between-definitions)
  is stored through `mosaic features define` or Python, and a source that imports one is
  refused here. The tools list, plan and run a definition stored with helpers as any
  other. A source that fails the checks is refused with
  `definition_invalid`, and the findings in the error's `detail`. A recipe then names
  `def:<name>` or `def:<name>@<digest>`, and the tools list, plan and run the
  definitions of the dataset they name.
- **`validate_recipe` and `suggest_steps`** take `dataset` for a recipe sent whole with
  a `def:` step, to name the dataset whose definitions to read. Without it they report
  the step as a problem. A recipe named by digest or saved name already takes `dataset`.
- **No tool imports a definition.** The server plans from the checks recorded when the
  definition was stored, and each step's process loads that step's definition at
  the digest its request pinned. A plan pins a bare `def:<name>` to the version that
  is current when it is planned. A definition stored after you review a plan moves
  `current`, so `submit_pipeline` with the reviewed fingerprint returns `conflict`.
  Plan again and show the new plan.

The server also offers resources (the agent guide, the step-type catalog, the
[help cards](reference/help-cards.md) on choosing a parameter's value, and per
dataset its manifest, inventory, recipes, requests, run-logs, recorded params and a
run's report, such as the `metrics.json` that `evaluate-labels` writes, and the
preview of a table a run declares, such as its `confusion.parquet`) and prompts for
building a pipeline, diagnosing a dataset, explaining a request, comparing runs and
summarizing a dataset. A report or a table is read, not computed, so it takes no tool.
A table's resource is
`mosaic://dataset/{id}/artifacts/feature/{name}/{run_id}/tables/{table}`, with `?limit`
for the rows to return. A help card's resource is `mosaic://help/{name}`, where
`{name}` is a card, a parameter or a step type, and it holds what
`mosaic features help <name> --json` prints. In `describe_step_types`, a param that
has a card names it in `help_card`.

The guide is the text of `mosaic agent guide` and the installed `SKILL.md`, served in
parts, because a client may cut a large resource down to a short preview.
`mosaic://guide` is a contents list, and `mosaic://guide/{section}` is one part, such as
`mosaic://guide/running-features`. A part's name is its heading in lower case with
hyphens. An agent reads the list and then the part it needs.

### Result sizes

Each result goes into the model's context, so the read tools return what an agent
needs to choose its next call, and the server refuses a result above a budget.

| Result | Bound |
| --- | --- |
| Any read tool | 40,000 characters |
| `describe_step_types` search | Each step type by category, name to summary. A page of the whole catalog stays under 5,000 characters by shortening every summary |
| `describe_step_types` with `names` | Up to 8 step types, each a params table of at most about 17,000 characters |
| `preview_output` | 5 rows and 40 columns by default (`limit`, `max_columns`), the identity and bookkeeping columns first. A summary has no default bound: about 265 characters per group and column, so about 150 groups of one column fit, and `mann_whitney` adds about 190 characters per pair and column with one short key, and about 230 with three, more for longer key text (66 pairs at its limit of 12 groups, so 12,700 to 15,000 per column) and `kruskal` a small row per column. `mosaic summarize` and `summarize_run` return a larger one whole |
| `get_inventory` listing | No params, and 5 missing entries per artifact. A `ref` returns one artifact with its params. On a multi-camera dataset, the untracked cameras and the entries with tracks of unknown camera are counted, and a listing names 20 of each. The dataset's inventory resource and `mosaic inventory --json` list them all |
| `plan_recipe` | 3 missing entries per step. About 900 characters per step, so a plan of about 40 steps or more needs `limit` (and `cursor`) to be read a page of steps at a time. With `estimate`, page with `limit` about 20: a step and its memory caution take about 2,000 characters |

A read whose result would be larger fails with reason `result_too_large`. Its detail
names the arguments that narrow the call (`narrow_with`), such as `columns` or
`max_columns` for a preview, `where`, `columns` or `by` for a summary, and `limit` for a
plan. Every page of a plan carries the whole plan's fingerprint, and its cautions are on
the first page. `submit_pipeline` and `cancel_request` are never refused for their size,
because their work is done by the time they return.

A preview's `columns` takes names or `fnmatch` patterns (`W_*_f0`), and the columns
left unread are named in `columns_omitted`. `describe_step_types` returns the params
JSON Schema only under `detail: "schema"`.

A successful result carries the output twice: as structured content, and as JSON text
after the summary, for a client that reads only text. `describe_step_types`,
`plan_recipe`, `submit_pipeline`, `get_request_status` and `cancel_request` are
marked `anthropic/alwaysLoad`, so Claude Code loads them without a tool search. The
server sets no `anthropic/maxResultSizeChars`, because it bounds its results itself.

The server reads which features and ops this installation can run once, when it starts.
Restart it after installing an extra or building a tool's environment.

### Confirmation before costly work

`submit_pipeline` asks you to confirm a submission when:

- a step runs on a GPU lane (`gpu_lane`), trains a model (`training_op`), or runs a
  tracker or model inference (`tracking_op`; TRex requires a paid license for use by
  a company);
- `allow_partial` lets a step run over fewer entries than planned (`allow_partial`),
  or `bind` replaces a step with a run the recipe did not produce (`bind`). A bound
  step is never run, and the steps below it read that run. The plan refuses a bind
  that names no step of the recipe or an op step, whose `feature` is not the step's
  own output storage, or whose run the dataset lacks;
- a request that has not ended computes a run of the submission, whatever its recipe
  (`open_duplicate`). The question and the result's `duplicates` name each such
  request and the submission's steps whose runs it computes;
- the submission removes superseded runs of its steps' storage after its steps finish
  (`cleanup`). The question names how many runs, their size and their storages, and the
  retired recipes that wrote some of them. A hook that approves `cleanup` approves a
  retirement too;
- a step scores predictions against labels over a group that the dataset's
  [`splits`](dataset.md#hold-groups-out-of-training) seal (`score_sealed`). A sealed
  group allows one look, and this spends it. It fires whenever an `evaluate-labels` step
  is planned over entries of a sealed group, whether or not the group's labels are in the
  dataset. Keeping the labels outside the dataset until `mosaic pipeline score` adds them
  to a copy is the stronger protection.

Another request that finishes a step the plan shares, as in a sweep of one param run in
parallel, leaves the fingerprint valid. A request that computes only some of a step's
entries, or that changes a step's run or entries, makes `submit_pipeline` refuse with
`conflict`, and so does a run the plan reused that is removed after the review, by a
cleanup, a retirement or by hand: the fingerprint names the steps the plan reuses, and
the submission refuses when one of them is no longer complete. The agent plans again and
shows you the new plan. It can also submit without a fingerprint, which plans in the
same call and asks about the same conditions. The plan lists the open requests the
submission would meet: running requests of any recipe that compute a run of the plan,
and orphaned requests of its recipe.

`manage_dataset` asks to confirm creating a dataset (`create_dataset`), declaring
or removing a source (`add_source`), and importing sequence tags with `replace`, which
removes the tags that the CSV does not name (`replace_sequence_tags`).

`cancel_request` asks to confirm when a running step loses its work (`hard_cancel`): a
keypoint-MoSeq or VAME fit stops at once, and training loses the epoch in progress.

A plan over the whole dataset, or a step asked for more than 100 entries, does not
ask. `plan_recipe` reports each as a caution, and the agent shows you the cautions
with the plan before it submits. When the dataset gives its groups roles, the caution
for a whole-dataset plan names the groups it covers and their roles.

A client that supports MCP elicitation shows you a form listing the conditions, and
only your answer confirms. With any other client, the tool refuses with reason
`confirmation_required`, the agent asks you in the conversation, and it repeats the
call with `confirm` set once you agree. A server serving over HTTP does not take that
`confirm` unless it was started with `--allow-model-confirm`: it refuses with
`confirmation_unavailable` instead ([Serving another machine](#serving-another-machine-over-http)).
Your answer confirms only the conditions the
form named. A call that meets another condition by the time it runs, such as a request
computing one of its runs started since, shows the form again. The form has two other
outcomes:

- `confirmation_declined`: the form was declined, or accepted with its box unticked.
- `confirmation_unanswered`: the client cancelled the form, as it does when nobody can
  see it, such as in `claude -p`.

The call did not run in either case. The agent stops and reports. It does not repeat
the call, or run the same work through the `mosaic` CLI, unless you ask.

The exception is a submission whose only condition is `open_duplicate`, such as one
that a hook declines. Both results name each open request and its shared steps in the
message and in `detail.duplicates`. The agent may wait for those requests to end
(`get_request_status` with `wait_seconds`) and submit again. The submission is declined
again while one is still open.

The last line of the form's message names the tool and the conditions, sorted, for a
hook to read:

```text
[mosaic-confirm tool=submit_pipeline conditions=gpu_lane,training_op]
```

A dataset whose manifest names a managing service (`managed_by`), such as a mosaic-api
deployment, refuses both tools unless the server is started with
`--allow-managed-writes` or `allow_managed_writes: true`. Every read tool still works.

### Held-out groups

A dataset can mark groups as held out with [`splits`](dataset.md#hold-groups-out-of-training).
The agent reads them and never writes them: its tools cannot give a group a role or take
one away, so you set them with `mosaic splits`. With roles set:

- `plan_recipe` refuses a step that fits on the entries it covers when they include a
  `test` or `sealed` group, and `submit_pipeline` refuses the same recipe. The problem
  names the step, the groups and how to scope it. A step that applies a fitted model to
  a test group is not refused.
- `plan_recipe` takes `assume_added`, a list of groups, and notes in its cautions which
  steps would fit again and which would only re-score if those groups joined the
  dataset. A step with a recipe `scope` takes a group only if one of its recordings
  matches the roles and tags. It reads the recipe and changes nothing.
- The guard reads roles and no sequence tags. A test set that only a tag marks is not
  protected.
- `submit_pipeline` asks you to confirm a step that scores a sealed group
  (`score_sealed`).

To score data the agent has never seen, keep it outside the dataset and run
`mosaic pipeline score` yourself, on a copy of the dataset
([the protocol](guides/pipelines/chain-steps.md#score-on-held-out-data)). A recipe with
per-camera steps gives one score per camera, not averaged, and each is meaningful only
where the labels hold for that camera. A recipe `scope` applies to `pipeline score` and
`pipeline verify` without a flag, from today's roles and tags.

### Unattended runs: approving conditions with a hook

An agent run without a person, such as `claude -p`, cannot answer a form. An operator
approves conditions in advance with a Claude Code `Elicitation` hook that runs
`mosaic agent confirm-hook`. The command accepts a confirmation whose conditions are
all approved. It answers any other as `--otherwise` says: `decline` (the default),
`cancel`, or `ask`, which leaves the form to the dialog. A confirmation whose last
line it cannot read, such as one from a mosaic too old to write that line, is answered
the same way.

```json
{
  "hooks": {
    "Elicitation": [
      {
        "matcher": "mosaic",
        "hooks": [
          {
            "type": "command",
            "command": "/path/to/env/bin/mosaic agent confirm-hook --approve gpu_lane --approve training_op --otherwise decline"
          }
        ]
      }
    ]
  }
}
```

The matcher is the server's name in `.mcp.json`. Pass `--server` when that name is not
`mosaic`. `--approve` takes the condition names above, once per condition. An unknown
name fails when you first run the command.

An agent that can edit its own settings can add a hook that accepts everything. A
decline from any hook overrides an accept from another, so `--otherwise decline` keeps
such a hook from approving a condition you did not list. `cancel` and `ask` give no
such guarantee. Keep the operator's file out of the agent's reach:

- Save it outside the directories the agent can write, mounted read-only in a
  container, and pass it with `claude --settings /path/to/operator-settings.json`.
- Or install it as managed settings.

The hook answers only the server it is named for, so keep the server's configuration
out of reach too. Otherwise the agent can list mosaic under another name, which your
hook does not match. Pass the configuration from the same read-only place with
`claude --mcp-config /path/to/operator-mcp.json --strict-mcp-config`.

`--bare` skips hooks, so do not use it for such a run. `claude --debug hooks` logs each
elicitation that a hook resolved.

### Operations the server leaves to you

These change or remove what other work depends on, or accept terms on your behalf.
The server does not expose them as tools. When one is needed, the agent proposes the
`mosaic` command or the library call, and you run it:

- overwriting a computed run (`overwrite`);
- deleting a saved selection (`mosaic selection delete`). Replacing one is a delete and
  a save, so the agent saves under a new name;
- deleting tables, entries or runs, except superseded feature runs and the runs of
  recipes retired with them, which `submit_pipeline` removes with
  `cleanup: superseded` when the server runs with `--allow-cleanup feature-runs`
  (see below);
- `--apply` on `sweep-tracking`, `prune-media`, `prune-joined`, `reconcile` and
  `upgrade-tracks`;
- `reindex` and `release`;
- `mosaic cancel --assume-exited`, which records as cancelled an attempt that no
  machine can check, on your word that its process has exited;
- `mosaic cancel --record-only`, which records a copied request `cancelled` without
  signaling a process;
- any change to the manifest beyond `manage_dataset`'s, and every change when the
  server has no `dataset_roots` and `source_roots`: `notes`, `links`, `splits`,
  `sources add-files`;
- `mosaic pipeline score`, which adds held-out data to a copy of the dataset;
- `extract-frames`, whose frames annotation tools refer to by path;
- accepting the keypoint-MoSeq license (`MOSAIC_KPMS_LICENSE_ACCEPTED`);
- trusting pickled raw files (`MOSAIC_TRUST_PICKLED_FILES=1`). The agent never sets it.
  When a CalMS21 `.npy`, a BORIS `.pkl` or a DeepLabCut `.h5` of an unrecognized layout
  is refused, it uses the JSON or CSV form of the data, or asks you whether you trust the
  file's source. See
  [files mosaic will not unpickle](guides/tracking/import.md#files-mosaic-will-not-unpickle).

### Reclaiming superseded runs

A recipe whose params changed leaves its earlier runs in the same storages. The agent
can remove them only on a server started with `--allow-cleanup feature-runs`, or with
`allow_cleanup: [feature-runs]` in its configuration. `plan_recipe` with
`cleanup: superseded` lists them on any server, because it only reads:

- each step lists up to five other runs of its storage under `superseded`, removable
  ones first, each removable or kept with its reason, and `cleanup` totals them all;
- `submit_pipeline` with `cleanup: superseded` and that plan's fingerprint asks you to
  confirm (`cleanup`), then removes the removable runs once every step has finished.

The policy is yours, in the configuration's `cleanup`, and no tool call changes it. The
defaults keep the newest superseded run of each storage and every run younger than
24 hours. A sandbox that reclaims space within one session might use:

```yaml
allow_cleanup: [feature-runs]
cleanup:
  keep_newest: 0
  min_age_hours: 1
```

A run is always kept when its feature is costly to fit again, when its `params.json`
is missing, when a running or recent request holds it (for at least an hour), when a
request of another recipe recorded it or pins it (unless it is a retired recipe that
wrote it, below), when an attempt that may still run
names it or may read it, when it covers entries or a fit its replacement does not, or
when a kept run or a step of the plan reads it. Recipes with the same non-empty
`name` are versions of each other, and an unnamed recipe is a version only of itself.
Name a recipe and keep the name across its versions, so a cleanup can remove the runs
of its earlier versions. Only the feature storages the recipe names are touched, unless
the call retires a recipe (below). A run of a named storage that was written outside a
request is a candidate whichever recipe it belongs to. Each removed run's `params.json`
is kept in the cleanup's run-log for computing the run again, and `get_request_status`
reports what was removed and kept. A managed dataset refuses a cleanup, and a queue
that runs the steps itself does not run one.

#### Retiring an earlier recipe

Rebuilding a recipe so that a step reads something else, or dropping a step, moves its
storage. The runs left in the old one are outside every later plan, and a recipe with
another name keeps the runs it recorded. To reclaim them, retire the earlier recipe:

1. `plan_recipe` with `cleanup: superseded` lists the saved recipes whose requests
   wrote runs under `retirable`: name, digest, request ids and how many runs.
2. Plan again with `retire: [<digest>]`. The runs that recipe's requests wrote are then
   candidates in any storage. Those in storages no step of the recipe names are listed
   under `cleanup.retired_runs`, and the rest on their steps, each with the retired
   digest.
3. Show the user the plan, then pass the same `retire` and the plan's fingerprint to
   `submit_pipeline`. The confirmation names the retired recipes.

`retirable` lists at most eight recipes, newest activity first, and counts the rest
under `retirable_omitted`; a recipe whose runs are all gone is not listed. When the
recipe you want is missing, take its digest from `list_activity`, whose requests carry
their `recipe_digest`. A call retires at most eight recipes, and `cleanup.retired_runs`
lists at most five runs, removable ones first, with the rest counted in
`cleanup.retired_omitted`.

A retirement applies to that one plan and submission, and the next plan judges as if
nothing was retired. It needs `cleanup: superseded`. It reaches only runs a retired
request wrote. A run that request only found already done, a run it bound with `bind` or pinned with `pins`,
and a run that a call outside every request, such as a notebook, also used keep their
protection. The other rules still apply to a retired run: a request's hold, a costly
feature, a reader, the policy's age, and `keep_newest` for each storage, so with the
default policy the newest retired run of each abandoned storage stays. An earlier
version of the planned recipe, one with the same name, never keeps a run, a retired one
included. The call is refused for a digest that no saved recipe has, for the recipe
being planned, and for a recipe with a request that has not ended.

### Parallel workers and memory

A step computes its entries one at a time. A feature that computes each entry on its
own, such as `speed-angvel` or `body-scale`, can compute several at once, and so can the
`convert-tracks` and `resample-tracks` ops. `describe_step_types` reports such a step as
`parallelizable`. A fit across every entry, such as `global-kmeans`, and every other op
are not. The
worker count belongs to the machine and not to the recipe, so it changes neither a run's
identity nor its outputs. A run that used four workers is a cache hit for a run that
uses one.

You set the limits in the configuration. The agent chooses within them and cannot raise
them:

- `max_workers` is the most entries a step computes at once, from 1 to 32. It is also
  the count a submission receives when it names none, and the effective count never
  exceeds the machine's processors. Unset, it is the physical cores the process may use,
  so a host with two hardware threads per core counts each core once, up to 32. A
  container's CPU quota (cgroup `cpu.max` or `cpu.cfs_quota_us`) caps the processors,
  rounded up, and so does a narrower scheduler affinity. Set it to 1 to compute entries
  in turn.
- `allow_process_mode` lets a submission ask for `parallel_mode: process`, and is true
  unless you set it false. A submission that names no mode receives `thread` whatever
  this is. Set it false on a host whose memory cannot hold an entry's tables for every
  worker.
- `min_free_memory_fraction` is the share of the memory limit that applies, a
  container's cgroup limit else the host's, that a run with several workers keeps
  available. While the share is lower, the run waits for its entries in
  flight, whose tables free memory as they finish. When the share is still lower with
  none in flight, the run fails in a state that a later run resumes.

- `gpu_cards` lists the cards that GPU steps may lease (see [GPU cards](#gpu-cards)).

A submission over a worker limit is refused with the reason `parallel_limit`, and
nothing is recorded.

A submission that names no count and no mode therefore runs each parallelizable step in
threads, one worker per physical core unless you set another count, and the memory
floor, 10% unless you set another, holds a run back before the host runs out. Threads
share one copy of the feature and of the imported libraries, so memory grows by about
one entry's table per worker. A thread gains little for work that holds Python's
interpreter lock, such as a feature whose per-entry work is a Python loop. The agent
names `parallel_mode: process` for those. Process workers use every core, and each is a
separate interpreter that imports the feature libraries and reads each entry's input
itself, and under overlap its neighboring entries' inputs, so memory grows by a whole
interpreter and about one entry's tables per worker. A feature that does not fit in
memory at four process workers may fit at two, or in threads. A feature that defines
`set_scope`, such as the interaction crop, or declares `close()` runs in threads
whatever the mode is, because a process worker's instance gets neither call. The cross
join, the frame-only merge of inputs that the interaction crop declares, runs in
threads too, and the run reads its input. A process worker builds the feature once, at
its first entry, and applies every entry it is handed with that instance.

The agent sees what it needs to choose:

- `plan_recipe` reports the limits, the host's processors and memory, and for each step
  whether it is `parallelizable` and how many `workers` a default submission gives it.
- `get_request_status` reports each step's `workers`, `parallel_mode`, `peak_rss_bytes`
  and `min_available_bytes` while it runs and after. The peak is the resident memory of
  the step's process and its workers. A page that several processes map counts once for
  each, so process mode reads a little high. A container's limit enforces the memory the
  kernel cannot reclaim, which can differ from this peak.
- A worker that the host stops, usually for lack of memory, ends the step with
  `WorkerProcessDied`. The message gives the workers, the mode and the peak, and says
  to run again with fewer workers or in thread mode. Entries already written are kept,
  and the same recipe submitted again resumes.

The same options exist outside the server: `mosaic run --feature`, `mosaic run
--graph-request`, `mosaic run --kind` with `convert-tracks` or `resample-tracks`,
`mosaic convert-tracks` and `mosaic pipeline run` take `--workers`, `--parallel-mode`,
`--min-free-memory-fraction` and `--admission-margin`. Any of the last three without
`--workers` runs one worker per physical core. A request that you resume by hand with
`mosaic pipeline run --request` runs its steps in turn unless you pass them. A queue
that dispatches the steps builds its own commands and does not pass them. When a queue
also runs several steps at once, the processors used are the steps times the workers.

### GPU cards

On a host with several NVIDIA cards, the requests of one user that run at the same time
take separate cards. Each step on a GPU lane, which raises the `gpu_lane` confirmation,
takes one card and keeps it until the step ends. The kpms and VAME runners do not hold
the card after their step is killed. A GPU step whose run, and the runs of all its
upstream steps, were complete when the request was submitted only records a cache hit,
and takes no card and does not wait. Such a step whose output was removed before it ran
computes without a card. `xgboost` and `global-kmeans` are on a GPU lane when their
`device` is `cuda`, and on a CPU lane otherwise. A request whose cards are all taken
waits for a free one. `get_request_status` reports `waiting_for_gpu` on the step it
waits to start, whose `status` stays empty, and cancelling the request ends the wait.
Which waiting request gets a freed card is not first come, first served. Once a step has
a card, its `gpu_card` in the status names it.

Drivers of different users do not share leases and can take the same card. Sharing a
host's GPUs between users goes through mosaic-queue.

Inside the step, `device` `cuda` or `0` names its card, so a step that names another
index (`1`, `cuda:1`) or several (`0,1`) is refused with `gpu_card_not_leased`, and the
plan cautions about it. The card belongs to the machine and is part of no recipe,
request or run id: a run is a cache hit whichever card computed it.

You limit the cards in the configuration with `gpu_cards`, a list of `nvidia-smi`
indexes (YAML integers are accepted) or UUIDs, and unset leases every card the host
shows. Indexes follow `nvidia-smi`'s PCI bus order. Integer tokens of
`CUDA_VISIBLE_DEVICES` count in that order too, so on a host whose cards are of mixed
models, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` or name the cards by UUID.
`CUDA_VISIBLE_DEVICES` is a further limit: a server started with
`CUDA_VISIBLE_DEVICES=1` leases only card 1. The server does not start when `gpu_cards`
names a card that the host does not show or that `CUDA_VISIBLE_DEVICES` hides.
`mosaic pipeline run --request --gpu-cards 0,1` applies the same limit to a request
resumed by hand.

The lease directory defaults to a per-user path under `/tmp`, and `MOSAIC_GPU_LEASE_DIR`
moves it, for example where `/tmp` is cleaned while long runs hold a card. The directory
must belong to the user the driver runs as, on a local filesystem. Under systemd's
`PrivateTmp`, or in a container, the drivers of one user share leases only when
`MOSAIC_GPU_LEASE_DIR` names one directory they all see.

Some conditions leave GPU steps unleased: they start with the driver's environment, as
before, and the driver log gets the warning `GPU steps take no card lease` with the
reason. They are a host without `nvidia-smi` or whose query fails, any visible card in
MIG mode, no visible card (`CUDA_VISIBLE_DEVICES` empty or `-1`), a
`CUDA_VISIBLE_DEVICES` that names a MIG device or a card the host does not list, a lease
directory that is unusable or owned by another user, and Windows. Read the log when two
requests seem to share a card.

Two kinds of work take no lease:

- `mosaic pipeline run --recipe`, `mosaic pipeline verify`, `mosaic pipeline score` and
  `mosaic run --feature` or `--kind` run in the calling process. On a busy host, submit
  a request rather than run them beside GPU requests.
- mosaic-queue GPU workers, which pin their own card with `--gpu`. A host that runs
  queue GPU workers should not also run local GPU requests, because the two do not
  share cards.

### Data sent to the model provider

Every tool result, and every resource the client reads, goes to your client's model.
With a hosted model, that is the model's provider. The resources include the manifest
with its notes and tags, run-logs, recorded params and request files. `preview_output`
returns up to 50 rows of a table and statistics of its columns, and of a labels
variant its events and class names. In summary mode it sends each group's key values,
such as the strain names in a label column, and the names of the entries that are
missing or have no rows. `describe_dataset` returns the manifest's notes and tags, and
the other tools return entry names, params, paths and error messages. Serve only
datasets whose values may leave your machine, or use a client with a local model.

### Serving another machine over HTTP

When the data and the GPUs are on a server and the MCP client runs on your laptop, the
server can listen on HTTP instead of stdio. It serves one user, you, on a network you
trust, such as a tailnet:

```bash
python -c 'import secrets; print(secrets.token_urlsafe(32))' > ~/.mosaic-mcp-token
chmod 600 ~/.mosaic-mcp-token
mosaic agent serve --config ~/mosaic-mcp.yaml \
    --http 100.101.102.103:8765 --token-file ~/.mosaic-mcp-token \
    --allowed-host gpu-box.tail1234.ts.net
```

The client connects to `http://gpu-box.tail1234.ts.net:8765/mcp` with the header
`Authorization: Bearer <token>`. A request without the token, or with another, gets
401.

- **The token is required**, even on `127.0.0.1`: the other users of a shared machine
  reach its loopback address too. The token file must be mode 0600 and hold one word of
  at least 32 characters.
- **Name the host clients use** with `--allowed-host` (repeatable). A request naming
  another host is refused, which stops a web page from reaching the server through DNS
  rebinding. On a loopback address the loopback names are checked without it; on any
  other address the check is off without it, and the server warns.
- **The traffic is not encrypted** unless you pass `--tls-cert` and `--tls-key`. A
  tailnet encrypts it already; otherwise put the server behind a reverse proxy that
  terminates TLS.
- **Confirmations need a client that asks you.** A client that supports MCP
  elicitation shows you the confirmation form during the call, as over stdio. A client
  that cannot is refused with `confirmation_unavailable` for anything that needs a
  confirmation, because only its model could set `confirm`. Start the server with
  `--allow-model-confirm` to accept that `confirm` anyway, on your own judgement. The
  `mosaic agent confirm-hook` is a Claude Code hook and answers only Claude Code's
  forms.
- A submitted request runs in a background process on the server, so it keeps running
  when the client disconnects or the network drops. Reconnect and read it with
  `get_request_status`.

`mosaic agent install --mcp` registers the stdio server only. Register the URL in your
client by hand.

### Shared deployments

The server is built for one user on a personal machine. On a shared JupyterHub, it runs
work outside the mosaic service's accounts, permissions and run records, and a culled
server kills the background process that runs a submitted request. Such deployments
should use the server that the mosaic service hosts, once it is available.

### Every option

`mosaic agent serve --help` and the [CLI reference](reference/cli.md#mosaic-agent-serve)
list every option.

## The guide in a terminal

```bash
mosaic agent guide
```

prints the guide, then the paths of this installation: the `mosaic` executable, the
Python interpreter, the local copy of these docs, and the dataset the current
directory is inside, if any, or else the datasets one level below it.

## Agents inside the mosaic checkout

Work in a directory of your own, outside the mosaic clone. An agent started inside
the checkout reads the developer guide for changing mosaic itself,
[AGENTS.md](https://github.com/EcodylicScience/mosaic/blob/main/AGENTS.md), instead
of this setup.
