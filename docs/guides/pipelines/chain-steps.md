# Chain steps into a recipe

A **step** is one unit of work with an identity. It may be a **feature**, or an
**op**: a tracker run, a conversion, a transcode. Both kinds are ordinary members of
one graph, so a recipe can run a whole workflow from video to embedding.

There are two ways to spell the same graph.

## A recipe file, when the graph outlives the session

JSON, portable across datasets, checked before it runs, and drivable from
`mosaic pipeline`. This is the spelling that can hold op steps.

```json
{
  "schema_version": 1,
  "name": "trex to global tsne",
  "steps": [
    {"id": "transcode", "type": "op", "kind": "transcode",
     "params": {"target": "analysis"}},

    {"id": "trex", "type": "op", "kind": "trex",
     "params": {"detect_type": "background_subtraction",
                "track_max_individuals": 4, "cm_per_pixel": 0.05},
     "after": ["transcode"]},

    {"id": "speed", "type": "feature", "feature": "speed-angvel",
     "inputs": ["tracks"], "tracks": {"step": "trex"}},

    {"id": "templates", "type": "feature", "feature": "extract-templates",
     "inputs": [{"step": "speed"}], "params": {"n_templates": 2000}},

    {"id": "tsne", "type": "feature", "feature": "global-tsne",
     "inputs": [{"step": "speed"}],
     "params": {"templates": {"step": "templates"},
                "perplexity": 50}}
  ]
}
```

Five steps spanning all three stages: transcode the originals, track the derivative
with TRex, derive speeds from the tracks that produced, sample templates, fit an
embedding. The `tsne` step names no `pattern`: its `templates` field declares which
file it reads.

```bash
mosaic pipeline validate                 --recipe @recipe.json
mosaic pipeline plan     -m dataset.yaml --recipe @recipe.json
mosaic pipeline run      -m dataset.yaml --recipe @recipe.json
```

`validate` runs before the dataset is touched and reports every problem rather than
the first. It also checks the columns that each step reads against the columns of its
inputs. A required column that every input lacks is a problem, and the problem names
the inputs providing it. A column that an input may contain is a caution. A caution
does not block `run`. A step whose feature does not declare its column requirements
is named on one line as not checked. A step whose feature needs a package this installation
lacks, or a setup it has not enabled, is a problem too. Its message names what to
install or set, and `mosaic pipeline catalog --json` gives each such feature the same
sentence as `unavailable`.
`show` prints the steps and the references between them, also without a dataset, and
`show --diagram recipe.png` draws the recipe as an indented tree, each step named by its
feature slug or op kind. `show --json` gives the same graph as data.
`plan` says what each step will be called and what is already done, without
submitting anything. It refuses a recipe that the dataset cannot run, naming each
problem at the step and the field that would change: a column that a step
requires and every tracks table lacks, and a tracker or inference step reading
video that needs an analysis transcode, with no `transcode` step of
`"target": "analysis"` above it. That problem is reported at the step's `after`, and
its message names the entries, with the camera of an entry of several, and the transcode
step to add. `submit` and `run` refuse
the same recipe. Below its table, `plan` notes a caution for a plan over the whole
dataset and for a step asked for more than 100 entries. A caution refuses nothing. On
first use the recipe is copied to `<dataset>/.mosaic/pipelines/<digest>.json`. The
dataset then records which pipelines were applied to it. A whole number in `params` is
read as an integer, so a recipe that writes `5.0` and one that writes `5` are one
recipe.

### How a step references another

| Spelling | Means |
| --- | --- |
| `"inputs": [{"step": "speed"}]` | Read that step's feature output |
| `"tracks": {"step": "trex"}` | Read the tracks variant that op produced |
| `"params": {"source_tracks_run_id": {"step": "trex"}}` | Give an op the tracks variant that step writes |
| `"params": {"f": {"step": "x"}}` | Take that step's artifact, named by the field |
| `"params": {"labels": {"step": "labels"}}` | Read the labels variant a `convert-labels` step writes |
| `"after": ["transcode"]` | Ordering only, no data reference |

A `labels` reference names a `convert-labels` step: the field takes that step's label
kind, and the run reads the variant it writes, even where the dataset holds another
conversion of the same labels. A labels reference to any other step is refused.

The params field that names an op's tracks, such as `source_tracks_run_id` of
`resample-tracks` and `assign-arenas` or `tracks_run_id` of `convert-labels`, takes the
tracks variant of the step it references. A reference there to a step that writes no
tracks is refused.

A reference sits at the exact place it substitutes, so there is no separate edge list
to drift from the step bodies.

**`pattern` is optional, because the consumer's params field names the file.** A
producer's run directory holds one per-entry output parquet per sequence beside its
named artifacts, so a reference that resolved by glob would take whichever sorts
first — usually one of those per-entry outputs rather than the artifact you meant.
Nothing about that is visible downstream, so it is refused at both ends instead: a
reference that still resolves by glob is rejected by `validate`, before the producing
step has run, and a pattern matching more than one file is refused when it is
resolved. Spelling `pattern` stays legal and is how you reach a producer's other
artifacts — `template_provenance.parquet`, say, rather than `templates.parquet`.

`after` is for the case where one step must precede another without reading anything
from it — transcode before trex is the standard example: the tracker reads the
derivative from the media index, not from the transcode step's return value.

### Repeat a step

A step tried with several seeds, or fitted once per behavior, is written once with
`repeat`, a mapping of names to lists of values:

```json
{
  "schema_version": 1,
  "name": "three seeds",
  "steps": [
    {"id": "speed", "type": "feature", "feature": "speed-angvel"},
    {
      "id": "templates_s{seed}",
      "type": "feature",
      "feature": "extract-templates",
      "repeat": {"seed": [1, 2, 3]},
      "inputs": [{"step": "speed"}],
      "params": {"n_templates": 2000, "random_state": "{seed}"}
    },
    {
      "id": "clusters_s{seed}",
      "type": "feature",
      "feature": "global-kmeans",
      "repeat": {"seed": [1, 2, 3]},
      "inputs": [{"step": "speed"}],
      "params": {"templates": {"step": "templates_s{seed}"}, "k": 25}
    }
  ]
}
```

This recipe has seven steps: `speed`, `templates_s1` to `templates_s3` and
`clusters_s1` to `clusters_s3`.

- `{seed}` is replaced in every string of the step. A string that is `"{seed}"` alone
  takes the value with its type, so `random_state` is the number 1, not `"1"`.
- A step's id names each of its names, so every copy has an id of its own.
- Several names expand to every combination, the first name varying slowest:
  `"repeat": {"behavior": ["attack", "mount"], "seed": [1, 2]}` is four steps.
- Names that must move together, such as a behavior and its threshold, go in `zip`,
  which binds them in lockstep. The lists must have the same length, and the n-th
  value of each is taken together:
  `"zip": {"behavior": ["attack", "mount"], "threshold": [0.3, 0.6]}` is two steps. The
  id names at least one of the zipped names. Beside a `repeat`, a `zip` is one more
  axis of the product, varying fastest.
- An item of `inputs` repeats the same way. An ensemble reads every seed with one input,
  `{"step": "clf_s{seed}", "repeat": {"seed": [1, 2, 3]}}`, and inside a repeated step
  it sees that step's values. `repeat` and `zip` are read on a step and an input only.

The recipe is expanded when it is read. Its digest, its saved copy and every run id are
those of the steps written out in full, so writing a step out by hand later changes
nothing. A problem is reported at the expanded step's id, such as `templates_s2`.

### Run one step over part of a recording

A feature step's `run` block reads only some rows of its inputs. A time window keeps
the rows whose `time` is in `[start, end)`, in seconds:

```json
{"id": "nn", "type": "feature", "feature": "nearest-neighbor",
 "inputs": [{"step": "smooth"}],
 "run": {"filter_start_time": 0, "filter_end_time": 300}}
```

The window reads the `time` column and never a frame rate, so it works on a table
that dropped frames and on a dataset with no `meta.fps_default`. The run id carries
the bounds as seconds. `filter_start_frame` and `filter_end_frame` filter on `frame`
instead, and one boundary takes one of the two. A window and `overlap_frames` are
mutually exclusive.

### Read an individual across a divided recording

`arhmm` and `individual-wavelet` read each entry alone by default. Over a recording
divided into sequences of a continuous group, the result near each cut then depends on
where the recording was cut. Set `series` to read each individual across the whole
recording instead:

```json
{"id": "wavelet", "type": "feature", "feature": "individual-wavelet",
 "inputs": [{"step": "smooth"}],
 "params": {"cols": ["speed"], "series": "recording"}}
```

Prefer `"recording"` for a divided recording, where a coefficient or a state comes out
the same however the recording was cut, and a step over a subset of the sequences still
reads the neighbors it needs. The default, `"entry"`, keeps every run id and output. The
step refuses sequences that share or restart frame numbers or step differently, a table
without `frame` and `overlap_frames`, and `mosaic pipeline validate` reports
`overlap_frames` at `run.overlap_frames`. A pose table with per-keypoint NaNs or dropped
frames forms many short `arhmm` runs. `resample-tracks` puts dropped frames on a regular
grid as rows of NaN and does not fill a hole. Fill the holes before `arhmm`, for example
with `max_gap` on `pose-egocentric` or with `movement-filter-interpolate`, or keep
`"entry"`. The
[concepts page](../../concepts/features.md#reading-an-individuals-series-across-a-recording)
gives the parts, the edges of an upstream interval and the rest.

### Keep every row of input 0

A step of several inputs drops the rows of input 0 that a later input does not cover.
`run.join` keeps them. Declare it where input 0 is the table to keep whole and a later
input adds measurements where it has them:

```json
{"id": "speed_join", "type": "feature", "feature": "individual-aggregate",
 "inputs": [{"step": "bbmetrics"}, {"step": "speed_bins"}],
 "params": {"columns": ["speed_median", "speed_median__1"], "aggs": ["mean"], "bin_s": 300},
 "run": {"join": {"missing": "keep", "extra": "drop"}}}
```

`missing` is `"keep"` (the default: the row stays, with the later input's columns empty)
or `"refuse"`. `extra` is `"refuse"` (the default) or `"drop"`, for a row of a later
input that none of the earlier rows matches. A refused entry fails alone and the run
ends `partial`. The step runs the entries of input 0, and an entry that a later input
lacks fails too. `join` is refused at `run.join` on a step of one input, on a feature
that stacks its inputs and on `interaction-crop-pipeline` (it joins its inputs on the
frame alone). A position that would widen individual rows onto pair rows fails each
entry as `JoinRefused`, and validation reports it at `run.join` where the declared
columns guarantee it. When both inputs write a column, the later one is numbered
`<column>__<position>`. The example reads input 1's `speed_median` as `speed_median__1`.
The [concepts page](../../concepts/features.md#keeping-every-row-of-input-0) gives the
rest.

### Narrow one step: step scopes

A request covers a set of entries, and a step scope narrows one step to part of it.
A train/test split is step scopes on one request: the fitting steps narrowed to the
training groups, the scoring step to the test groups.

A recipe writes the split as `scope` on a step, and commands then need no flag for it.
The field names split roles, [sequence tags](../../dataset.md#sequence-tags), or both, and each
dataset says which recordings those are:

```json
{
  "schema_version": 1,
  "name": "split",
  "steps": [
    {"id": "tracks", "type": "op", "kind": "convert-tracks",
     "params": {"source_format": "calms21_npy"}},
    {"id": "labels", "type": "op", "kind": "convert-labels",
     "params": {"source_format": "calms21_npy"}},
    {"id": "egocentric", "type": "feature", "feature": "pair-egocentric",
     "inputs": ["tracks"], "tracks": {"step": "tracks"}},
    {"id": "templates", "type": "feature", "feature": "extract-labeled-templates",
     "inputs": [{"step": "egocentric"}],
     "params": {"labels": {"step": "labels"}, "n_per_class": 500},
     "scope": {"roles": ["train"]}},
    {"id": "classifier", "type": "feature", "feature": "xgboost",
     "inputs": [{"step": "egocentric"}],
     "params": {"templates": {"step": "templates"}, "default_class": 3}},
    {"id": "score", "type": "feature", "feature": "evaluate-labels",
     "inputs": [{"step": "classifier"}],
     "params": {"labels": {"step": "labels"}, "perspective": 0},
     "scope": {"roles": ["test"]}}
  ]
}
```

```bash
mosaic splits set -m dataset.yaml train day1
mosaic splits set -m dataset.yaml test day2
mosaic pipeline plan -m dataset.yaml --recipe @split.json
mosaic pipeline run -m dataset.yaml --recipe @split.json
```

`calms21_npy` files load only with `MOSAIC_TRUST_PICKLED_FILES=1`, because unpickling
can run code. Set it only for files that you trust.

- The roles are `train`, `test` and `sealed`. `sequence_tags` maps a tag name to the
  wanted values, as in `{"sequence_tags": {"quality": ["good"]}}`. A `label` tag takes
  `[]`, and every other type at least one value. Several roles, or several values of one
  tag, select what any of them selects. Several tags, and `roles` with `sequence_tags`,
  combine with AND.
- A role means the groups that have it ([splits](../../dataset.md#hold-groups-out-of-training)). A
  dataset without groups has no roles and uses tags. A tag is read from the latest
  revision of the tags, or from the revision that the caller names.
- `mosaic pipeline validate` checks the form and reads no dataset. It refuses any other
  key, an empty `scope` or list of roles, an unknown role and a `scope` on an op that
  takes none, such as `convert-labels`.
- The plan resolves the names. A role that no group has, an unknown tag or a tag
  selection of no entry is a problem at `step_scopes.<step>`, and the step and those
  below it get no run id. A tag value that no recording has, beside one that
  recordings have, is a caution.
- A submitted request records the resolved scopes: a role alone as groups, and a tag,
  alone or with roles, as entries. A later change of roles or tags does not move it. A
  recording that joins a recorded group is covered by a step that has not run yet,
  unless the request scope names entries or the request records the entries it was
  submitted with ([which entries a recipe
  covers](../../concepts/pipelines.md#which-entries-a-recipe-covers)). The held-out
  guard still reads today's roles: when a recorded training group becomes `test` or
  `sealed`, the open request is refused at its fit.
- Only `pipeline plan` and the MCP `plan_recipe` show the cautions on step scopes.
  `pipeline submit`, `run`, `score` and `verify` print none. Plan first.
- mosaic 0.35.0 is the first version that reads `scope`. An older one refuses the recipe
  with `Extra inputs are not permitted`. It lists a request of such a recipe without
  running it, and its cleanup keeps every run until that request ends. A recipe that
  moves its split from flags into `scope` gets a new digest and keeps its run ids.

The flag replaces the recipe's scope of a step for one plan or run. It also writes a
split for a recipe that has no `scope`:

```bash
mosaic pipeline run -m dataset.yaml --recipe @split.json \
    --step-scope 'templates={"groups": ["day3"]}' \
    --step-scope 'score={"groups": ["day2"]}'
```

`day3` has no role here. The fit is refused over a `test` or `sealed` group.
`--step-scope 'score={}'` removes the scope of `score`, which then covers the whole
request. That score includes the training recordings. Use it only to check that the
recipe runs.

SCOPE is a JSON selector, `{"groups": [...]}`, `{"sequences": [...]}` (both together
cover their cross product), `{"entries": [[group, sequence], ...]}` or
`{"sequence_tags": {"genotype": ["wt"]}}`, which stands alone and selects the entries
that have those [sequence tags](run-and-see-what-ran.md#scoping), or `@file.json`. A
bare `--step-scope @scopes.json` holding
`{"templates": {"groups": ["train"]}, "score": {"groups": ["test"]}}` scopes several
steps at once, and a step it names may not be named again by another `--step-scope`.
`plan`, `verify`, `submit`, `run` and `score` take it, and so does an MCP client as
`step_entries`. `--group` narrows the whole request to groups, as `--entry` narrows it
to entries.

- A step scope is intersected with the request's entries, and a step whose identity
  covers its entries, such as `extract-templates`, is named by the narrowed set.
- A step scope for a step with a recipe `scope` replaces that scope, with a caution. The
  recipe's names are then not looked up, and the dataset may lack them. `STEP={}`, or
  `{"step_entries": {"STEP": null}}` in an MCP client, covers the whole request scope.
  That `null` records nothing for a step without a recipe scope.
- A scope for one camera, `<step>@<camera>`, only narrows within the recipe scope.
  Replace the recipe scope by scoping `<step>` as well. `null` under `<step>@<camera>`
  is the empty scope `<step>@<camera>={}`: the recipe scope still applies to that camera,
  with a caution where it takes entries out. An unknown step or camera is refused.
- A step bound or pinned to a run takes no step scope. A recipe `scope` on it is left
  out without a message. A step scope that you give a pinned step is ignored, with a
  caution. One that you give a bound step is refused.
- A step reading another through `inputs` or `tracks` must be narrowed to entries the
  other is asked for. The plan refuses one that is not, at the field that reads it. A
  step that runs nothing, because it is bound, pinned or read only by bound steps, is
  exempt.
- A params reference with `cameras` is checked for each camera, over the entries that
  have it. Any other params reference and `after` carry no such rule: a classifier
  trained on templates drawn from the training groups is applied to the test groups.
- The plan refuses a step scope naming no step, on an op that takes no scope or a
  step `bind` pins, or selecting no entry. A request over training recordings only leaves
  `score` above without an entry, and the plan refuses it. Before the recipe's
  conversion has run, the plan cannot tell, and `score` is refused when it runs. Name
  recordings of each part, or pass `'score={}'` to check that the recipe runs.
  A step whose run id covers its entries has no run id under a scope that selects no
  entry, unless the request records its run.
- Scope the step that fits, `templates` for a classifier, and not the steps above it. A
  scoped step that feeds a pinned fit still runs, and over new recordings a `train`
  scope leaves it no entry. `--step-scope '<step>={}'` removes its scope.
- A `convert-tracks` step takes a step scope, and the request's own scope narrows it
  too. It converts the raw entries that both select, or that the one that is set
  selects, read against the raw files of its format and not the plan's entries. The plan
  refuses a scope that selects no raw file, and one that selects no file naming its
  sequence while leaving every file of several sequences unread, naming the scope. A
  step that reads its tracks must be narrowed to entries the conversion is narrowed to.
  Two requests that scope one conversion to disjoint entries are not duplicates of each
  other.

A request without step scopes is written as before, and older mosaic reads it.

### Fit a t-SNE map and map the rows later

`global-tsne` with `"map_rows": false` fits and saves the embedding and the template
coordinates, and writes an empty table for each entry. A step beside it, such as a
`global-kmeans` that reads the same inputs and templates, runs as usual. A step that
reads the unmapped rows is refused, through `inputs` or through a params field that
reads the table of each entry, such as `pair_filter`. `validate` reports it.

To map the rows, add a `global-tsne` step that names the fit through `model` and run the
recipe again. The finished steps are cached:

```json
{"id": "mapped", "type": "feature", "feature": "global-tsne",
 "inputs": [{"step": "speed"}],
 "params": {"model": {"step": "tsne"}, "perplexity": 50}}
```

Here `tsne` is the fit, the step of the recipe above with `"map_rows": false` added to
its params. A run given a `model` takes neither `perplexity` nor `mapping` from the fit,
so repeat the fit's `perplexity` and set the `mapping` settings meant for this step. An
omitted `perplexity` is 50, and a value other than the fit's moves the points. The
neighbor index, `knn_method` and the thread count come from the fit. See
[Find behaviors without labels](../analysis/discover-behaviors.md#embed-then-cluster).

### Reuse a fit over other sequences

A step that fits, such as `extract-templates`, is fitted on the entries a request
covers. To reuse a fit over other sequences without fitting again, name the finished
request that made it, with the same recipe and a new scope:

```bash
mosaic pipeline plan -m dataset.yaml --recipe @recipe.json --group day3 \
    --applies-request 01J8ZQ4W3N7M2R5K6T9V0XYABC
mosaic pipeline run -m dataset.yaml --recipe @recipe.json --group day3 \
    --applies-request 01J8ZQ4W3N7M2R5K6T9V0XYABC
```

The fitted steps are served from the runs of that request and do not run, and the steps
below them read those runs. The plan lists the locked steps: the fitting steps and every
step they read. A locked step must be as the named request ran it, in its feature,
inputs, `tracks` reference, params, run arguments and recipe `scope`. Params compare as
written. A key restated at its default counts as a change, and the command refuses until
the step is restored. Leave `--tracks-run-id` unset: the tracks variant is the named
request's. `plan`, `submit` and `run` take `--applies-request`, and an MCP client passes
`applies_request_id`.

To serve one step from a finished run instead, `--pin STEP=RUN_ID` (repeatable;
`pins` for an MCP client) pins a step that fits to the run of its storage. It takes no
`--applies-request`, which derives its pins.

### Score on held-out data

A held-out score needs the test data to have taken no part in any fit. Mark the groups
once, then plan a recipe that [scopes its steps](#narrow-one-step-step-scopes) to the
roles, such as `split.json` above:

```bash
mosaic splits set -m dataset.yaml train day1 day2
mosaic splits set -m dataset.yaml test day3
mosaic pipeline plan -m dataset.yaml --recipe @split.json
```

- A step that fits on the entries it covers is refused over a `test` or `sealed` group,
  at the step scope or, with none, at the request's scope. The problem names the groups
  and the step to scope. A step that applies what another fitted is not refused.
  `describe_step_types`, or `mosaic pipeline catalog`, shows which steps fit.
- Roles are the outer limit of a split. A sequence tag only narrows within them, and a
  fit whose tag selects a recording of a `test` or `sealed` group is refused. The guard
  does not know a test set that only a tag marks. A step scope that replaces the
  recipe's can train on it, with the caution as the one sign. A recipe that scopes the
  scoring step by a tag and leaves the fitting step unscoped fits on the tagged test
  recordings with no sign at all.
- `--assume-added GROUP` (`assume_added` for an MCP client) asks a plan what would
  happen if a group joined the dataset. Its cautions list the steps that would fit
  again and those that would only re-score. It reads the recipe and changes nothing. A
  step with a recipe `scope` takes the group only if one of its recordings matches the
  roles and tags, and the caution names each step that would not.
- A plan over the whole dataset names the groups it covers with their roles. It does not
  refuse them: only the fitting steps do.

To score data kept outside the dataset, such as a test file you hold back until the end,
let `mosaic pipeline score` add it to a copy:

```bash
mosaic pipeline score -m dataset.yaml --recipe @split.json \
    --heldout /data/test.npy --multi-sequences-per-file --group-from filename \
    --answers answers.json --out scoring/ --perspective 0 --dry-run
```

`answers.json` names the steps to score, `{"models": {"xgboost": ["classifier"]}}`; a name
with several steps, such as seeds, is reported as their mean and spread. The command
copies the dataset to `--out`, adds the file as a tracks and a labels source of the
copy, converts it with the recipe's own convert steps, and plans the recipe again. It
then compares the run id of every step of the recipe before and after. If one moved,
that step would fit again on data it must not see, and the command exits 1 listing them
under `RUN IDS CHANGED`, having run nothing. Otherwise it appends an `evaluate-labels`
step for each answer, runs the recipe, and writes `test_scores.json` and `test_scores.txt`
to `--out`. A name, or a camera of one, that no evaluation scored is listed under
`unscored` in the JSON, with its reason. With more than one held-out group, each answer
is also scored per group (`per_group` in the JSON, a "by group" block in the text). A
group's score pools the counts of its entries, so a long sequence weighs more than a
short one and a class absent from one sequence does not count as 0, as it would in the
mean of the entries' scores. Its macro F1 averages over the same classes as the run's
report, so a class that the whole group lacks scores 0 in it.

- The held-out files have to be new to the study. The command refuses a held-out tracks
  file that the study's raw tracks index names, or one of a sequence that the study had
  already converted. It also refuses a held-out sequence whose labels are from a file
  outside the held-out labels, such as the study's labels of a sequence with the same
  group and sequence name, and a group and sequence that two label files hold. A warning
  names the held-out entries without labels, and held-out labels without held-out tracks.
  Neither is scored. The conversion in the copy also converts the study's own raw files
  that have no tracks table yet, and those entries are not scored.
- The held-out file is declared as a source, so give the raw format's source options
  (`--src-format`, `--multi-sequences-per-file`, `--group-from`, `--patterns`,
  `--labels-path`) and the evaluation protocol (`--perspective`, `--average-over`) as the
  recipe's own convert and evaluate steps expect them. Without them the conversion
  or the evaluation fails. `mosaic pipeline score --help` lists them.
- A recipe with [per-camera steps](../../concepts/tracks.md#cameras-in-a-recipe) gives
  one score per name and camera. They are not averaged, because the cameras film the
  same animals, and the labels have to hold for the camera that you read. Held-out
  entries of one camera, of a step that is planned per camera, get an item with
  `"camera": ""`. A camera whose evaluation does not finish, also when it lost one
  entry, gets no score. A warning names it, the others are scored, and the command exits
  0. It fails when no evaluation finished, or when the request itself is refused. A fit
  that was not planned before, such as for a camera that only the held-out entries have,
  stops the scoring as a moved run id does.
- A recipe `scope` applies without a flag. Give `--step-scope` only for a scope that
  the run replaced or narrowed, or for a recipe without `scope`. A fit left unscoped
  covers the new group. Its run id then moves and the command stops.
- The command uses today's roles and tags, and so does `pipeline verify`. After they
  change, `score` fits again and `verify` looks for another run, unless `--step-scope`
  gives the old scope. The files that `score` adds join a recipe `scope` only through a
  role.
- `--dry-run` stops after the comparison and prints the plan fingerprint. Pass it back as
  `--expect-plan` to run only if nothing changed meanwhile. `--expect-md5` checks the
  test file's checksum first, which refuses a partial copy.
- The dataset is opened read-only and never written, so the scores never reach it.
  Without `--reuse`, `--out` must not exist. With it, the plan recorded before the data
  joined is the one compared.
- `--heldout` may name a group already in the dataset that has the role `test` or
  `sealed`, which adds nothing to the copy.
- Keep a sealed file out of every source of the dataset and out of an agent's reach. A
  scan finds a file inside a source, and the file is then in the dataset, where an agent
  can read its labels.

### `overwrite` is refused

A step's `params` may not carry `overwrite`. Validation rejects it on presence,
before the dataset is touched, because overwriting mutates content under a stable
address: a downstream reader gets a mixed read that its own `run_id` records nothing
about. Change the params instead, which gives the new work its own address.

## `Pipeline`, when the graph is code you are editing

A live object holding feature *classes*, with a `CallbackStep` escape hatch for a
plain function between layers. Reach for it in a notebook. It cannot express op steps
— for those, use a recipe file.

```python
from mosaic.core.pipeline import Pipeline, FeatureStep
from mosaic.behavior.feature_library import TrajectorySmooth, SpeedAngvel, FFGroups

pipe = Pipeline(default_run_kwargs={"parallel_workers": 8})
pipe.add(FeatureStep("smooth", TrajectorySmooth, {"savgol_window": 5}))
pipe.add(FeatureStep("speed", SpeedAngvel, {}, ["smooth"]))
pipe.add(FeatureStep("ff", FFGroups, {"window_size": 20}, ["smooth"]))

pipe.status(dataset)         # what is already cached
results = pipe.run(dataset)  # execute; cached steps are skipped
```

The third argument lists upstream step names whose `Result` objects are wired into the
feature's `Inputs`. An empty list — the default — means the feature reads tracks
directly.

```python
pipe.add(FeatureStep("metrics", FFGroupsMetrics, {}, ["smooth", "ff", "speed"]))
```

`pipe.run(dataset, force_from="speed")` recomputes from a step onward, and
`pipe.load(dataset)` populates results from cached runs without executing anything —
which is how a notebook picks up where a previous session left off.

`pipe.status(dataset)` has a `refit` column, empty unless a fit's inputs changed since
it was fitted, and then naming what changed. `pipe.load` prints the same as a `Refit:`
line. `pipe.run` fits such a step again without being asked. `pipe.run(dataset,
refit=("classifier",))` fits the named feature steps again even when nothing changed,
and a step whose `run_kwargs` contain `refit=True` fits again on every call. A step that
applies a model ignores `refit`.

Every method and signature is documented in the class's own docstrings; see
[`core/pipeline/pipeline.py`](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/core/pipeline/pipeline.py).

### Per-step overrides

`default_run_kwargs` reach every `run_feature` call; a step overrides them
individually.

```python
pipe = Pipeline(default_run_kwargs={
    "parallel_workers": 8,
    "parallel_mode": "process",
    "filter_start_time": 3600.0,   # skip the first hour
})

pipe.add(FeatureStep("smooth", TrajectorySmooth, {"savgol_window": 5},
                     run_kwargs={"parallel_workers": 10, "filter_start_time": None}))
```

### A function between layers

`CallbackStep` runs arbitrary code between feature layers — computing labels a
downstream feature needs, for instance. It receives `(dataset, results_so_far)`.

```python
def compute_labels(dataset, results):
    """Read metrics output, compute quantile labels, save to dataset."""
    ...

pipe.add(FeatureStep("metrics", FFGroupsMetrics, {}, ["smooth", "ff", "speed"]))
pipe.add(CallbackStep("labels", compute_labels, depends_on=["metrics"]))
```

## Caching across a chain

Each step's `run_id` is a deterministic hash of its parameters, inputs and frame
range, so a step whose output is already on disk is skipped. Staleness propagates: if
an upstream step is not cached, everything downstream is treated as stale regardless
of whether its own files exist.

That is why a chain is cheap to re-run and why changing one parameter re-runs only
what depended on it. [Reproducibility, run_id and
caching](../../concepts/reproducibility.md) has what this does and does not promise.

## Which spelling to reach for

Use `Pipeline` while you are still deciding what the analysis is. Move to a recipe
file when it needs to be reviewed, handed to somebody else, run on a machine with no
notebook, or extended with the tracking and media steps `Pipeline` cannot hold.
[Pipelines as documents](../../concepts/pipelines.md) explains why the file form is
the more capable of the two.
