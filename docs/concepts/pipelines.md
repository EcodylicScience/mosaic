# Pipelines as documents

A pipeline in mosaic is a **document**: a JSON recipe of steps and the references
between them, validated against the real registries, resolved against a dataset into
a plan, and then run.

That is a deliberate choice over the more obvious one — a pipeline as a live object —
and the two coexist. `Pipeline` holds feature *classes* and a `CallbackStep` wrapping
a live callable, so it has no wire form at all. A recipe has nothing but a wire form.

## What the document form buys

**It is portable.** A recipe never carries a resolved `run_id`, because those are
dataset state, and never carries an entry list, because those are about one dataset.
So the same file runs over several. What is specific to one submission — which
entries, which pinned artifact, which resolved feature versions — lives in a
`Request` beside the recipe rather than inside it.

**It can be checked before anything happens.** Validation runs before the dataset is
touched and reports all of its problems at once. It decides from declarations alone,
with no dataset at all. An editor can therefore refuse a wire as it is drawn. Each
feature declares the entity level of its output. Each feature mosaic registers also
declares the columns it reads from its merged input (`requires`) and the columns of its
output (`provides`). A feature registered outside mosaic may declare neither. Validation
walks the recipe and works out, for each step, the columns its input is guaranteed to
contain and the columns it may contain. A required column absent from every input is a
problem, and the problem names the inputs providing it. A step that reads several
cameras is checked against the columns of each view instead, and the problem names the
cameras that lack the column. A required column is a caution when an input may contain
it. The tracks may contain each column allowed by a schema.
They may also contain columns outside every schema and feature declaration, such as
SLEAP's `poseP0`. A column that an undeclared feature may produce is a caution too. A
caution does not block a run. A step whose feature does not declare its requirements is
listed as unchecked, and the columns that it reads are not checked. Some output columns
follow from a column of the input, as `angvel` of `speed-angvel` follows from `ANGLE`. A
plan reads the columns of the tracks tables and cautions at a step whose output will or
may lack such a column. The same declaration
is checked against each entry's merged frame before the feature runs. Validation and
execution therefore agree on the columns a feature reads. The sharpest refusal is a
multi-input join of mismatched entity granularity. Merging such inputs on the frame
alone pairs every row of one input with every row of the other in the same frame.

**It can hold an op.** `Pipeline` cannot express a tracker, a conversion or a
transcode; a recipe can, which is why a whole workflow from raw files or video to a
scored classifier is one document rather than a shell script wrapping a notebook.

**The dataset records what was applied to it.** On first use the recipe is copied to
`<dataset>/.mosaic/pipelines/<digest>.json`.
The digest is taken over the recipe's canonical form: keys sorted, defaults filled,
and a whole number in a step's `params` written as an integer, so `5` and `5.0`
name one recipe.

## One place per fact

Cross-step references sit at the exact site they substitute — inside `inputs`, inside
`tracks`, inside a `params` field. There is no `edges` array, so there is nothing that
can drift from the step bodies; the edge list is a derived view. The one explicit list
is `after`, and it corresponds to nothing in any payload because it is ordering only.

## Planning resolves everything, and commits to nothing

`plan_pipeline(ds, recipe)` resolves every step in one topological walk and submits
nothing. Step A's identity is a function of its parameters, B's of its parameters plus
A's identity, C's of B's. The walk terminates because every term is either in the
recipe or already on disk: a feature-to-feature edge reads nothing, and a tracks
variant is *minted* from the recipe's settings rather than read back from tables no op
has written yet.

**A resolved identifier is never load-bearing at execution.** It drives the preview,
the estimate, the validation and the decision to enqueue. It never skips a step and
never enters a downstream job's payload — every step resolves its own identity at its
own start. A submitted identifier is a prediction, not an instruction.

On request, a plan also [estimates what each step
costs](../guides/pipelines/run-and-see-what-ran.md#what-a-step-will-cost-and-a-probe-of-it).
The fingerprint does not cover the estimates, and a submission computes none. A
calculated memory figure above 80% of the free memory adds a caution. The caution
depends on the free memory of the machine that plans, and it does not refuse a plan or a
submission.

## A graph that converts its own data

A `convert-tracks` or `convert-labels` step names the variant it writes from its
settings alone, so a step reading it through a `tracks` or `labels` reference is named
before the conversion runs. Which entries the conversion writes is not known until it
runs. On a dataset with no tracks yet, a step whose identity covers its entries, and
an op that is asked for entries, are left unresolved with the conversion as the
reason, rather than named over no entries. Each is named at its own start, when the
tracks exist. A conversion step with no scope converts every entry of its raw files, and
on a dataset that already holds tracks the plan covers those. A step scope or the
request's scope narrows a conversion to the raw entries it selects, and two requests
that scope one conversion to disjoint entries are not duplicates of each other. A
conversion that loses entries reads `partial`: a step that does not depend on its scope
computes what converted, and a step that does is refused until the request allows
partial results.

## Which entries a recipe covers

A selector that names entries covers those. With no scope, or under a group or sequence
selector, a recipe covers the entries that have tracks. One with a step that turns
videos into tracks, a tracker or an `infer-*` step, also covers the videos that have no
tracks, so the same recipe run again tracks the videos added since. A submitted request
keeps to the entries that it was submitted with: those that its plan covered and those
that its conversion steps had yet to convert. A video or a raw file added while it runs
waits for the next submission, also when another run tracks or converts it. The entries
of a raw file that names no sequence are covered whenever the file was added. A video
that arrives for an entry submitted with tracks or a raw file to convert is still
tracked. A recipe that would cover no entry and converts no tracks is refused at
submission. Steps that only derive tracks from tracks, such as `resample-tracks`, add no
video, and neither does a tracking step with `convert_to_tracks` off or one that a bind
leaves unread. A step whose identity covers its entries, such as a global fit, gets a
new run id when the entries change. Narrow the request to leave videos out. A step scope
on the tracking step alone leaves the steps below it without their tracks, and they are
refused.

A recipe that also converts raw files gives an entry with both a raw file and a video two
tracks variants, and so does a tracking recipe over an entry converted earlier. Every
feature step of such a recipe that reads the tracks needs a `tracks` reference that names
one, or a step scope that keeps the entry out of the tracker or of the conversion. The
plan refuses a step without it.

## A step scope narrows one step

A request names the entries a graph covers. `Request.step_scopes` narrows single steps
within them, so one request can fit on the training groups and score on the test
groups. A step's target is the request's entries narrowed by its scope, and its
identity, its coverage and what it is asked for are measured over that target.

The data a step reads must be there for every entry of its target, so a step reading
another through `inputs` or `tracks` is refused when the other is narrowed to fewer of
them. The same holds for each camera of a params reference with `cameras`, over the
entries that have it. Any other params reference is exempt from this rule. A fit read
through one covers the entries of the step that made it. A table read through one has
rows for the entries of its step alone, and a
[definition](../guides/analysis/write-your-own-feature.md#read-another-runs-table)
decides what to write for an entry without a row. A request that narrows no step is
written without the field, and planned and fingerprinted as before.

A recipe can name the split itself, as `scope` on a step:

```json
{"id": "templates", "type": "feature", "feature": "extract-templates",
 "inputs": [{"step": "speed"}], "params": {"n_templates": 2000},
 "scope": {"roles": ["train"]}}
```

It names split roles (`train`, `test`, `sealed`), sequence tags or both, which combine
with AND. The recipe names no entry and no group, which keeps it portable. The plan
resolves the names on its dataset to an ordinary step scope. A submitted request records
the resolved scope, and no later plan of it looks a name up. A caller's step scope for
the step replaces the recipe's, and one for `<step>@<camera>` narrows within it. A step
bound or pinned to a run takes neither. See [step
scopes](../guides/pipelines/chain-steps.md#narrow-one-step-step-scopes).

## A fit is asked for all of its scope

A step whose result depends on which entries were in scope is asked for its *whole*
scope, never for the remainder. Its identity **is** its scope, so a fit over what is
left, recorded under the name of a fit over everything, is exactly the silent wrong
answer the scheme exists to prevent. A step with no scope dependence gets the
remainder, as it should. `pair-posedistance-pca` is the first when it fits and the
second when it is given a `model`, which applies a basis fitted by another step.

Which entries a fit learns from can be named elsewhere than in its scope. The classifiers
`xgboost`, `sequence-classifier` and `lightning-action` train on the entries of their
`templates` run, and a `probability-ensemble` with `weights: fit` chooses its weights on
the entries of its members' fold table. `tune-threshold` and `calibrate-probabilities`
choose their thresholds and maps on the entries of their input's fold table. Their
identity holds no scope, so widening one to the test groups is the same run: the stored
fit is applied to the new entries and nothing fits again. For the two networks, the
blend, `tune-threshold` and `calibrate-probabilities`, the first request has to
cover the training entries, and is refused otherwise. The same holds for `arhmm`, `kpms`,
`vame`, the identity models and `pair-posedistance-pca` when given a `model`. The identity
models only load their model: their tables copy their input, and nothing applies an
identity model yet. The template
steps, `fit-label-map` and any of these without a `model` are still asked for the whole of
their scope, so scope them to the training groups once and apply what they fitted from a
second step.

A step that applies a model saves none, so its run cannot be the `model` of another
step. Name the step or the run that fitted. Validation refuses a recipe step named as
`model` that applies one itself. A plan and a run refuse such a run named by its id, and
their message names the run it applied. The warm start `init_from` of
`sequence-classifier` is checked the same way.

A `model` or `init_from` that gives only the feature reads that feature's one fit. It is
refused with `definition_model_missing` (reason `unpinned`, the fits in
`detail.candidates`) when the storage holds more than one fit, whatever their params,
scope or version, linked datasets' fits included. A fit is a run that holds a model file.
It is also refused when the latest run of the feature applied a model. This breaks calls
that name only the feature once a second fit exists, a second `init_from` call after a
warm start included. To name the fit:

- where a recipe holds the fit step, `{"step": "<id of the fit step>"}`;
- from Python, the model artifact's `from_result`, as
  `PairPoseDistancePCA.ModelArtifact().from_result(fit_result)`;
- otherwise, `{"feature": "<storage>", "run_id": "<run id>"}`, with a run id from the
  message.

The cameras of a dataset share one storage, so a feature fitted for each camera holds one
fit per camera and no `model` without a run id picks among them. `{"step": ...}` gives
each camera its own fit. A plan refuses on the fits that exist when it is made: a recipe
whose own steps write the second fit and whose apply gives only the feature is refused at
the apply step, after the fits ran. In a notebook `Pipeline` with such a step, `status()`,
`load()`, `clean()` and `run()` raise for the whole pipeline.

That asymmetry is also why a coverage shortfall is **refused** rather than proceeded
through, and refused only for a scope-dependent step. A scope-free step over 89 of 90
entries writes 89 correct outputs under the identifier they belong to, and the
ninetieth arrives later under the same one. A scope-dependent step over 89 writes
*one* artifact that is not the one anyone asked for, under a name saying it is.
`allow_partial` (`--allow-partial` at the CLI) is where a decision to proceed
regardless is recorded, and it answers
that question alone — a moved version or a disagreeing tracks variant is not a
question about how much, and no flag unlocks them.

## A held-out group is not fitted on

A score on data that a fit has seen is not a held-out score, and a scope-dependent fit
makes it easy to arrive there without noticing: widen a step from the training groups to
the whole dataset and its identity changes, so it fits again, this time on the test groups
too. The dataset can name its held-out groups
([`splits`](../dataset.md#hold-groups-out-of-training)), and the plan then refuses a step
that is both scope-dependent and a fit (`fits` in the step catalog) over a `test` or
`sealed` group. A step that is scope-dependent and learns nothing, such as
`evaluate-labels`, may cover them. So may a step that applies a fitted model, because the
model is named by the step that fitted it and not by the entries it is applied to.

Data that arrives after the fits is the same question asked later. Adding a group
changes the entries of every scope-dependent step that covers it, so each one's
identity moves and the recipe is not the one that was fitted. `assume_added` on a plan
asks that before the data exists, and `mosaic pipeline score` checks it by comparing
the run id of every step of the recipe before and after the data joins. Both name the
steps that would fit again. A step whose scope is narrowed to the training groups does
not move, which is why the protocol scopes every fit. A recipe with
[per-camera steps](tracks.md#cameras-in-a-recipe) is scored once per camera, and the
scores are not averaged. A scoring covers the entries that have tracks and the held-out
ones, so a video added to the study since the fits is not tracked.

## A refusal names its reason

A refusal is a failure that names its reason, which tells it apart from a crash.
`mosaic pipeline run`, `mosaic run` and `mosaic track` exit with code 65 and print the
reason. Under `--json` they print one object with `"status": "refused"` and the
`reason`. From Python a refusal is raised as a `Refusal`
(`mosaic.core.pipeline.refusal`), with `reason` and a `detail` with the numbers
behind it. A pipeline step's refusal is its subclass `StepRefused`. The run log
records the attempt as `failed`, with the reason beside it.

The reasons form a closed set, such as `coverage_shortfall`, `version_moved`,
`variant_mismatch` and `undecodable_codec`. Each reason except `coverage_shortfall` is
fixed at its cause, and the step then runs again.

## Failed entries: waiting and quarantined

A pipeline step that fails on one entry records the failure under
`<dataset>/.mosaic/claims/`, and the count carries across resubmissions. The count
decides what happens to that entry next:

- **Waiting.** After a failure the entry is not retried for a minute, and for two
  minutes after a second failure. A step that meets a waiting entry runs without it this
  time and records no decision about it. A step whose only remaining entries are waiting
  does not run them and, without `allow_partial`, stops with `coverage_shortfall`. Run
  it again after the wait to compute them.
- **Quarantined.** After three failures the entry is no longer attempted. A step whose
  scope holds it is refused with `coverage_shortfall`, naming the entry. With
  `allow_partial` the step proceeds without it, and that exclusion is recorded for that
  request only. For a fit this is a fit over fewer entries, named for the entries it
  covered. The request then reads `partial`, and `mosaic pipeline status` names the
  entry.

An entry's failure is counted only when the same attempt computed another entry. An
attempt that does not compute any fails as a step and does not count against an entry.
The same holds for an unreachable raw file of an entry whose [tracks table is not
stored](../guides/tracking/import.md#convert-without-storing-the-tables). A share that
is offline as a whole quarantines no entry. One missing file counts against its entry in
each attempt that computes another entry.

A success clears an entry's record. To retry a quarantined entry once its input is
fixed, delete its record: the files in
`.mosaic/claims/entries/<name>/<run_id>/<group>__<sequence>.facts/` (`<sequence>.facts`
when the group is empty), one per failure, each holding its error. A dataset first run
by an earlier release may also hold `<group>__<sequence>.json` beside that folder, which is
part of the record. `<name>` is the step's directory under `features/`. Keep the rest of
`.mosaic/claims/`, since it is the only record of which entries are known to fail.

---

To build one, see [Chain steps into a recipe](../guides/pipelines/chain-steps.md).
