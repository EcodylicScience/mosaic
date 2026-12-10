# Features and composition

Everything mosaic computes is a **feature**: a registered plugin that reads
standardized tracks, or another feature's output, and writes parquet.

That uniformity is the design. There is no separate model API, no separate storage, no
separate cache. A t-SNE embedding, a trained classifier and a per-frame speed are the
same kind of object, which is what lets them compose.

## Two flavors

**Per-frame and per-sequence** features are stateless transforms. They read one
sequence and write one sequence: `speed-angvel`, `nearest-neighbor`, `pair-egocentric`,
`pair-wavelet`, `temporal-stack`.

**Global** features fit once over a collection and then apply per sequence:
`global-scaler`, `global-tsne`, `global-kmeans`, and every trained model. Fitted state
lands under `models/`, the per-sequence application under `features/`.

Two features exist purely to make a choice explicit rather than to compute something
new. `heading` derives an angle from keypoints under a *named* method; `scale-to-cm`
converts pixels to centimeters using a recorded per-video factor. Both put the choice
into a run identifier, which is the whole reason they are features and not columns a
converter writes silently.

## Inputs must align at one entity level

This is the rule that catches most composition mistakes.

A per-individual result has one row per individual per frame. A pair result has one row
per *ordered* pair per frame. They share only `frame`, so merging them would pair every
individual with every pair and fit downstream on rows that never existed.

mosaic refuses that merge and names both levels rather than performing it, with one
exception: a pair consumer can read per-individual results beside pair results. A table
that names nobody joins by its bins, its arena or the entry
([below](#tables-that-name-nobody)).

Put the input with the finest rows first. A feature that emits `as-input` takes its
level from input 0, and the merge keeps input 0's row order.

An entry in which any input holds no rows while another input loaded rows fails as an
entry error, since the rows would be written without its columns. The run reports the
entry among its failed entries, and a run where this hits every entry fails with all
entries lost.

### Individual results on pair rows

A feature whose `emits` is `as-input` or `pair` (`xgboost`, `sequence-classifier`,
`temporal-stack`, `pair-wavelet`, the global models, `overlay` and the other pair
features) reads an individual-level input after a pair-level input 0 by joining it onto
the pair rows twice. Each pair row gets the focal's values and the other individual's
values as `<column>__id1` and `<column>__id2`, joined on the row's frame (or time) and
the individual. `speed` from `speed-angvel` becomes `speed__id1` and `speed__id2` beside
`pair-egocentric`'s columns. Nothing is written to disk for the join, and the output is
keyed by the pair rows.

Pair rows and an individual input that share no frame or time join on the individual
alone, plus the bins or the arena that both have. A binned `individual-aggregate` widens
onto a binned pair summary this way: each pair's row of a bin gets each individual's
values of that bin.

- Put the pair input first. An individual-level input 0 ahead of a pair input is
  refused, because folding pair rows onto individuals needs a choice among partners.
- A pair row whose `id1` or `id2` has no row in the individual input at that frame is
  dropped. An individual input that repeats a key row, a `(frame, id)` or an `id` with
  its bins or arena, is refused.
- Only the individual input's measurements are widened. Its `id`, `fps`, `label` and the
  other identity and bookkeeping columns are dropped.
- If two inputs would give one widened name, the later one is numbered by its position
  among the inputs, as `<column>__2__id1`.
- An entry whose pair input or individual input holds no rows while the other does fails
  as an entry error, and the run reports it among its failed entries.
- A feature declared `individual` or `unidentified` (`scale-to-cm`, `frame-aggregate`)
  keeps the refusal.
- The join holds the individual table's measurements twice for every partner of every
  individual. A model that keeps every entry in memory, as `sequence-classifier` does,
  pays that for each entry it trains on. Name the measurements to keep with the
  consumer's `columns` param where it has one.

### Tables that name nobody

A table with none of `id`, `id1` and `id2` describes a recording, an arena or a bin
and not an individual. `sequence-aggregate` and the collective measures write such
tables. These rules apply to one that shares no `frame` or `time` with the other input.
A per-frame collective that shares them, as `frame-aggregate` writes, joins on them like
any input, plus the bins or the arena that both have. A table that shares none joins by
the narrowest key it can:

- Both inputs have `bin_start` and `bin_end`, or `arena`: they join on those columns,
  and the key stays one column. A binned `individual-aggregate` beside a binned
  `sequence-aggregate` gives each individual's row of a bin the recording's value of
  that bin.
- Otherwise the table joins by the entry: its row is repeated onto every row of the
  other input within the entry. An `individual-aggregate` beside a `sequence-aggregate`
  without `bin_s` gives each fish row its recording's value. Two such tables join by
  the entry where the one without bins or arena has one row.
- A table joined this way has one row per key: one per bin, one per arena, or one for
  the entry. Where both sides have more than one row the merge is refused.
- A key must hold a value. A row whose `bin_start`, `bin_end` or `arena` is empty is
  refused, and so is a row of the other input that has no row with its key.
- A table that names nobody and has bins or an arena, beside rows that lack them, is
  refused, because its value cannot be repeated onto rows it does not describe. A
  per-bin table cannot join per-frame rows, and a per-arena table needs rows that
  carry `arena`.
- A `subgroup_col` names a subgroup, and a subgroup does not join. A table with one
  row per subgroup joins by the entry where the other side has one row, and is refused
  where both have more. Validation cautions about it, and the run decides by rows.

### What identifies a pair row

A pair result is keyed by `(frame, id1, id2, perspective)`, and every column of that
key matters.

Pairs are **ordered**: with two individuals A and B, a frame carries a row for A
looking at B and another for B looking at A. `id1` is the focal — whose frame of
reference the row is written in — and `id2` is the other. `perspective` says which
of the two orderings the row is, `0` for the first and `1` for the mirror.

That makes `(frame, id1, id2)` alone *not* a key, which is why two pair results merge
one-to-one only when both carry `perspective`. It is also why a feature that rewrites
its columns has to carry `perspective` through: an output that drops it holds two rows
per frame with nothing to tell them apart, and mosaic will then refuse to join those
predictions back to the embedding they came from — correctly, since the key was
destroyed upstream rather than at the join.

The same holds for a model that reads frames in order. An autoregressive model reads
each frame after the one before it, so `arhmm` takes each `(id1, id2, perspective)` as a
sequence of its own and writes those columns, with `group` and `sequence`, beside its
states. `lightning-action` and `sequence-classifier` do the same, and train and predict on
each series in frame order.

A symmetric quantity, such as the distance between the two, is written the same on
both rows rather than stored once. One shape with no special case is what lets any
two pair results join.

### Columns that two inputs write

A later input numbers a measurement by its position among the inputs when an earlier
input writes the same name, as `speed__1` for input 1. The first input to write a column
keeps the name. A param named `speed` reads that input's values. The numbering applies
to every join except the widening of individual results onto pair rows, which writes
`<column>__id1` and `<column>__id2` (`<column>__<position>__id1` where a name collides).
An input without rows still counts as a position. A column that the join keys on stays
one column, and so do the identity and bookkeeping columns of the inputs, such as `id`.
Validation cautions where a step's param names a column of two inputs, and says which
input it reads.

## Keeping every row of input 0

A merge keeps the rows that every input covers. It drops a row of input 0 when a later
input lacks a row for it, and it leaves out an entry when one input lacks the entry. A
step that must keep every row of input 0 declares `join` in its `run` block, and the
later inputs are merged onto input 0 row for row:

```json
{"id": "speed_join", "type": "feature", "feature": "individual-aggregate",
 "inputs": [{"step": "bbmetrics"}, {"step": "speed_bins"}],
 "params": {"columns": ["speed_median", "speed_median__1"], "aggs": ["mean"], "bin_s": 300},
 "run": {"join": {"missing": "keep", "extra": "drop"}}}
```

`run_feature` takes the same declaration as `join=InputJoin(missing="keep",
extra="drop")`, and `InputJoin` is exported from `mosaic.core.pipeline`. It has two
fields:

- `missing` sets the fate of a row of input 0, or of the inputs already merged onto it,
  when a later input lacks a row for it. `"keep"`, the default, keeps the row with the
  later input's columns empty. `"refuse"` fails the entry.
- `extra` sets the fate of a row of a later input that none of the earlier rows
  matches. `"refuse"`, the default, fails the entry. `"drop"` drops the row and
  records it as a `rows_unmatched` event.

The merge keeps input 0's row order and row count. The inputs join on the keys that the
merge picks without a declaration. A later input must be unique on those keys, or have
one row where it joins by the entry, and an input that repeats a key fails the entry. A
refusal names the input, the count and up to five key values. An input without rows
covers none of the rows: under `"keep"` the entry is written with that input's columns
empty, and under `"refuse"` the entry fails. Where input 0 is empty, every row of a
later input is extra.

- **Entries.** A declared step runs the entries of input 0, where an undeclared step
  runs the entries that every input has. An entry without an output of a later input
  fails as `JoinedInputMissing`. An entry whose rows break the declaration fails as
  `JoinRefused`. Both subclass `EntryRowsMissing`. Each entry fails alone as an
  `entry_error`, the other entries are written, and the run ends `partial`.
- **Types.** A later input's integer columns become nullable integers (`Int64`) and its
  boolean columns nullable booleans (`boolean`) in the merged table, because a kept row
  can lack a value there.
- **Where it applies.** The step needs several inputs. A feature that stacks its inputs
  refuses `join`, and so does `interaction-crop-pipeline`, which joins its inputs on the
  frame alone. Validation reports each at `run.join`, and `run_feature` raises
  `ValueError`. A position that would widen individual rows onto pair rows is refused
  too. Validation reports it at `run.join` where the declared columns guarantee it. At
  run time each entry fails as `JoinRefused`, the run ends `partial`, and a run whose
  entries all widen raises `AllEntriesFailed`.
- **Identity.** A step with `join` gets another run identifier than the same step
  without it, and `params.json` records the declaration as `_join`. A step without
  `join` keeps its identifier.
- **Filters.** The merge reads each entry's whole tables before the step's frame and
  time filters apply. A refusal or a count covers the whole tables, and a window of
  frames does not narrow it.

### What a merge reports

An undeclared merge still drops rows and leaves out entries that another input does not
cover, and the run still ends `finished`. The run-log records each loss. A declared
`extra: "drop"` records its dropped rows the same way, and input 0 keeps every row.

- `rows_unmatched` is one event for each entry and input position that dropped rows. It
  gives the counts and up to five key values of each side.
- `entries_unmatched` is one event for a run with a scope (entries, groups or sequences)
  when the inputs' intersection leaves out entries the scope names. It gives their count
  and up to five of them with the inputs that lack each. A run without a scope reports
  none.

`mosaic status` and `mosaic run` print `entries_rows_unmatched`, the number of entries
with a `rows_unmatched` event, and `entries_unmatched`, the count of the other event. A
step that must keep every row declares `join`.

## Arenas

A tracks table that `assign-arenas` wrote names each row's `arena`, the tank of its
body center (see [Arenas](../dataset.md#arenas)). A feature that pairs individuals pairs
only those of one arena, so two fish of two tanks never form a pair row. A table
without `arena` pairs every two individuals, as before.

Each feature declares how it relates individuals:

- **`none`**: it measures each individual alone, such as `speed-angvel` or `heading`.
- **`arena-aware`**: it pairs within one arena, or reads pairs that its input formed
  so. The `pair-*` family, `approach-avoidance`, `orientation-rel`,
  `neighbor-delta-response`, `interaction-crop-pipeline` and the pair branch of
  `temporal-stack`.
- **`arena-blind`**: it measures across individuals without arenas, such as
  `nearest-neighbor`, the group metrics (`collective-motion-metrics`, `ffgroups`,
  `ffgroups-metrics`, `local-order-metrics`), `social-motion-summary`,
  `attention-target`, `nn-delta-response` and `nn-delta-bins`. A run fails such a
  feature on an entry whose input holds two or more arenas, or whose recording has a
  layout of several arenas while the input names none. `run_feature` serves no output
  it cached before such a layout was declared. A `Pipeline` or recipe step whose run is
  already complete is not run again and keeps that output. Recompute it after declaring
  the layout, with `mosaic run --feature ... --overwrite` or
  `Pipeline.run(force_from=...)`. Run such a feature on a recording of one arena.

## Which tracks a feature reads

A dataset can hold several **tracks variants**: the same entries converted by different
recipes, each in its own `tracks/<variant>/` directory. A TRex conversion and a
DeepLabCut import of the same recording are two variants.

When an entry carries exactly one, it resolves silently. When it carries two genuinely
different recipes, mosaic **raises rather than guessing** — because picking one would
be a silent wrong answer, not an error. Naming the variant answers the refusal.

Different entries carrying different variants is legal and expected: some sequences
tracked, some imported.

The resolved variant enters the feature's run identifier, so a result computed from one
recipe can never be mistaken for the same feature computed from another.

## Reading across a sequence boundary

A windowed feature needs frames from beyond its sequence's edge. `overlap_frames`
supplies them within a **continuous group**, a group whose sequences are declared to be
time divisions of one recording rather than independent trials. Only those sequences
have neighbors. Every other sequence, in the empty group or in a group used as a
namespace, reads only its own frames, and the run prints one note counting them. One
overlapped step can therefore run over a dataset that mixes both. Each sequence's result
records the neighbors it read. Declaring a group, adding a sequence to it or converting
a neighbor again recomputes the sequences whose neighbors changed, and the next run
serves the rest from the cache.

The declaration is checked, not trusted. mosaic verifies that the recorded frame
extents are disjoint and increasing, and names both sequences and both ranges when they
are not. Neither half is sufficient alone: no measurement can establish that two
sequences divide one recording rather than being two recordings numbered consecutively,
and no declaration can be trusted about an axis that exists to be read.

A 6-hour recording is either one sequence covering six hours, or a continuous group
whose sequences are its half-hour divisions. It is not a group of independent
half-hours, in which one frame number would name a different moment in each.

See the [features reference](../reference/features.md) for every registered feature and
its parameters.
