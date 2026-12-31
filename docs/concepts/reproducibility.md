# Reproducibility, run_id and caching

Every feature run is tagged with a run identifier:

```
run_id = "<version>-<hash>"
```

The hash covers the feature's parameters, its inputs, and the frame range. Identical
inputs and parameters give an identical `run_id`. That single fact produces most of
mosaic's useful behavior.

## What it buys you

- **Re-running costs nothing.** The run is already there, so a script you run twice
  does the work once.
- **Parameter sweeps organize themselves.** Each setting lands in
  `features/<name>/<run_id>/`, with no naming scheme to invent and no chance of two
  settings overwriting each other.
- **A result cannot be silently applied to the wrong input.** Change an upstream
  feature and everything downstream re-addresses, because the upstream identity is one
  of the terms.

Throughput knobs — worker counts, batch sizes — are deliberately excluded from the
hash. Retuning them for a bigger machine does not invalidate a cache, because they
change how fast a result is produced and not what it is.

## Version is a decision, not an accident

The `<version>` segment is declared by the feature, and moving it re-addresses every
run of that feature. That is what a version bump is *for*: it says the meaning of the
output changed, so previous results should not be reused as if they were the same
thing.

Adding a parameter with a default does not need a bump — the hash covers it. Changing
what an existing parameter means does.

## Status is derived, never stored

`mosaic inventory` reports what a dataset holds, and its answers are computed at read
time from what is on disk: `absent`, `partial`, `complete`, `complete-but-drifted`,
`inconsistent`.

There is no inventory database and no filesystem watcher. Every view is a cache thrown
away rather than reconciled, which is why a stale answer is impossible rather than
merely unlikely — and why you can delete a run directory by hand and have the next
inventory simply tell you the truth.

Coverage is which entries exist, never a boolean. "Complete" means every entry in scope
has an artifact, and `complete-but-drifted` means they all exist but a source they were
made from has changed since.

That change is detected by comparison, not by the identifier. A `run_id` covers the
recipe of each input, not its content, so re-converting tracks from changed source files
or re-transcoding media leaves every downstream identifier as it was. Authored labels
have no recipe, so they enter the identifier by their content: editing an id-tags file
or a converted behavior label file gives every feature that reads it a new `run_id`.
What each run read is recorded beside it and compared with the present. A feature run
whose tracks, declared roots or upstream runs changed reads `complete-but-drifted`, and
so does a run that reads a fit fitted again under its run id, or a
[feature definition](../guides/analysis/write-your-own-feature.md#read-another-runs-table)
whose referred table changed. The inventory compares a run that
read a behavior scoring with the scoring's latest revision, while a plan compares it
with the revision that the plan reads. The next `run_feature`, `mosaic run` or recipe
rerun recomputes those entries and serves the rest. A tracker run
over re-transcoded media reports `complete-but-drifted`, and so does an `extract-frames`
run whose video was replaced. A feature run whose rows
predate a recorded composition reads `complete-but-drifted` until its next run. A recipe
plan reads a `resample-tracks`, `assign-arenas` or `assign-identities` step the same way
when its source tables were written again, and a recipe run writes its tables again.

A fit is compared the same way. It records the inputs it read: its training entries'
tracks, declared roots and upstream runs, and the fits it read, such as its templates. A
fit whose inputs changed is fitted again under its run id the next time it runs. Every
step that applies it recomputes. That happens when a training entry is converted again
from changed sources, a declared root or an upstream run moves under one, a training
entry leaves the dataset, a fit it reads is fitted again, or a definition's referred
table changes. `mosaic pipeline plan`, `mosaic inventory` and a notebook's
`Pipeline.status()` name the refit before it runs, and the run prints a line when it
starts fitting. A fit saved before mosaic recorded its inputs is served with one
warning. `--refit` fits a step again on request, and `--overwrite` keeps its meaning: it
recomputes the outputs from the stored fit and does not fit. A fit stored in a linked
dataset is not fitted again from here unless asked. The run refuses and names the link,
and `--refit` fits it into this dataset. A definition with neither `fits = True` nor
`scope_dependent = True` is not fitted by `--refit`, and [declares
`fits = True`](../guides/analysis/write-your-own-feature.md#fits-over-a-referred-table)
to be fitted here.

## A trained model can say what it saw

A model's identifier covers its training data by content, so it is reproducible in the
usual sense. It is also *traceable*, because each step records the one before it:

```
the model              records the prepared dataset it was trained on
the prepared dataset   records each annotation set, revision and content digest it merged,
                       and the pose it narrowed them to
the revision           records what was noted when it was saved -- a database commit, say
```

`mosaic models provenance <run_id>` walks that chain and prints it. Nothing stores the
chain as a whole, for the same reason status is not stored: a summary is a second thing
to keep agreeing with the records it summarizes. When a link is missing the answer
says where it stopped, for instance a model trained from a folder of labels that no
preparation run wrote, or a revision in a dataset that has since been archived.

Only the revision's *content* enters an identifier. Its number is a label, so asking
for "the latest" and asking for the number that resolves to are the same run, and
annotations restored to an earlier state reuse what was computed for that state.

## Checking that a result reproduces

An identifier records inputs, so it cannot tell you that the stored answer is the one
the recipe produces today. `mosaic pipeline verify` can. It plans a finished recipe as
`pipeline plan` does, fits each fitting step again in a scratch directory outside the
dataset, and compares the new fit with the stored run: the entries' outputs, the files
the fit saves and the score of each `evaluate-labels` step, which is scored on the
predictions of the new fit. Nothing is written under the dataset.
A step with `series: "recording"` is checked across its recording: the new fit reads the
entries the stored one fitted on, and each stored entry is decoded again through the
sequences the run read around it.

Most features must match exactly. A feature that trains a network matches exactly on a
CPU at one thread count, and is otherwise held to `--atol`, which is 1e-5 unless you say
otherwise. The tolerance is a decision and not a default to loosen: the same network on
a CPU at the same thread count repeats exactly, but across thread counts on Linux its
probabilities moved by about 7e-3 on average while about 99% of rows kept their most
probable class, and across a GPU and a CPU they move more. The verb fits at one thread
count (`--n-threads`). To check a run that was fitted at another thread count or on a
GPU, raise `--atol` on purpose and read the argmax agreement beside the largest
difference. The verb exits 1 on a difference, and also when it compared nothing, such as
a recipe that has not run, a `--step-scope` the run did not use, or a recipe `scope`
whose roles or tags changed since the run.

## What this does not promise

Determinism is a property of the *code*, and the identifier only records inputs. A
feature that used unseeded randomness or depended on filesystem ordering would produce
a different answer under the same `run_id`, and nothing would notice. mosaic's own
features avoid that; a feature you write must too. [Checking that a result
reproduces](#checking-that-a-result-reproduces) is how you find out, for the fits a
recipe makes, whether the stored answer is the one the recipe gives today. It does not
reach a feature that fits nothing, and it does not tell you why a result differs.
