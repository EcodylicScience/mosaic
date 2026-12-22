# Keep a dataset organized

A dataset accumulates: tracker working directories, transcode derivatives, feature
runs from parameter sweeps, index rows for files that have since moved. These are the
commands for seeing what is there and reclaiming what is not needed.

## What does this dataset hold?

```bash
mosaic inventory -m dataset.yaml
mosaic inventory -m dataset.yaml --kind feature --json
```

`mosaic inventory` reports every computed artifact, its identity, and its
**coverage** — which entries exist, not merely whether something does. That
distinction is the point: "the t-SNE ran" and "the t-SNE covers all forty sequences"
are different facts, and only the second one lets you trust a figure.

Status is **derived at read time, never stored**:

| Status | Meaning |
| --- | --- |
| `absent` | nothing of this is on disk |
| `partial` | some keys covered, some missing, nothing damaged |
| `complete` | coverage answers for everything wanted |
| `complete-but-drifted` | complete, but a recorded source has moved |
| `inconsistent` | the index and the files disagree |

A recipe rerun recomputes the drifted entries of a feature step and serves the rest.
A run whose rows predate a recorded composition reads `complete-but-drifted` until its
next run.

A run is measured against the sequences it was asked for. A template sampler run on the
training sequences, or a classifier applied to the test sequences through a step scope,
reads `complete` when it has all of them, and `partial` only when it lost some. A run
started without a scope was asked for every sequence. It reads `partial` once the
dataset gains one, and running it again fills it in. A step that depends on its scope
makes a different run over more sequences, and its run does not read short of them.

Truth is on disk, so a stale view is impossible rather than merely unlikely.
`inconsistent` names files ahead of rows only on a run that has finished or ended:
outputs are written before their index rows, so files ahead of rows is what a run in
progress looks like, not damage. A run that stopped without finishing, as one does
when its last index write fails or its process is killed, reads `inconsistent` once
every attempt in its run-log has ended. A recipe rerun then computes the entries
that have no file and records the rows of the files that have none.

`--entry`, `--status-not` and `--tracks-run-id` narrow the listing, and `--limit`
pages it: the last line names the `--cursor` that lists the next page. Each artifact
has a `ref`, such as `feature/speed-angvel__from__tracks/0.2-6ce34fc21e`, and
`mosaic inventory show <ref>` reports that artifact with its recorded params and the
entries behind its counts:

```bash
mosaic inventory -m dataset.yaml --status-not complete --limit 20
mosaic inventory show feature/speed-angvel__from__tracks/0.2-6ce34fc21e -m dataset.yaml
```

Two narrower listings: `mosaic sequences` lists the entries of the media and tracks
indexes, and `mosaic features list` / `mosaic tracking list` enumerate the registries.

```python
from mosaic.core.pipeline.inventory import inventory_wire
from mosaic.tracking import dataset_inventory

found = dataset_inventory(ds)
inventory_wire(ds, found, status_not=["complete"], limit=20)
```

## Reclaiming and repairing

| Command | When |
| --- | --- |
| `mosaic reindex` | Files were deleted underneath the index; drops rows whose files are gone |
| `mosaic reprobe-media` | Media metadata is wrong or missing; re-probes in place |
| `mosaic reconcile` | The identity scheme moved in a mosaic upgrade; re-addresses artifacts |
| `mosaic sweep-tracking` | Reclaim tracker working directories that are finished and past their window |
| `mosaic prune-media` | Delete transcode derivatives and store exports no forward link reaches |
| `mosaic prune-exports` | Delete the current store exports, as for a finished project |
| `mosaic prune-joined` | Delete joined exports an earlier `export-joined` version made |
| `mosaic upgrade-tracks` | Rescale centimeter-era TRex tables to pixels |
| `mosaic pipeline plan --cleanup superseded` | List the feature runs a recipe's new params superseded, and which may go |
| `mosaic pipeline retire` | Remove the runs of recipes you no longer keep, without submitting a recipe |

`sweep-tracking` is the one that matters for disk: raw tracker output under
`_tracking/<tool>/<run_id>/` is often far larger than the parquet it produced, and it
is only needed until the bridge has run.

`prune-media` keeps a current store export. When a project is finished,
`mosaic prune-exports` deletes those too and clears each store's link to them, and
`export-store` makes an export again when a tool needs it. It is a dry run until given
`--apply`. It keeps and lists an export that holds a playback link, one whose store is
not indexed or not on disk, and one made with other export parameters. Run it when no
queued job reads the exports. `--min-age-hours` protects newly written files only.

### Superseded feature runs

Changing a step's params gives it a new run in the same storage, and the old run stays
on disk. Plan the recipe with `--cleanup superseded` to list those other runs, each
removable or kept with its reason, and submit with the same flags and the plan's
fingerprint to remove the removable ones after every step has finished:

```bash
mosaic pipeline plan   -m dataset.yaml --recipe @recipe.json --cleanup superseded
mosaic pipeline submit -m dataset.yaml --recipe @recipe.json --cleanup superseded \
    --expect-plan <fingerprint>
mosaic pipeline run    -m dataset.yaml --request <request id>
```

`mosaic pipeline run --recipe` takes the same flags. Planning writes nothing. A run is
kept when its feature is costly to fit again (a GPU model, kpms, VAME, an overlay), when
its `params.json` is missing, when an attempt that may still run names it or reads it,
when another request holds it, when it covers entries or a fit its replacement does
not, when it is younger than `--min-age-hours` (24 by default) or among the
`--keep-newest` newest (1 by default), and when a kept run reads it. Only the storages
the recipe names are touched, never tracks, models or media, unless you retire an
earlier recipe (below). A dataset that a service manages refuses a cleanup.

#### Runs in a storage the recipe no longer names

Rebuilding a recipe so that a step reads something else, or dropping a step, moves its
storage, and the old storage is outside every later plan. `--cleanup superseded` lists
the saved recipes whose requests wrote runs. Pass one's digest to `--retire` on the plan
and again on the submission, and the runs its requests wrote become candidates in any
storage:

```bash
mosaic pipeline plan -m dataset.yaml --recipe @new.json --cleanup superseded \
    --retire <digest of the old recipe>
mosaic pipeline run  -m dataset.yaml --recipe @new.json --cleanup superseded \
    --retire <digest of the old recipe> --expect-plan <fingerprint>
```

A retirement lasts for that one plan or submission. It reaches only runs the retired
recipe's requests wrote, not a run they found already done or pinned, nor a run a
notebook also used, and the rules above still apply to each, so the newest retired run
of an abandoned storage stays unless you pass `--keep-newest 0`. A recipe with a request
that has not ended, and the recipe being planned, cannot be retired.

Each removed run's `params.json` is recorded in the cleanup's run-log, which
`mosaic status --execution-id <cleanup id>` reads, so the run can be computed again.
Removing the newest run of a storage changes what a reference that names no run id
reads, which `--keep-newest 1` avoids.

`upgrade-tracks` **refuses** a table that does not record its conversion factor,
rather than guessing one. Nothing can divide back out a number nobody wrote down.

### Retiring a recipe without a submission

Removing an old version of a pipeline, or a pipeline with its results, needs no new
recipe. `mosaic pipeline retire` takes the digests of the recipes to retire and the
pipelines that stay, and judges the runs the retired recipes' requests wrote by the
rules above. `mosaic pipeline plan --cleanup superseded` lists the digests. Each
`--keeper` is a recipe, as a path, `@file.json`, `@-` or inline JSON, planned over the
scope `--entry`, `--group` or `--tag` names, or over every entry when none is given.
Without `--apply` the verb is a dry run: it writes nothing and prints a fingerprint,
each run with its reason for going or staying, and each digest it did not retire.

```bash
mosaic pipeline retire -m dataset.yaml --retire <digest of the old recipe> \
    --keeper @current.json
mosaic pipeline retire -m dataset.yaml --retire <digest of the old recipe> \
    --keeper @current.json --apply
```

When an entry holds two tracks variants, give `--tracks-run-id` the variant the
keeper's pipeline was submitted with, and again with `--apply`. Without it the keeper
cannot choose a variant and keeps every run of its storages in that entry, so nothing
there is retired (each run shows as `keeper_unresolved`). `--tag` lowers to the
latest tag revision each time the verb runs, `--apply` included, and each keeper is
planned at the revision that run resolved. A tag edited after the preview changes which
entries `--apply` judges, so run the preview again before you apply.

`--apply` judges every run again and removes the ones still removable, so a run that
stopped being removable since the preview stays. `--json` prints the plan, or with
`--apply` the report, whose status is `partial` when a removal failed. The verb exits 1
when every removal failed and 130 when cancelled. `--keep-newest` keeps that many of
the newest runs of each storage (1 by default) and `--min-age-hours` keeps every run
younger than that (24 by default), so the newest run of each storage stays unless you
pass `--keep-newest 0`.

It never removes a run a keeper's plan expects or reads, a run another request recorded,
binds or pins, a run a notebook also used, or a run of a request that has not ended. It
never touches tracks, models or media. A digest that names no readable recipe, or that
is a keeper's own recipe, is listed as not retired and left out. A dataset that a
service manages keeps every run. Each removed run's `params.json` is recorded in the
run-log of the `retire-recipes` run, which `mosaic status --execution-id <id>` reads, so
the run can be computed again.

### After an upgrade that moves an identifier

`reconcile` is what a mosaic upgrade calls for, and 0.13.0 is one. Twelve run
identifiers move in it, because which media a run covered used to decide what its
outputs were called: six tracker run roots, the four `resample-tracks` variant
directories and their tracks-index rows, and the `transcode` and `export-store`
identifiers, which name no file. Run it without `--apply` first; it reports and
writes nothing.

```bash
mosaic reconcile -m dataset.yaml
mosaic reconcile -m dataset.yaml --apply
```

It **re-addresses** an artifact rather than recomputing it, so this is a rename pass
and not a re-run. Nothing is decoded again and no derivative is re-encoded.

Reconcile removes no run directory and no output file. A run it reports and leaves,
because its inputs cannot be confirmed unchanged, stays on disk beside the run that
replaces it. Every later pass reports it again until you remove it or recompute it
under its recorded identifier.

`--apply` takes the whole dataset to itself. While it runs, a `mosaic run`, a tracker, a
track or label conversion or any other write of the dataset refuses to start and names
the pass, and `--apply` itself refuses at once, naming the holder, while a run or
another pass is going. Wait for the runs to end, or stop them, and apply again. The
exclusion holds across machines only on a filesystem whose locks reach them, such as NFS
with locking. On Windows neither side takes the lock: `--apply` runs without refusing,
runs and other writes do not refuse beside it, and you keep other writers of the dataset
away while it runs. The recorded moves and `--stop-on-error` below work there as
elsewhere.

Add `--stop-on-error` to stop at the first error a pass would otherwise list and go on
from, such as a target directory that already exists. The pass then changes nothing
after it and names what it had already applied. A dry run still lists every error.

A pass cut off while moving a run, by a killed process or a full disk, records the
move first. Run `--apply` again and it finishes the move, reports it as relocated and
leaves the run where its new identifier says.

One thing it cannot repair: a pipeline request still in flight. `Request.entries`
became `Request.scope`, request models forbid unknown fields, and there is no
migration, so a `.mosaic/pipelines/requests/*.json` written before the upgrade fails
to load. A submission whose steps have finished keeps its results, which are
addressed by `run_id`. Resubmit one that is still running.

## Describing the dataset

`mosaic notes` holds free text. `mosaic tags` holds typed attributes — `label`,
`text`, `int`, `float`, `bool`, `categorical` — validated against declared
constraints.

These describe the *dataset*. The per-sequence tags that group sequences for analysis
are a different thing: one table, which `mosaic sequence-tags` writes from a CSV
([Sequence tags](../../dataset.md#sequence-tags)) and the API that manages a project
writes. Each save is a new revision, and a dataset with an API project takes its tags
from the project, so the import is refused there.
