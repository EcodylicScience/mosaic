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

A recipe step fails when an input of an entry that already has a result holds no rows
for it any more. The earlier result stays, and the error names the entries. Restore
their rows, leave them out of the scope, or pass `--allow-partial` to go on with the
earlier result, which the run warns about. A scoring has no `--allow-partial`: restore
the rows and score again.

A step that loses an entry to another error keeps the entry's earlier result too.
`pipeline score` names such entries in its warnings.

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
| `mosaic reconcile` | A mosaic upgrade moved identifiers, or [tracks name no camera](#tracks-of-several-cameras-that-name-none); re-addresses artifacts |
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
when another request holds it, when it covers entries, a camera of an entry or a fit
that its replacement does not, when it is younger than `--min-age-hours` (24 by
default) or among the `--keep-newest` newest (1 by default), and when a kept run reads
it. `--keep-newest` counts per storage, and the cameras of a step share one, so
the default keeps the newest run of one camera only. Only the storages the recipe names
are touched, never tracks, models or media, unless you retire an earlier recipe (below).
A dataset that a service manages refuses a cleanup.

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
reads, which `--keep-newest 1` avoids. A built-in's `model` or `init_from` without a run
id is refused while the storage holds more than one fit. After a cleanup that leaves one
fit, it takes that fit only if no later run applied a model
([naming a model](../../concepts/pipelines.md)).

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

The old id of a feature run, a tracks variant or a labels variant stays resolvable. The
apply adds each rename to [the history of renamed ids](../../dataset.md#renamed-ids), moves
the failure records of a renamed feature run (a quarantined entry stays quarantined)
and gives the new id to the run logs of the attempts that ended. Ask the history for the
present id of one that you stored:

```python
from datetime import datetime, timezone

from mosaic.core.pipeline.rename_history import read_rename_history

history = read_rename_history(ds.base_dir)
stored_at = datetime(2026, 11, 3, tzinfo=timezone.utc)
current = history.current(
    "features", "speed-angvel__from__tracks", "<old id>", since=stored_at
)
```

`kind` is `features`, `tracks` or `labels`, and the storage name is the feature's
directory under `features/`, the label kind, or `""` for tracks. The result is the id
itself when it was not renamed. Pass `since`, the time at which you stored the id,
because a run can be written again under an id that was renamed before. `ds` is the
loaded dataset. A rename made before this history existed is not in it.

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

A pass records each move before it makes it. When a pass was cut off, by a killed
process or a full disk, or could not move or write a run, run `--apply` again. It
finishes the move, reports it as relocated and leaves the run where its new identifier
says. A run that could not be moved or written is listed as an error, and the command
still exits 0 without `--stop-on-error`. Read `errors` in the `--json` report from a
script. Until the folder and rows of a run have moved, `mosaic reindex` leaves its index
as it is.

A rename is made once the run's folder and index rows have moved. The rename history, the
failure records and the run logs follow it. When one of these cannot be written, for
example a run log that your user may not write, the run reads as relocated, the runs
that read it follow in the same pass, and `errors` names what is left. Fix the cause and
apply again. Until then, a pass refuses to move another run from or to the ids that the
unfinished rename holds, and lists that as an error too.

One thing it cannot repair: a pipeline request still in flight. `Request.entries`
became `Request.scope`, request models forbid unknown fields, and there is no
migration, so a `.mosaic/pipelines/requests/*.json` written before the upgrade fails
to load. A submission whose steps have finished keeps its results, which are
addressed by `run_id`. Resubmit one that is still running.

### Tracks of several cameras that name none

A tracker or an `infer-*` op names the camera that it reads of an entry of [several
cameras](../../concepts/tracks.md#several-cameras). Earlier releases read one camera of
such an entry and recorded none. On those entries, a read that names no tracks variant
leaves such tracks out. After you upgrade a dataset with several cameras, reconcile it
before you run a feature or a recipe. Until then, a recipe with a tracking step tracks
those entries again, once per camera.

Do not run `mosaic reindex` or `mosaic sweep-tracking` before that. They can remove the
records that tell which camera a variant read, and they warn when they do. Without the
records a variant can move to the id of the wrong camera, or has to be tracked again.
`mosaic reconcile --apply` keeps those records for each variant that it cannot decide.

Start with the dry run, which changes nothing:

```bash
mosaic reconcile -m dataset.yaml
```

**Scoring revisions.** A [scoring revision](../analysis/classifier-scoring-revisions.md)
links its individuals to the tracked objects of a tracks variant by the variant's id.
Reconcile does not change a revision. Once the variant has moved, a revision that links
only the old id labels no tracks. The dry run names on standard error each scoring of
this dataset, and of the datasets it links, whose revisions link a variant that moves,
with the old and the new id. It does not name those of a [dataset that links this
one](#datasets-that-link-a-reconciled-one). When the dry run names one, save a new
revision of that scoring before you apply. It links the same objects under the new id
beside the old one. Save it in the app that wrote the scoring, or with
`write_scoring_revision`, which takes the events of every sequence of the scoring:

```python
from dataclasses import replace

from mosaic.core.annotations.behavior_events import read_behavior_events
from mosaic.core.annotations.projection import write_scoring_revision

scoring, old, new = "7", "<old id>", "<new id>"
latest = ds.get_root("labels_raw") / "behavior" / scoring / "rev3"


def link_new(individual):
    links = dict(individual.links)
    if old in links:
        links[new] = links[old]
    return replace(individual, links=links)


events = read_behavior_events(latest / "events.mosaic.json")
sequences = tuple(
    replace(sequence, individuals=tuple(map(link_new, sequence.individuals)))
    for sequence in events.sequences
)
write_scoring_revision(
    ds,
    scoring_key=scoring,
    events=replace(events, sequences=sequences),
    csv=(latest / "events.csv").read_bytes(),
    origin={"note": f"links {new} beside {old}"},
)
```

`ds` is the loaded dataset. For a revision of a linked dataset, take `latest` from that
dataset's `labels_raw`. Start from the latest revision, here `rev3`. When several
variants move, add all their new ids in one revision. A step that names a `revision`
number then has to name the new one.

Then apply:

```bash
mosaic reconcile -m dataset.yaml --apply
```

In Python, call `mosaic.tracking.register_ops()` before `Dataset.reconcile`. Without it
each of these variants is listed as an error and none moves.

**What moves.** A variant moves to the id of a run that names its camera when each of
its entries has several cameras and recorded evidence confirms that all were read from
the same one. Its folder under `_tracking/`, its run rows and the feature runs over it
move with it, and nothing is computed again. The `--json` report lists each old and new
id.

**What to track again.** Any other variant is reported as `identity_shift_recompute`
with the reason. It keeps its id, and the features over it stay current. A variant also
stays when a run that names its camera already exists. Tracks of `infer-pose` and
`infer-points` 0.1 and 0.2 and of `infer-localizer` 0.1 never move, because those
versions left no record of the camera. Track the entries of several cameras again, once
for each camera, with `--set camera=<name>` on `mosaic track` or `"camera"` in the
`--params` of `mosaic run`. Scope each run with `--entries` to the entries of several
cameras, which keeps it from tracking the other entries again. When the tracker reads a
`preprocess` variant that reads `partial`, run its recipe again first, which adds the
missing cameras. Each of these entries then has one variant per camera. Name the one
that a feature reads with `--tracks-run-id`. The old variant then reads `ok` once [every
camera is tracked with the same
settings](../../concepts/tracks.md#tracks-of-unknown-camera).

**Which feature runs to compute again.** Reconcile reports a feature run on every pass,
until you remove it, when the run cannot follow the tracks that moved:

- It read some tracks of this dataset and some through a link.
- It names another camera than the one that the tracks were read from.
- None of the tracks that it read has a row any more, for example after a link was
  removed.
- Other tracks have the old id now, and nothing tells which of the two it read.

Compute such a run again and remove the old one. In the last case the report also names
a move record. Delete that file instead if the run was made after the move. That gives
up relocating the other runs that wait for the same move.

A run of several inputs from before summary keys were joined is also reported while the
inputs of one of its entries cannot be read. Restore them and reconcile again, or remove
the run and compute it again.

While a linked dataset cannot be read, the runs that may have read it wait, and standard
error names them. Bring the link back and reconcile again.

**What to update by hand.** Reconcile does not rewrite these references. Each keeps the
old id, which [the history of renamed ids](../../dataset.md#renamed-ids) resolves:

- `tracks_run_id` of a request, a script or a command, and a step that `bind` or `pins`
  ties to a feature run that moved;
- `source_tracks_run_id` of `assign-arenas`, `assign-identities`, `resample-tracks` and
  `select-frames`, and the frame selections that `select-frames` recorded;
- `tracks_run_id` of `convert-labels`;
- the links of a scoring revision, which a new revision replaces.

Labels that `convert-labels` placed on a moved variant keep their id and stay readable.
Converting them again over the new id makes a second labels variant. Name the one to
read with `labels_run_id`, or remove the old one.

Tracks that `resample-tracks`, `assign-arenas` or `assign-identities` made from a moved
variant keep their id and name no camera. Reconcile names them on standard error. Run
the op again over the moved variant before you read, draw or crop them. The same holds
for tracks made from a variant that you track again. Render again, with `overwrite`, an
overlay that was made with an explicit `camera` over tracks that name none.

Running the op again writes a new variant and leaves the old one in place. A read that
names no variant refuses the entry while it has more than one variant, such as the
moved one and the new one made from it, so name the new variant. You may remove the old
variant to clean up, which does not end the refusal by itself:

```python
from mosaic.core.scope import Scope

ds.drop_entries(
    scope=Scope(entries=[("<group>", "<sequence>")]),
    run_id="<old id>",
    delete_files=True,
)
```

- Without `run_id` it deletes every variant of the entry.
- List every entry that the old variant holds.
- It returns the number of rows dropped, so 0 means a wrong id.

#### Datasets that link a reconciled one

Reconcile names the scorings of the dataset it runs on and of those it links. In a
dataset that links this one, save the new scoring revisions, update the ids and compute
the feature runs again yourself. The renames are in the history of the reconciled
dataset, not in that of the one that links it: read them with
`read_rename_history` on the reconciled dataset's folder.

## Describing the dataset

`mosaic notes` holds free text. `mosaic tags` holds typed attributes — `label`,
`text`, `int`, `float`, `bool`, `categorical` — validated against declared
constraints.

These describe the *dataset*. The per-sequence tags that group sequences for analysis
are a different thing: one table, which `mosaic sequence-tags` writes from a CSV
([Sequence tags](../../dataset.md#sequence-tags)) and the API that manages a project
writes. Each save is a new revision, and a dataset with an API project takes its tags
from the project, so the import is refused there.
