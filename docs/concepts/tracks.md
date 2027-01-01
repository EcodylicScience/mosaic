# What a tracker reports, and in what units

Every tracker mosaic drives, and every format it imports, produces the same thing: one
parquet table per sequence, validated against a registered schema. An imported file's
table is stored, or [made again at each
read](../guides/tracking/import.md#convert-without-storing-the-tables). Five rules
govern what is in it. Knowing them is what keeps you from comparing quantities that are
not comparable.

## Spatial columns are in one of three spaces

A track table's spatial columns are in the space its schema declares. A tracker, and a
2D converter whose source records pixels, writes **pixels**. Every position, every
distance, every axis length in such a table is in pixels of the source video, whichever
tracker produced it.

Physical units come from the `scale-to-cm` feature, which reads a per-video
`cm_per_pixel` from the media index. They are never stored in the table. Set the
factor with `Dataset.set_media_calibration`, or pass one to the feature directly.

Two other spaces announce themselves in the schema's name:

- **Centimeters.** The `mosaic_cm_v1` schema is for archived data whose factor cannot be
  recovered. It is its own schema family, and a feature run whose scope resolves both
  families is refused rather than mixed.
- **World meters.** The `mosaic_world_v1` schema holds 3D tracks in a world frame:
  meters, right-handed, with +Z up. `X`, `Y` and `Z` are the body center, and keypoints
  are `poseX*`, `poseY*` and `poseZ*`. It has no `camera` column, because a table that
  is already fused across cameras belongs to no one of them. A source that uses another
  convention is converted into this frame when it is imported, and the converter's
  parameters record the transform. A table in the world frame is not a pixel table, and
  the media calibration (`scale-to-cm`) does not apply to it. A source in centimeters or
  millimeters is scaled to meters when it is imported. Converting the values back to the
  source unit can change the last bit of some of them, so a threshold or a bin edge that
  falls on a value can then land on the other side. Convert the bin edges to meters
  instead.

A feature run can also leave a table in another unit than its schema declares.
`scale-to-cm` with `mode="convert"` returns centimeters under the names `X` and `Y`,
and `scale-to-bl` with `mode="convert"` returns body lengths. The run records the space
of its output (`plane_cm`, `body_lengths`), and a feature that reads the table is shown
that space, not the pixels behind it. Run the conversion again to record it for a run
stored by an earlier release.

Each schema family declares its coordinate space, and the overlay and the crop features
refuse a table in centimeters or in the world frame, because a marker placed at those
coordinates lands somewhere else in the frame. A table whose schema declares no space is
drawn as pixels, with a warning. Convert a `trex_v1` table with `mosaic upgrade-tracks`.

Each feature likewise declares the spaces it computes in. A planar feature, such as the
pose and pair features that read `X` and `Y`, refuses a world-frame table, and
`pair-world`, which computes in 3D, refuses a planar one. `pose-egocentric` computes in
every space: it runs the 3D body frame on a world-frame table and the image-plane frame
on a pixel or centimeter table. The run is refused with `schema_family_mismatch` before
anything is computed. A recipe is refused
when it is planned or, for tracks the recipe itself writes, when the step starts.
Features whose computation does not depend on the space (`keypoint-kinematics` measures
in the table's own units) and features that read no spatial column (the aggregates)
accept every space. So do the steps that read only the results of earlier steps
(`global-kmeans`, `global-tsne`, `arhmm` and `xgboost`, for example) and the two
wavelets. `feral`, `hidra`, `vame`, `kpms` and the identity models stay planar.
`pair-posedistance-pca` accepts every space too, and its `dimensions` param decides: at
`dimensions: 2` a world-frame table fails when the step runs, not when it is planned,
and the message names `dimensions: 3`.

## `X` and `Y` are the body center

On every tracker. A world-frame table adds `Z`, the body center's height. For a
pose-only tracker that is the mean of the frame's keypoints; for one that measures a
centroid, its own.

A producer that reports one position per detection and no centroid writes that
position as `X` and `Y`. A point model (`infer-points`, `infer-localizer`, or TRex on a
point model) writes the point it was trained on, and a pose with one keypoint writes
that keypoint. Either is the body center only when the annotated point was. The
model's preparation records the point: the keypoint name for `prepare-training-data`,
and for `convert-points` the CVAT `label` of the annotated points. A `convert-points`
run refuses an export in which one class holds points of more than one label. The
tracks table does not record which point it holds, so check what each model was trained
on before you compare tables from different models in one run.

Where a tracker reports other landmarks, they arrive under their own names — `trex_v2`
carries TRex's head position as `X#head` / `Y#head`, for instance. `X` and `Y` stay the
one position of the individual so that a feature reading them means the same thing
across trackers.

## A tracker reports; a feature derives

The standard schema **forbids** `VX`, `VY`, `AX`, `AY`, `SPEED*`, `ANGLE`, `ANGULAR_*`
and the weighted-centroid columns. A feature computes these; a tracker does not measure
them, and a converter that wrote one would present a derivation as an observation.
Writing a forbidden column raises regardless of strictness.

A tracker that genuinely measures one declares a schema that allows it — `trex_v2` does,
because TRex really does report `SPEED` and a midline.

Heading is the case worth knowing. Run the `heading` feature and name the method you
want; the method then enters the run identifier, so two analyses using different
definitions cannot be confused for each other.

## Keypoints are optional

A centroid-only tracker — TRex without posture, a box model, an export carrying a center
and nothing else — emits no `poseX*` / `poseY*` columns at all.

Features defined on keypoints (`heading`, `body-scale`, `orientation-rel`, the `pair-*`
family) refuse a table without them and say so by name. Features that merely prefer them
(`egocentric-crop`, `overlay`) fall back to the body center.

## `frame` counts the media's frames

`frame` is the 0-based position of a frame in the entry's media. For an entry recorded
as several clips it counts across the clips in order, as every tracker mosaic drives
reads them. In a [continuous group](../dataset.md#divide-a-recording) it
counts across the whole recording. A later sequence starts where the one before it
ended. A converter takes `frame` from the file it reads. Tracks imported as one
file per clip therefore have to be numbered across the recording already.

Each sequence of a continuous group has media of its own, which contains its frames
only. Its first frame on the recording's axis is the sum of the media frame counts of
the sequences before it, and for a division of an imgstore the first frame of its
chunks. A tracker reads the sequence's media and numbers its table from there, and a
converter's table of a division, numbered from 0, is moved there too. `time` moves with
it. A division's `time` continues the division before it at that division's frame rate,
and after a gap between chunks or a store boundary starts at the time since the
recording's first frame on the store's clock. Every other sequence's offset is its first
frame over the frame rate. When a sequence before it changes length, the table reads as
out of date, and the next run renumbers it. Playback and the crops find tracks frame `f`
at media frame `f - first_frame`, and refuse a frame outside the sequence.
Extract-frames indices and annotation frame indices count from 0 in each sequence's
media.

For a Motif or Loopbio imgstore, `frame` is the store's `frame_index`, its contiguous
running count. It is not the `frame_number` the camera stamped on each frame, which
skips where the camera dropped frames. A camera log keyed by `frame_number` therefore
has to be mapped through the store's own index before it is joined on `frame`.

## Several cameras

A sequence that several synchronized cameras recorded is one entry. A tracker or an
`infer-*` op reads one camera of it, the one that its `camera` parameter names, by the
media index's `camera` cell. [Several cameras](../dataset.md#several-cameras) says how a
scan finds the entry and the camera of each file.

```bash
mosaic track trex -m dataset.yaml --set camera=left \
    --set detect_type=background_subtraction
mosaic track trex -m dataset.yaml --set camera=right \
    --set detect_type=background_subtraction
```

`camera` is part of the run id. Two cameras give two runs and two tracks variants, and
each variant counts `frame` on its own camera. An entry then holds two variants, so
name the one that a feature reads with `tracks_run_id` (`--tracks-run-id`), or with a
`tracks` step reference in a recipe.

Unset, `camera` reads an entry's only camera, and an entry of several fails alone with
`camera_required`, naming them. With `camera` set, a run whose scope names an entry that
lacks that camera fails the entry with `camera_absent`, and an unscoped run leaves such
entries out.

A run needs the media of the camera that it reads, and of no other. A camera that awaits
an [analysis transcode](../guides/media/prepare-media.md#transcode) fails only the run
that reads it. `preprocess` and `extract-frames` read every camera, so such a camera
stops `preprocess` for its entry and `extract-frames` for its whole run.

The tracks index records the camera of each table in its `camera` column, and the
variant's `params.json` records it too. It is blank when the run named none, and for a
converted table. `scale-to-cm` and `hidra` read the scale of that camera, the overlay
and the crops draw on its video, and `feral` over a sequence video reads it. When no
single camera is known for the coordinates on an entry of several, the overlay, the
crops and `feral` fail the entry with `camera_unknown`, and `scale-to-cm` and `hidra`
need every camera to record one scale.

A release of mosaic without the `camera` column drops the column's cells when it writes
the tracks index. The camera of such a table is then read from the variant's
`params.json`, and for a table made from another, as by `resample-tracks`, from the
table that it was made from.

`mosaic inventory --json` lists, under `untracked_cameras`, the cameras of multi-camera
entries that no tracker or inference op has tracked.

### Cameras in a recipe

A recipe needs no camera. Where a tracker or `infer-*` step leaves `camera` unset and
the media index lists several cameras for an entry, the plan copies the step once per
camera, as `<step>@<camera>`, over those entries. The plain `<step>` keeps the entries of
one camera. Each step that reads such a step is copied the same way, except one that
reads several cameras through a `cameras` reference, which runs once. Also copied is a
feature step without a `tracks` reference whose entries hold one variant per camera of
one tracking recipe. The recipe file does not change. Set `camera` in a step's `params`
to read one camera alone.

A `cameras` reference is written in a `views` param: `{"step": "<id>", "cameras":
"all"}` names every camera that the step is copied for, and `{"step": "<id>",
"cameras": ["a", "b"]}` names some. The step that holds it runs once, after the step of
every camera, and an entry without one of the cameras fails `view_missing`.

- `step_scopes` and `refit` take a step's id, which names every copy, or
  `<step>@<camera>`. `bind` and `pins` take `<step>@<camera>` only, and a `bind` to a
  run of another camera is refused. Step ids may not contain `@`.
- A dataset that mixes entries of one camera and of several keeps the plain `<step>` for
  the former. No key names that step alone.
- A request that applies an earlier one (`applies_request_id`) reuses all its fits, the
  plain step's included. A camera that was never fitted is refused by name.
- The plan is refused when a step would join rows of two cameras of one entry, or when
  one of two parents lacks a camera that the other has.
- A feature definition that reads another run's table through a params field joins no
  rows with it. The frames of the referred table must be those of the camera that the
  step's inputs are of, because two cameras count their frames apart. The plan states a
  caution at `params.<field>` where they are of different cameras
  ([Cameras](../guides/analysis/write-your-own-feature.md#cameras)).
- `prepare-embedding-data` gives every copy the same `train_entries` and `val_entries`.
  On a dataset that mixes entries of one camera and of several, a copy then fails on an
  entry that its `sleap` run lacks. Give the request a scope over entries that all have
  the same cameras, which keeps every camera (`prepare@a`, `prepare@b`). To read one
  camera, set `camera` in the `sleap` step and give the request a scope over the entries
  that have it.

A plan with per-camera steps is refused when a raw file that the recipe would convert
belongs to an entry that no planned step covers. Convert the files first in a request of
their own, or give the step and the steps that read it a step scope that leaves the entry
out. A converted table names no camera. Where a feature step names no `tracks`
reference, leave an entry of several cameras out of the conversion, or drop the
conversion step if it converts nothing else. A raw file that names no sequence can hold
such an entry too: then give the request a scope over the other entries, with a recipe
without the conversion step.

`mosaic pipeline score` scores such a recipe once per camera and does not average the
scores, since the cameras film the same animals. Labels name no camera, and each camera
is scored against its entry's labels: read the camera that the labels were made on, unless
they hold for every camera.

### Tracks of unknown camera

A release from before the `camera` parameter read one camera of an entry of several and
recorded none. A read that names no variant leaves such tracks out, because their camera
is unknown. `mosaic reconcile --apply` moves them to the id of the camera where it is
certain, see [tracks of several cameras that name
none](../guides/pipelines/keep-organized.md#tracks-of-several-cameras-that-name-none).
Track the others again.

On an entry of several cameras, `resample-tracks`, `assign-arenas` or
`assign-identities` may have made tracks from such tracks. Their camera is unknown too,
also when their source is no longer indexed, unless the records of the sources lead to
a conversion. A read that names no variant leaves them out only when it would read
nothing else of the entry but tracks with no variant id. Beside another variant, such as
the moved one, they are a second choice, and the read refuses until it names one.
Reconcile does not move them. Run the op again over the moved or tracked-again variant,
named with `source_tracks_run_id`.

To read the tracks as they are, name the variant with `tracks_run_id`. Tracks read
through a link are not left out: reconcile the linked dataset.

Each read without a named variant says which entries it leaves out. A feature run says so
in a warning and its log, and counts them in `entries_unmatched`. A plan has a caution,
and the MCP tool `list_sequences` a `tracks_note`. `mosaic pipeline run`, `submit` and
`score` and the MCP tool `submit_pipeline` list them under `unknown_camera`, which is
empty when none is left out. The three commands, and `mosaic pipeline verify`,
`input-size` and `settle`, name them on standard error. The reason of a verified step
names the entries that it did not compare. `mosaic pipeline status` does not show these
entries afterwards. A feature that lost a variant this way gets a new run id.

Converting labels that are [placed on tracks](../guides/analysis/import-labels.md) by
their times fails each entry whose tracks are all of unknown camera, with the reason.
The other entries convert, and the run reads `partial`.

`mosaic inventory --json` and `mosaic describe --json` list the entries under
`cameras_unknown`, with the variants. An entry is `resolved` once every camera of it has
tracks that repeat each of those variants:

- The op is the same, at the same or a later version. An earlier version never counts.
- Every setting that the old tracks record has the same value. A setting that only the
  later version records does not count, except `media`, which always does. For tracks
  made from other tracks, `source_tracks_run_id` does not count either.

A default `infer-pose` 0.5 run resolves the tracks of a default 0.4 run over a model
trained at 640 pixels. For another model, set `imgsz` to the size that the old run used.
A default `infer-points` 0.5 run does not resolve those of 0.4, whose `dor` was 0.3 by
default and is now unset. Add `"dor": 0.3` to its `--params`.

### Time across cameras

`frame` counts the recorded frames of one camera (see
[above](#frame-counts-the-medias-frames)). It is not the counter of the camera's device:
after a dropped frame the two differ, and the same `frame` of two cameras need not be
the same moment. A [camera clock](../dataset.md#camera-clocks) gives each frame a time
on a session time that the cameras share. An imgstore is timed from its counters or
frame times. The media source of a plain video declares how it is timed, with one of the
kinds `frame_number`, `timestamps` and `rate_offset`. `frame_number_offset` relates
stores whose counters started at different values. Two frames of two cameras pair when
each is the nearest to the other in session time, within half the smaller period by
default. `mosaic clocks report` counts paired and unpaired frames. A clock leaves the
tracks tables and every run id unchanged.
[`align-views`](../guides/analysis/features.md#line-up-several-cameras) places the
tables of several cameras on one camera's frames by these clocks.

## The schema families

Six schemas are registered. Which one a table carries is declared by the converter or
tracker that produced it, and recorded in the tracks index.

| Schema | Units | `X`/`Y` | Use it for |
|---|---|---|---|
| `mosaic_v1` | pixels | body center | The tracker-neutral standard. Keypoints optional |
| `trex_v2` | pixels | body center | `mosaic_v1` plus what TRex measures: `SPEED`, `ANGLE`, the midline family, and `X#head`/`Y#head` |
| `lmt_v1` | pixels | body center | `mosaic_v1` plus Live Mouse Tracker's heights in millimeters (`Z#mass`, `Z#front`, `Z#back`) and its `rearing`, `look_up` and `look_down` flags |
| `mosaic_cm_v1` | centimeters | body center | Archived data whose pixel factor is lost. Its own family |
| `mosaic_world_v1` | meters | body center, with `Z` | 3D tracks in a right-handed world frame, +Z up, no `camera`. Its own family |
| `trex_v1` | centimeters | head | Legacy. Registered so archived datasets keep resolving |

An installed package can declare further schemas
([Shipping a track schema](../guides/tracking/write-a-converter.md#shipping-a-track-schema)).
The tracks index records beside each table's schema the built-in schema that it
builds on (`std_format_base`) and its space (`std_format_space`). On a machine
without the package, the table is read by that record: it runs beside tables of
the built-in schema, a feature refuses it by its space, and `resample-tracks`,
`assign-arenas` and `assign-identities` accept it. A schema that extends nothing
records its space alone. Those ops therefore refuse it without the package. If the
installed schema differs from the record, the table is refused.

A row written before the record holds neither cell, and so does a table of a
schema that was not installed when an older mosaic wrote it. Such a table is its
own family, and a feature that does not accept every space warns. Converting it
again with `--overwrite`, with the package installed, fills the record.

The validator never rejects a column merely for being unknown, so additive columns
stay back-compatible. Only the named forbidden set is refused.

See the [track formats reference](../reference/track-formats.md) for the full column
lists and every registered converter.
