# Run a tracker

Four trackers are integrated. `mosaic track <kind>` scopes the videos, runs the
tool, and bridges its output into `tracks/` in one command, e.g.

```bash
mosaic track trex -m dataset.yaml \
    --set detect_type=background_subtraction --set track_max_individuals=4
```

TRex detects with YOLO unless `detect_type` says otherwise, and the run refuses YOLO
detection without a `detect_model`. Name a detection model, such as a
[trained one](train-a-pose-model.md#4-use-it), or state `detect_type`, as above.

| Kind | What it is |
| --- | --- |
| `trex` | [TRex](https://trex.run) — conversion then headless tracking, with or without posture |
| `sleap` | [SLEAP](https://sleap.ai) — pose inference plus identity tracking |
| `litpose` | [Lightning Pose](https://lightning-pose.readthedocs.io) — single animal, no cross-frame identity; video inference needs a Linux CUDA GPU |
| `ultralytics` | Ultralytics MOT, six tracker backends |

A Lightning Pose run therefore yields one `id=0` track per video, and its
DeepLabCut-style CSV is read by the built-in `deeplabcut` converter.

None of the four is installed by mosaic.
[Installation](../../installation.md#tools-that-run-in-their-own-environment) has the
build for each and how mosaic locates it — in short, `MOSAIC_TREX_CONDA_ENV`,
`MOSAIC_SLEAP_CONDA_ENV`, `MOSAIC_LITPOSE_CONDA_ENV` and `MOSAIC_ULTRALYTICS_BIN`.

TRex with a POLO point model (`detect_model` set to a `train-points` run, or to its
weights file) runs in a second TRex environment that holds the POLO fork of
Ultralytics, which `MOSAIC_TREX_POLO_CONDA_ENV` names. Without that variable the model
loads in the first environment, and fails there unless that one holds the fork too. See
[TRex](../../installation.md#trex).

Raw tool output lands under `_tracking/<tool>/<run_id>/`, which is working space:
`mosaic sweep-tracking` reclaims it once a run is finished and past its retention
window. The standardized tables land under `tracks/` and stay.

On a sequence of several cameras, name the one to track with `--set camera=<name>`.
Each camera is a run of its own, see
[Several cameras](../../concepts/tracks.md#several-cameras).

## Tracking parameters

Each tracker declares its own parameters, and `--set` takes any of them:

```bash
mosaic track sleap -m dataset.yaml --set peak_threshold=0.3 --set max_tracks=4
```

`max_tracks` caps the number of tracks, and it needs no `candidates_method` beside it:
unset, the candidates resolve to `local_queues` with a cap and to `fixed_window` without
one. A stated `fixed_window` with `max_tracks` is refused.

`mosaic tracking describe <kind>` lists one tracker's keys with their types and
defaults, and the ops reference has all four —
[trex](../../reference/ops.md#trex), [sleap](../../reference/ops.md#sleap),
[litpose](../../reference/ops.md#litpose),
[ultralytics](../../reference/ops.md#ultralytics). A `--set` value is read as JSON when
it parses as JSON, so a list or a dictionary passes on one flag. A parameter that takes
a string and no number, such as `camera`, keeps the text as typed.

An `ultralytics` run tracks at the number in `imgsz`. Under the default `"auto"` it
tracks at the size recorded with the mosaic training of a model named by its training
run id, and at 640 for any other model, a weights path included. A number in `imgsz`
must be above 0. Runs made before this rule used the old default of 640. Where the model
was trained at another size, a run with `"auto"` now has a new `run_id`, and
`--set imgsz=640` names the earlier run again.

Parameters are part of the `run_id`. Changing one produces a new run and keeps
the old one. The exceptions are `batch_size`, `device` and `idle_timeout`, and
`precision` for `litpose` and `ultralytics`. They describe how a run happened
and leave its output unchanged. A run retuned in them is reused. A `sleap` run
hashes its `precision`.

A `sleap` run is silent while it predicts: sleap-nn prints nothing while it detects or
embeds when its output is a pipe. A 54,000-frame entry was silent for about 30 minutes
of pose inference, and an embedding run adds about 20 more.
The run therefore allows each entry `max(idle_timeout, s x frames)` of silence, where
`s` is 0.05 s per frame on a GPU and 1 s on a CPU. A run is on a CPU when `device` is
`cpu`, or when `device` is unset or `auto` and no CUDA device is visible. The error that
ends a silent run names the frames, the per-frame budget, the device and `idle_timeout`.
A device slower than that budget needs a larger `idle_timeout`.

### Settings mosaic does not declare

Every tracker has a passthrough for the settings its tool takes and mosaic has no field
for. The four differ, because the tools do:

| Tracker | Parameter | Reaches the tool as |
| --- | --- | --- |
| `trex` | `convert_extra_settings`, `track_extra_settings` | entries in TRex's settings, one dictionary per phase |
| `sleap` | `sleap_extra_settings` | `--key value` arguments appended to `sleap-nn predict` |
| `litpose` | `litpose_overrides` | Hydra `key=value` overrides on the model's own config |
| `ultralytics` | `tracker_overrides` | fields of the tracker backend's config table |

**Lightning Pose is the one that is not a command-line passthrough.** mosaic drives its
Python API rather than a console verb, so an override edits the model's Hydra
configuration and its keys are config paths rather than flags.

A passthrough of `trex`, `sleap` or `litpose` refuses the keys that name the video, the
output or the model mosaic resolves, and the file-valued keys of the tool that mosaic
lists. The error names each refused key and says why. Where it names a typed field, set
that field instead.

`sleap_extra_settings` also refuses `device` and `batch_size`, which mosaic sends from
the execution fields, and `input_scale`, `runtime` and `precision`, which have typed
fields. In `trex` and `litpose`, a tuning key that mosaic also sets from a typed field
stays overridable.

Whatever a passthrough carries is part of the `run_id` like any other parameter.

## Track by appearance

A `sleap` model list whose last model is an embedding model (see
[Train an embedding model](train-a-pose-model.md#train-an-embedding-model)) makes an
embedding run. sleap-nn then tracks by how each detection looks and saves a vector for it.
The models before the embedding model detect: one single-instance or bottom-up model, or
a centroid model followed by a centered-instance model. It needs sleap-nn 0.3.5 or later.

```bash
mosaic track sleap -m dataset.yaml \
    --set 'model_paths=["<detection model run id>", "<embedding model run id>"]' \
    --set features=embeddings --set scoring_method=cosine_sim \
    --set candidates_method=local_queues
```

Set the three settings yourself. These are the settings appearance tracking was measured
with, and the run refuses any other values. It also refuses an
embedding model that is not last, `tracking=false`, `use_flow=true`,
`convert_to_tracks=false` and a `multi_class_` model, whose identity classes the
appearance tracker would override. `features=embeddings` without an embedding model is
refused too.

sleap-nn's `--link_tracklets` goes through the passthrough:
`--set 'sleap_extra_settings={"link_tracklets": true}'`. On the recordings of
[a measured run on four mice](../analysis/identify-individuals.md#how-well-it-separates)
it changed no track.

`batch_size` left at its default detects four frames at a time and embeds 64 crops at a
time, and any other value sets both.

Beside each tracks table the run publishes an appearance table,
`tracks/<variant>/appearance/<group>__<sequence>.parquet`. It has one row for each
tracked detection, keyed by the tracks table's `frame` and `id`, with the vector in
float columns `emb_0`, `emb_1` and on. The tracks index records its path in
`appearance_abs_path`. Read one with `read_appearance(ds, variant, entry)` from
`mosaic.core.pipeline.appearance`, which returns `None` for an entry without a table.
An entry in which sleap-nn finds no detection gets an empty tracks table and an empty
appearance table. [Identify individuals by appearance](../analysis/identify-individuals.md)
uses the tables to name the animals.

## Faster SLEAP inference

A lower `input_scale` and a TensorRT engine each make a `sleap` run faster. The
ONNX export of a model is the portable form that mosaic builds the engine from,
and `runtime="onnx"` runs it through ONNX Runtime. Each of these changes what
the model computes and is part of the `run_id`. An fp16 run, a TensorRT run and
a run at another scale are new variants beside the checkpoint run.
`runtime="checkpoint"`, the default, is the run to compare them with.

!!! warning "The onnx and tensorrt runtimes are experimental in sleap-nn"

    They rely on sleap-nn's export, which sleap-nn marks experimental. Its
    [export guide](https://nn.sleap.ai/latest/guides/export/) describes it. Before you
    rely on the tracks of an export, run the same media with `runtime="checkpoint"` and
    check that the results agree for your animals.

A `sleap` run whose only model is a centroid model runs and publishes a table
of one keypoint.

### Input scale

`input_scale` resizes every frame before the model reads it. Unset, each model keeps the
scale it was trained at. It is accepted for a single model. A top-down pair refuses it,
because it would rescale the instance crops too. For a faster top-down pair, train the
centroid model at a lower scale with `train-sleap`'s
[`input_scale`](train-a-pose-model.md#settings-of-each-head). `sleap` reads that scale
back for the stage. An export bakes its scale in, and the run refuses `input_scale` beside
`runtime="onnx"` or `"tensorrt"`.

### Export a model

`export-sleap` stores a `train-sleap` model as an ONNX graph, and a top-down
pair as one graph. It needs `sleap-nn[export]` in the SLEAP environment
([Installation](../../installation.md#sleap)).

```bash
mosaic run -m dataset.yaml --kind export-sleap \
    --params '{"model": ["<train-sleap run id>"], "input_height": 1080, "input_width": 1920}'
```

For a pair, give the centroid run and then the centered-instance run. An
embedding model cannot be exported.

The graph bakes in `peak_threshold` (0.2), `max_instances` (20), `input_scale`
and the frame size it was traced at. Change any of them by exporting again.
`input_height` and `input_width` must be the size of the media that the run
reads. That is the media variant when `media` names one. `input_scale` is
accepted for a single model.

Run the export by its run id, or by the directory that `export-sleap` wrote.
The directory contains `mosaic_export.json`.

```bash
mosaic track sleap -m dataset.yaml --set runtime=onnx \
    --set 'model_paths=["<export-sleap run id>"]'
```

The run refuses an export whose settings it would not use:

- a `peak_threshold` other than the export's, and a `max_instances` above its
  cap;
- frames of another size than the traced one, and entries whose size is not
  recorded;
- a directory without `mosaic_export.json`, such as one that `sleap-nn export`
  wrote;
- a `runtime` that does not match the model: `onnx` and `tensorrt` run exports,
  and `checkpoint` runs `train-sleap` models.

### Stride refusal

With sleap-nn below 0.4.0, an export does not pad its input to the stride of
the model. The graph resizes each frame to `int(size x scale)`. When the result
is not a multiple of the model's `max_stride`, the keypoints are scaled along
that axis. Both `export-sleap` and a `sleap` run of an export refuse such an
input. The message names the model, the dimension, the scaled size and the
stride. The run judges an export by the sleap-nn release in
`mosaic_export.json`, the release that made the graph.

- **A frame.** The scaled height and width must be multiples of the
  `max_stride` of each model. Crop the media, for example with a
  [`crop` variant](../media/preprocess.md), or pad it to such a size.
- **The instance crop of a top-down pair.** The `crop_size` of the
  centered-instance model, scaled by that model's scale, must be a multiple of
  its `max_stride`. Padding the media does not change it. Train the
  centered-instance model again with such a `crop_size`, set in
  `sleap_overrides` as `data_config.preprocessing.crop_size`.

`runtime="checkpoint"` runs either case as it is. From sleap-nn 0.4 an export
pads its input, and the check does not apply.

### TensorRT

`runtime="tensorrt"` runs an engine. mosaic builds it from the export on the
machine that runs it. `precision` is `fp32` or `fp16`, the precision the engine
is built at. It needs an NVIDIA GPU and `sleap-nn[export-gpu,tensorrt]` in the
SLEAP environment.

- With sleap-nn below 0.4, install TensorRT 10. TensorRT 11 or later is refused
  with the instruction to install a 10.x wheel.
- `fp16` needs a card with fast fp16, and a run on another card is refused.
  `bf16` is not available under `tensorrt`.
- `device` is unset, `auto`, `cuda` or one CUDA index. `cpu`, `mps` and a list
  of devices are refused.

The engine is built at the first entry that predicts. Every later run with the
same export, settings, precision, batch size, card, TensorRT version and
sleap-nn release reuses it. It is kept in the folder that
`MOSAIC_SLEAP_ENGINE_CACHE` names, `~/.cache/mosaic/sleap-engines` unless set.
The folder is outside every dataset, and an engine is not part of the `run_id`.
A run on an export from a linked dataset leaves that dataset unchanged.
Deleting the folder makes the next run build its engines again.

The builder times kernels on the card. Two builds of one engine can therefore
differ in the last digits of the keypoints. Runs that share an engine agree. A
run on another host, cache folder, batch size or sleap-nn release can build
another engine and differ. The `sleap` index records `engine_key`,
`tensorrt_version` and `gpu_name` for each entry. The row says which engine
produced it.

## From Python

Each tracker has a function that does over a dataset what `mosaic track` does from a
shell:

```python
from mosaic.tracking import run_trex, run_sleap, run_litpose, run_ultralytics
from mosaic.tracking.litpose import LitposeParams
from mosaic.tracking.sleap import SleapParams
from mosaic.tracking.trex import TrexParams

run_trex(
    ds, TrexParams(detect_type="background_subtraction", track_max_individuals=4)
)
run_sleap(ds, SleapParams(model_paths=["models/sleap_bottomup"]))
run_litpose(ds, LitposeParams(model_path="models/litpose_model"))
```

All four take their settings as one parameter model, which declares each field's
prose and constraint — and, for TRex, the phase that consumes it. The same model
reaches the run identifier and the tool. A field added to it therefore cannot
change what runs without changing what the run is called.

TRex additionally exposes its two phases separately, which is useful when you want to
convert once and re-track several times:

```python
from mosaic.tracking.trex import TREX_ENV, TrexParams, run_trex_convert, run_trex_track

params = TrexParams(detect_type="background_subtraction", track_max_individuals=4)
where = TREX_ENV.placed(conda_env="trex")

conv = run_trex_convert("video.mp4", "out/", params=params, env=where)
trk = run_trex_track(conv.pv_path, "out/", params=params, env=where)
```

Both phases read one `TrexParams`, and each sends only the fields its own phase
declares — which is why re-tracking with a track-only setting changed reuses the
conversion.

`TREX_ENV.placed(conda_env=..., bin_path=..., display=...)` overrides the
`MOSAIC_TREX_*` variables for one call, and naming one aspect states nothing about
the others. Placement describes a machine rather than a result, so it reaches no
`run_id`. SLEAP, Lightning Pose and Ultralytics take the same thing as
`<tool>_conda_env=` / `<tool>_bin=` keyword arguments.

## What comes out

One parquet table per sequence, validated against a registered schema, with every
spatial column in video pixels and `X`/`Y` at the body center.

That normalization is the point of the standard, and the rules behind it are in
[What a tracker reports, and in what units](../../concepts/tracks.md).

## Rebuilding tables without re-tracking

When a mosaic update changes how a tracker's output is converted, `--republish`
rebuilds each entry's tracks table from the output that a finished run left in
the entry's working directory, without running the tracker. It works for every
tracker:

```bash
mosaic track sleap -m dataset.yaml --republish --set peak_threshold=0.3
```

The settings name the run, so pass exactly the `--set` values it ran with, and
keep the model files where the run read them, since their digest is part of the
name. Any other value names a run that does not exist, and every entry is
refused. An entry is also refused when `mosaic sweep-tracking` has reclaimed
its working directory or its recorded output is gone. The entry is recorded as
failed and the tracker is not run in its place. To track it again, run the
command again without `--republish`: it tracks the swept entry and reuses the
entries that finished. `--overwrite` clears every entry's output and tracks all
of them again. A republish replaces each table in place and writes no tracker
row, and the run's closing line counts the tables it published. It cannot be
combined with `--overwrite` or `--no-convert-to-tracks`.

What each tracker reads:

| Tracker | Output it republishes from | Needs the tool's environment |
|---|---|---|
| `trex` | the per-individual exports under `data/` | no |
| `sleap` | `<entry>.analysis.h5`, made again from the `.slp` when it is missing | yes, to probe it and to export |
| `litpose` | `<entry>.predictions.csv` | no |
| `ultralytics` | `<entry>.predictions.parquet` | no |

A republish moves no run id. Each table's row records a digest of its column names,
types and values, and a feature that read the table compares it. A feature therefore
recomputes the entries whose republished table holds other values, and serves the ones
whose table holds the same values, whichever parquet writer wrote them. `--overwrite`
on a tracker run and an inference run that publishes tracks do the same. A row
written by an earlier mosaic records no digest, and `mosaic measure-tracks --apply`
records it, decoding every table. A feature computed before a row holds a digest
recomputes once when the row first records one.

## Notes on TRex parameters and output

??? note "TRex: an unset parameter means TRex's own default"

    Every tool-facing TRex parameter — `detect_type`, `detect_conf_threshold`,
    `detect_iou_threshold`, `cm_per_pixel`, `meta_encoding`, `track_max_individuals`,
    `track_max_speed`, `track_max_reassign_time`, `track_trusted_probability` —
    defaults to unset and is then absent from the command entirely, so **TRex's own
    default applies**. Set the ones you care about and leave the rest alone.

    Two defaults are worth knowing. Unset, `track_max_speed` is a quarter of the video
    width per second: TRex's conversion sets it as `width * cm_per_pixel / 4`, using the
    `cm_per_pixel` the conversion applied. A 640 pixel wide video converted without a
    scale (`cm_per_pixel` of 1) allows 160 pixels per second, which can drop positions of
    a fast animal in a small frame while the run still reports success. Set
    `cm_per_pixel` or `track_max_speed` for such a video. Unset, `track_max_reassign_time`
    is TRex's documented 0.5 seconds.

??? note "The number of animals"

    Give the number of animals as `max_tracks` (and `max_instances` to cap detections)
    for SLEAP, and as `track_max_individuals` for TRex. Unset, TRex tracks up to 1024
    individuals. Both TRex phases read `track_max_individuals`, so a changed count
    converts the video again.

??? note "TRex: the detection model"

    TRex detects with YOLO when `detect_type` is unset or `yolo`. It then needs
    `detect_model`, a `train-pose` or `train-points` run id or a weights path, and the
    run refuses a request without one: TRex would load its stock COCO model, which has
    no class for most lab animals. A `detect_type` of `background_subtraction` or `points`
    needs no model. A `detect_type` in `convert_extra_settings` decides over the field.

??? note "TRex: which tracklet a row belongs to"

    Every converted TRex table carries `tracklet_start`: the first frame of the
    tracklet the row belongs to, and empty on a frame where TRex did not detect the
    individual. `(id, tracklet_start)` names one tracklet. It is read from the exact
    tracklet bounds TRex writes into every export, so it needs no setting.

    Do not add TRex's own `tracklet_id` field for this. It is stored at a precision
    that gives many tracklets the same value, and mosaic drops it wherever
    `tracklet_start` can be computed.

??? note "TRex: asking for extra columns"

    TRex decides what its per-individual `.npz` holds with `output_fields`, and mosaic
    does not set it, so you get TRex's default export. That default does **not**
    include `blobid`, for example. Setting `output_fields` *replaces* the list rather
    than adding to it, so pass TRex's own default plus what you want:

    ```python
    TREX_DEFAULT_OUTPUT_FIELDS = [
        ["X", ["RAW", "WCENTROID"]], ["Y", ["RAW", "WCENTROID"]],
        ["X", ["RAW", "HEAD"]], ["Y", ["RAW", "HEAD"]],
        ["VX", ["RAW", "HEAD"]], ["VY", ["RAW", "HEAD"]],
        ["AX", ["RAW", "HEAD"]], ["AY", ["RAW", "HEAD"]],
        ["ANGLE", ["RAW"]], ["ANGULAR_V", ["RAW"]], ["ANGULAR_A", ["RAW"]],
        ["MIDLINE_OFFSET", ["RAW"]], ["normalized_midline", ["RAW"]],
        ["midline_length", ["RAW"]], ["midline_x", ["RAW"]], ["midline_y", ["RAW"]],
        ["midline_segment_length", ["RAW"]],
        ["SPEED", ["RAW", "WCENTROID"]], ["SPEED", ["RAW", "PCENTROID"]],
        ["SPEED", ["RAW", "HEAD"]], ["BORDER_DISTANCE", ["PCENTROID"]],
        ["time", []], ["timestamp", []], ["frame", []], ["missing", []],
        ["num_pixels", []],
        ["ACCELERATION", ["RAW", "PCENTROID"]], ["ACCELERATION", ["RAW", "WCENTROID"]],
        ["visual_identification_p", ["RAW"]],
    ]

    run_trex(
        ds,
        TrexParams(
            detect_type="background_subtraction",
            track_extra_settings={
                "output_fields": [*TREX_DEFAULT_OUTPUT_FIELDS, ["blobid", []]]
            }
        ),
    )
    ```

    Pose keypoints need no entry — TRex appends every keypoint the model reports that
    you did not name yourself, so an override cannot lose them.

## Worked examples

Two notebooks run a tracker end to end on data they download themselves, and both
drive TRex:

- [`calms21-pose-training-and-tracking.ipynb`][calms21-pose] tracks two mice with
  a pose model as the detector and visual identification on, then renders an
  annotated video.
- [`shiners-polo-tracking.ipynb`][shiners-polo] tracks the same footage two ways --
  with a trained point detector, and with no model at all using TRex's own
  background subtraction -- and measures where the two disagree.

Both probe for TRex before spending a conversion pass, which is worth copying: the
not-found error is otherwise raised inside the first entry's convert phase, after a
run root and a failed run-log have already been written.

[calms21-pose]: https://github.com/EcodylicScience/mosaic/blob/main/notebooks/calms21-pose-training-and-tracking.ipynb
[shiners-polo]: https://github.com/EcodylicScience/mosaic/blob/main/notebooks/shiners-polo-tracking.ipynb
