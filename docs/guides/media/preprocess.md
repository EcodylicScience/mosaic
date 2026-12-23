# Pre-process media for a tracker

A `preprocess` run writes a media variant, one new video for each camera of each entry,
made from the original recording by a list of steps. A tracker or an inference op reads
the variant when its `media` parameter names it. The tracks it produces are published in
the original video's pixels and frame numbers. Everything downstream reads them as it
reads tracks of the original.

Reasons to pre-process:

- `crop` to the arena or the tank. The tracker then sees one tank of a multi-tank
  recording without the room around it.
- `mask` a polygon to black out a neighboring tank, a reflection or a timestamp.
- `trim` to the part of the recording you analyze, and `decimate` to fewer frames per
  second.
- `grayscale`, `adjust` (brightness, contrast, gamma) or `clahe` (local contrast) to
  match the images a detector was trained on.

## Making a variant

A variant needs a list of steps and the entries to cover.

=== "Python"

    ```python
    from mosaic.core.pipeline.ops import run_op
    from mosaic.core.scope import Scope

    scope = Scope(entries=[("day1", "trial01"), ("day1", "trial02")])
    variant = run_op(
        ds,
        "preprocess",
        {
            "steps": [
                {"step": "crop", "x": 120, "y": 40, "width": 800, "height": 800},
                {"step": "trim", "start": 900, "stop": 54900},
                {"step": "decimate", "every": 2},
            ]
        },
        scope=scope,
    )
    print(variant)  # prints preprocess.0.1-0e4c6091ef for these steps
    ```

=== "CLI"

    ```bash
    mosaic run -m dataset.yaml --kind preprocess \
        --entries day1:trial01 --entries day1:trial02 \
        --params '{"steps": [
            {"step": "crop", "x": 120, "y": 40, "width": 800, "height": 800},
            {"step": "trim", "start": 900, "stop": 54900},
            {"step": "decimate", "every": 2}]}'
    ```

    The variant's name is printed as `run_id`. `--params @recipe.json` reads the same
    object from a file.

The steps apply in order. Every coordinate and frame number is a pixel or a frame of
the original video, whatever the step's position in the list. The `trim` above keeps
original frames 900 to 54899 although it follows the crop. A crop must lie inside the
frame, and its width and height must be even. A recipe that fits no camera of an entry
is refused before any video is written.
[Media steps](../../reference/media-steps.md) lists every step and its parameters.

`preprocess` refuses to run without a scope, because an unscoped run re-encodes every
entry in the dataset. Name entries, or whole groups with `Scope(groups=["day1"])` or
`--groups day1`.

The run id names the recipe. Running the same recipe again reuses the cameras already
written and still current, and encodes the rest. Changing a step, `codec`, `quality` or
`fps` gives a new variant beside the old one, under `media/preprocess/<run_id>/`.
Each run saves its recipe there as `recipe.json`, which `--params @<path>` reads
back.

A variant reads imgstore recordings and multi-clip entries directly. It needs no
`export-store` or `export-joined` run first, and the tracker reads one variant file.

### Several cameras

An entry of several cameras gets one file for each, at `<entry key>/<camera>.mp4` under
the variant's directory. The steps apply to each camera in its own pixels and frames,
and the run's counts are of cameras, those it keeps included. A camera that the recipe
does not fit beside one that it fits fails alone, as does a camera whose media cannot be
read. The run names it `<entry key>/<camera>`, and the other cameras are written.

A variant that lacks a camera reads `partial`, also one written before mosaic wrote
every camera. Running its recipe again, directly or as a step of a recipe, adds the
cameras that it lacks under the same run id. A camera that the recipe can never fit
keeps the step `partial`, and `--allow-partial` (`allow_partial=True`) lets the steps
after it run on what was written.

### Chaining a variant from another

`media` on `preprocess` names an upstream variant, and the new steps apply after its
steps. This tries several contrast settings on one crop without cropping again:

```python
contrast = run_op(
    ds,
    "preprocess",
    {
        "media": variant,
        "steps": [{"step": "grayscale"}, {"step": "clahe", "clip_limit": 3.0}],
    },
    scope=scope,
)
```

Coordinates in a chained variant are still pixels of the original video. A second
`crop` names a rectangle in original coordinates, inside the first crop.

## Tracking the variant

Set `media` to the variant's run id on `trex`, `sleap`, `litpose`, `ultralytics`,
`infer-pose`, `infer-points` or `infer-localizer`.

=== "Python"

    ```python
    from mosaic.tracking import register_ops
    from mosaic.tracking.sleap import SleapParams

    register_ops()
    run_op(
        ds,
        "sleap",
        SleapParams(model_paths=["models/sleap_bottomup"], media=variant),
        scope=scope,
    )
    ```

=== "CLI"

    ```bash
    mosaic track sleap -m dataset.yaml \
        --entries day1:trial01 --entries day1:trial02 \
        --set model_paths='["models/sleap_bottomup"]' \
        --set media=preprocess.0.1-0e4c6091ef
    ```

The variant is part of the tracker's run id. Two variants of one entry track as two
runs. On an entry of several cameras, set `camera` too, such as `--set camera=left`.
An entry whose camera the variant does not cover fails with a message naming the
`preprocess` command that writes it, and the other entries run.

### In a recipe

A tracker or inference step names a variant with `"media": {"step": "<id>"}`:

```json
{
  "schema_version": 1,
  "name": "crop, track, speed",
  "steps": [
    {"id": "crop", "type": "op", "kind": "preprocess",
     "params": {"steps": [
       {"step": "crop", "x": 120, "y": 40, "width": 800, "height": 800},
       {"step": "trim", "start": 900, "stop": 54900}]}},

    {"id": "sleap", "type": "op", "kind": "sleap",
     "params": {"model_paths": ["models/sleap_bottomup"],
                "media": {"step": "crop"}}},

    {"id": "speed", "type": "feature", "feature": "speed-angvel",
     "inputs": ["tracks"], "tracks": {"step": "sleap"}}
  ]
}
```

The reference is replaced by the variant's run id when the recipe is planned. It also
orders the tracker after the `preprocess` step without an `after` list. A recipe covers
every entry of the dataset unless its submission is narrowed. Its `preprocess` step
then re-encodes every entry. Narrow it with `--entry` on `mosaic pipeline`. A `media`
reference must name a `preprocess` step. `media` on a `preprocess` step takes the same
reference, to chain two variants.

[Chain steps into a recipe](../pipelines/chain-steps.md) covers recipes in general.

## Tracks in original coordinates

A tracker run on a variant reports positions in the variant's pixels and frames. mosaic
maps them back when it publishes the table: positions are shifted by the crop's offset,
frame numbers are mapped back through `trim` and `decimate`, and `time` is recomputed
from the original recording. Overlays, egocentric crops, `scale-to-cm` and the
`filter_start_frame` and `filter_end_frame` of `run_feature` work on these tracks as on
tracks of the original video, and tracks from two variants of one entry line up.

A column that describes the variant image itself, such as TREx's distance to the
image border, cannot be mapped back. It is dropped, and the run-log records the
dropped columns for each entry.

A numeric column that mosaic cannot classify is refused rather than dropped, because it
may contain a variant pixel or frame. The entry fails with `UnclassifiedColumnError`,
which names the column, and the other entries publish. Such a column usually comes from
a field added to TREx's `output_fields` in `track_extra_settings`. Remove that field,
or leave `media` empty to track the original recording.

## Frame ranges in the variant

A frame window set on a tracker or an inference op cannot be combined with `media`.
The variant is already cut to its range, and the tool counts a second window in
variant frames. These settings are refused when `media` is set:

| Op | Setting refused with `media` |
| --- | --- |
| `infer-pose`, `infer-points`, `infer-localizer` | `start_frame`, `end_frame`, `frame_step`, `max_frames` |
| `ultralytics` | `start_frame`, `end_frame`, `frame_step` |
| `trex` | `analysis_range`; in `convert_extra_settings` or `track_extra_settings`: `analysis_range`, `analysis_stop_after`, `gui_stop_after`, `video_conversion_range` |
| `sleap` | `analysis_range`; in `sleap_extra_settings`: `frames` |

The refusal comes before any work starts:

```text
infer-pose: `start_frame` cannot be combined with `media`. `media` names
preprocess.0.1-0e4c6091ef, which is derived media: a video already cut to its
frame range. Put the range in that variant with a `trim` or `decimate` step, or
leave `media` empty to read the original recording from `media_raw` with this frame
range.
```

Put the range in the variant with `trim` and `decimate`. The `filter_start_frame` and
`filter_end_frame` of `run_feature` are not affected. They select frames of the
published tracks, which are numbered in original frames.

## Tracker settings on a variant

Every other tracker setting applies to the video that the tracker reads:

- A setting counted in frames counts variant frames. After `decimate` with
  `every: 2`, a SLEAP `tracking_window_size` of 5 spans 10 frames of the original.
- A pixel threshold applies to the variant image. A crop does not rescale, and an
  animal keeps its size in pixels.
- A setting in seconds reads the variant's frame rate, described under
  [Frame rate](#frame-rate).

Unset, TREx 2.0.0 applies a `cm_per_pixel` of 1, so it tracks in pixels, and a crop
changes no factor. State `cm_per_pixel` to track in centimeters. A crop does not rescale,
so the factor of the original video is the factor of the cropped variant. A TREx setting
that is a fraction of the video, such as the unset `track_max_speed`, a quarter of the
video's width per second, follows the width of the variant.

## Frame rate

`fps` sets the frame rate that the variant file is labeled at. Unset, it is the first
clip's rate divided by the decimation. A 30 fps recording decimated by 2 is labeled
15 fps, and a tracker's settings in seconds keep their meaning. Set `fps` only for a
tool that needs a particular rate. Under any other label, a tracker's per-second
columns, such as TREx's speeds, stop measuring real time. They are dropped when the
tracks are mapped back. The `speed-angvel` feature derives speeds from the
published tracks.

An entry whose clips were recorded at different frame rates is supported. Its variant
is labeled at one rate, and the published `time` column is recovered from each clip's
own rate. TREx's per-second columns are dropped for such an entry.

## Codec

Choose the codec when you make the variant. The tracker checks it when it runs, after
the encode.

Variants are AV1 by default. Every tool reads H.264, and
[Installation](../../installation.md#video-codecs-each-tool-reads) lists the tools that
read AV1. Make a variant for Lightning Pose with `"codec": "h264"`. Lightning Pose
reads AV1 on no GPU. An H.264 variant may have no steps, `{"steps": [], "codec":
"h264"}`, which copies every frame of each camera's media into one H.264 file. An AV1
variant needs at least one step. Over AV1 media, `mosaic prerequisites --kind litpose`
plans the variant and prints the `litpose` command with `media` set to it.

A tracker refuses a run whose variant its environment does not decode, and the refusal
quotes the reader's error. Then either:

- Make the variant with `"codec": "h264"`. H.264 needs an ffmpeg built with libx264,
  and the run is refused when the ffmpeg on `PATH` lacks it.
- Give the tool an environment that decodes AV1, as the refusal describes.

`quality` sets the encoder's constant rate factor, where lower is better. Unset, it is
14 for AV1 and 16 for H.264.

## Changes to the recording

A variant records the media that it was made from and the placement of its frames
in that media. If an entry's recordings change after its variant was written, a tracker
refuses that entry and prints the `preprocess` command that rewrites it:

```text
mosaic run -m <manifest> --kind preprocess --entries day1:trial01 --params @/data/ds/media/preprocess/preprocess.0.1-0e4c6091ef/recipe.json
```

The command runs the same recipe again, read from the variant's `recipe.json`. It
rewrites the entries whose media changed, or whose frames no longer fit the steps,
and reuses the rest. The command does not need `overwrite`. If the variant's
directory lacks a `recipe.json`, the command asks for the recipe instead.

The media that a variant records are the original recordings. A new transcode leaves
them unchanged and is not detected. After transcoding an entry again, run its
`preprocess` command with `--overwrite` to rewrite the variant.

Then run the tracker or inference op again with the same settings. A tracker tracks
each rewritten entry again and reuses the rest. An inference op predicts on every entry
and replaces each entry's table.

## Deleting a variant

A variant is one directory, `media/preprocess/<run_id>/`. Delete it, then drop its
rows from the variant index:

```bash
mosaic reindex -m dataset.yaml --root preprocess --apply
```

`mosaic prune-media` reclaims transcode derivatives and leaves variants alone. A
tracker run that read a deleted variant keeps its published tracks, and running it
again refuses each entry until the variant is made again.

## Reference

[Media steps](../../reference/media-steps.md) has every step and its parameters.
[Ops](../../reference/ops.md#preprocess) has the parameters of `preprocess` and of
every tracker.
