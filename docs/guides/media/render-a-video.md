# Render an annotated video

`overlay` draws tracks, identities and behavior labels back onto the recording, one
video per sequence. It is a feature like any other, so it caches, takes a `run_id`, and
can be the last step of a pipeline.

```bash
mosaic run -m dataset.yaml --feature overlay
```

```python
from mosaic.behavior.visualization_library import Overlay

ds.run_feature(Overlay(params={"downscale": 0.5, "end": 3000}))
```

Output lands in `features/overlay/<run_id>/`, one video per sequence. A video you
delete is rendered again by the next run, and the other sequences are left as they are.

## Choosing what it draws

| Parameter | Effect |
| --- | --- |
| `labels` | The ground truth to draw: a labels source, as the classifiers take, naming a converted label kind (`{"kind": "behavior"}` by default) or revisions of a scoring (`{"kind": "behavior", "revisions": [{"key": "<scoring id>"}]}`). `None` draws none. The overlay draws one class per frame, so the source's `behavior`, `remap` and `mask` are not set. An entry the labels do not hold is drawn without ground truth and a warning. The labels that are drawn are part of the run's identity. A ground-truth label takes the color of its id, ranked over the run's entries |
| `color_by` | Name of an input result to color individuals by, such as a classifier or a cluster assignment. It is not a column name: the overlay draws the column that holds the result's labels. An individual with no value of that input at a frame is gray |
| `hide_unlabeled` | Skip individuals that no input labels at a frame. A label from any input counts |
| `start` / `end` | Render a frame range rather than the whole sequence |
| `downscale` | Shrink the output. Use it while you are still choosing the other settings |
| `show_individual_bboxes` | Per-animal boxes on or off |
| `pair_box_feature` | Draw a box around an interacting pair, from a pair feature's output |

To draw a model's predictions rather than manual labels, pass the classifier's result
as the overlay's input and name it in `color_by`. The overlay draws its
`predicted_label` column:

```python
from mosaic.core.pipeline.types import Inputs

ds.run_feature(Overlay(Inputs((xgb_result,)), params={"color_by": xgb_result.feature}))
```

To draw a union box around each pair that a pair-level result labels with a behavior,
name the result in `pair_box_feature`, list the behaviors in `pair_box_behaviors`, and
put the pair-level result before `"tracks"` in the inputs, so the tracks are widened
onto its rows:

```python
ds.run_feature(
    Overlay(
        Inputs((pair_result, "tracks")),
        params={
            "pair_box_feature": pair_result.feature,
            "pair_box_behaviors": ["attack"],
        },
    )
)
```

An overlay whose inputs hold no tracks draws the tracks variant that its results read.

On a sequence of several cameras, the overlay and the crops below draw on the camera
that the tracks were made from, so run them on the tracks variant of the camera you
want, with `tracks_run_id` (`--tracks-run-id`). Tracks that record no camera, as
converted tracks do, are refused for such a sequence. The overlay's `camera` parameter
can only confirm the camera of the tracks.

[The features reference](../../reference/features.md#overlay) lists every parameter.

## Animal-centered crops

`egocentric-crop` cuts one clip per individual, centered and rotated so the animal
holds still and the world moves around it. They are useful on their own for inspecting a
single animal, and as frames they are what the identity models fit from.

```python
from mosaic.behavior.visualization_library import EgocentricCrop

ds.run_feature(EgocentricCrop(params={"crop_size": (256, 256), "rotate_to_heading": True}))
```

`crop_size` is a field of view in pixels, not a resize target: a larger value takes in
more of the surrounding scene. With `rotate_to_heading`, the heading comes from
`angle_col` when you name one, and otherwise from the two keypoints of
`heading_points`, each the number in a keypoint's column name. A table with keypoints
that lacks either of them refuses, naming the missing columns. A table with no keypoints
and no `angle_col` is centered on the animal but not rotated.

`output_mode` defaults to `"video"`, one `egocentric_id<id>.mp4` per individual and no
images. The identity models read only PNG frames, written with `output_mode` `"frames"`
or `"both"` and `frame_format` `"png"`.
[Identify individuals by appearance](../analysis/identify-individuals.md#1-cut-the-crops)
gives that setup.

`interaction-crop-pipeline` does the same for a *pair*, framing both animals in one
clip.

Next: [Identify individuals by appearance](../analysis/identify-individuals.md) trains
a model on these crops.
