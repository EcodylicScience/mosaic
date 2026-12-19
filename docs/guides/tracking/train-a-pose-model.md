# Train a pose model

If there are no tracks and no off-the-shelf model that works on your data, you can use
mosaic for the model training process: sample frames, annotate them, train a detector,
and hand the weights to a tracker.

This is the most involved path in the section. Read [Run a
tracker](run-a-tracker.md) first: training produces the model a tracker then uses.

## 1. Sample frames to annotate

```bash
mosaic run -m dataset.yaml --kind extract-frames
```

Writes 20 PNGs per video into `media/frames`, picked by `kmeans`: diverse frames, so the
annotation budget is not spent on near duplicates. `--params '{"n_frames": 40}'` changes
the count. `"method": "uniform"` spreads the sample evenly across each video instead, and
`list` writes the frames you name, such as the ones where a tracker fails, see
[Extract the frames you choose](../media/prepare-media.md#extract-the-frames-you-choose).
The method names are matched exactly. Sample from part of the dataset with `--entries`,
`--groups` or `--sequences` rather than a key inside `--params`, which is refused.

## 2. Annotate

In CVAT, or bring annotations you already have. The readers in
`mosaic/core/annotations/readers/` take hand labels: CVAT XML, COCO, and DeepLabCut and
Lightning Pose `CollectedData` files through `read_deeplabcut_labels`. Each returns an
annotation set that [Save annotations as revisions](#save-annotations-as-revisions)
puts in a dataset. `convert_lightning_pose` in
`mosaic/tracking/pose_training/converters/` takes Lightning Pose predictions, not labels.

## 3. Train

| Op | Trains |
| --- | --- |
| `train-pose` | A YOLO pose model — keypoints per detected animal |
| `train-points` | A POLO point-detection model — points without boxes |
| `train-localizer` | A PyTorch heatmap localizer |
| `train-sleap` | SLEAP's own trainer |
| `train-litpose` | Lightning Pose's own trainer |

```bash
mosaic run -m dataset.yaml --kind train-pose --params @train.json
```

A trained model is registered as an artifact directory under
`models/<kind>/<run_id>/`, so a later step can name a prior training run instead of
carrying a weights path around.

`train-pose` and `train-points` each drive an environment mosaic does not install:
`ultralytics-env/` for pose, `polo-env/` for points. Build whichever you need and name
it with `MOSAIC_ULTRALYTICS_BIN` or `MOSAIC_POLO_BIN` — see
[installation](../../installation.md#ultralytics-and-polo). One machine can hold both.

**The first pose training run fetches its base weights.** The default `model` is the
bare asset name `yolo11n-pose.pt`, which Ultralytics downloads from a GitHub release
when the environment does not already hold it. On an air-gapped machine, or a queued
job that must not write outside the dataset, either pass `model` as a path to weights
that are already there, or set `MOSAIC_PRETRAINED_DIR`. With it set, a bare `.pt` name
is read from the folder's `ultralytics/` subfolder and Ultralytics downloads nothing.
A name the folder lacks fails before the run starts, with a message that names the
variable and the missing file, even where the network is reachable. The run's
identifier is the same with and without the variable. See
[Stock weights without network access](../../installation.md#stock-weights-without-network-access)
for the folder's layout. Point training fetches nothing: `polo26n.yaml` is package data
inside the fork.

**Cancelling a training run stops it at the next epoch boundary**, leaving `last.pt`
and `results.csv` complete up to the epoch that finished. Ultralytics cannot be
interrupted inside an epoch, so on a long one a cancel is not immediate.

**`train-sleap` needs a `head`, which decides whether the model runs alone.** A request
without one is refused with the choice. Use `single_instance` when every labeled frame
holds at most one animal, and the `centroid` and `centered_instance` pair otherwise.
`bottomup` is one model of many animals. `suggested_sleap_heads(max_instances_per_frame)`
in `mosaic.tracking.sleap.training` returns that choice from the most animals on one
labeled frame.

`single_instance`, `bottomup` and `multi_class_bottomup` produce a model that the `sleap`
tracker takes by itself. `centroid` and `centered_instance` are the two halves of a
top-down model, trained as two runs, and `multi_class_topdown` is a second half with
identity. Give the tracker the centroid run and then the second-half run. A `sleap` run
whose models include a `centered_instance` or `multi_class_topdown` model and no
`centroid` model is refused before it starts. A run whose only model is a `centroid` model
runs and publishes a table of one keypoint.

**SLEAP's two identity heads need labels that carry identity.** `multi_class_topdown`
and `multi_class_bottomup` classify which animal each detection is, so they train
against the tracks in the `.slp`. Labels with no identity give them no classes, and
training then succeeds and produces a model that learned none. A COCO file mosaic wrote
carries identity in each annotation's top-level `track_id`. For a COCO file from
another tool, `read_coco_keypoints` reads the key you name with `identity_key`:
`"attributes.track_id"` for CVAT, `"attributes.object_id"` for sleap-io, or
`"instance_id"`. It warns when the named key is empty on an instance that carries
identity under another of these keys. CVAT point exports carry none, so a set built
from one trains the other four heads only.

The `embedding` head trains a model that tells animals apart by how they look.
See [Train an embedding model](#train-an-embedding-model).

### Settings of each head

A pose head's unset settings take the values of the profile that SLEAP ships for the head,
so a request that states only `labels` and `head` trains the way SLEAP's own profile does:

| `head`                 | `input_scale` | `filters` | `filters_rate` | `max_stride` | `output_stride` |
| ---------------------- | ------------- | --------- | -------------- | ------------ | --------------- |
| `centroid`             | 0.5           | 16        | 2.0            | 16           | 2               |
| `centered_instance`    | 1.0           | 24        | 2.0            | 16           | 4               |
| `single_instance`      | 1.0           | 16        | 2.0            | 16           | 2               |
| `bottomup`             | 1.0           | 16        | 2.0            | 32           | 4               |
| `multi_class_bottomup` | 1.0           | 16        | 1.5            | 8            | 2               |
| `multi_class_topdown`  | 1.0           | 16        | 1.5            | 16           | 2               |

Every pose head also rotates each training sample by an angle up to `rotation`, which
defaults to 180 degrees. A request that states the head's values and one that leaves them
unset name one run. The embedding head fills none of them, and refuses `rotation` and
`output_stride`.

`input_scale` is the factor the images are resized by before training. The model trains at
that resolution, and `sleap` reads the scale back for each stage, so inference runs at it
too. A lower scale makes training and inference faster and the model less accurate.
`filters` and `filters_rate` set the width of a `unet` backbone: the first level's
filters, and the growth from one level to the next. `output_stride` is the stride of the
head's confidence maps, a power of two no larger than `max_stride`. A smaller stride gives
finer maps and costs more memory.

```bash
mosaic run -m dataset.yaml --kind train-sleap \
    --params '{"labels": "<prepare-training-data run id>", "head": "centroid", "input_scale": 0.25}'
```

- **A faster top-down model.** Train the centroid model at a lower `input_scale`.
  `sleap`'s own `input_scale` is refused for a pair, because it would rescale the crops as
  well. The centroid profile already trains at 0.5.
- **Strides.** sleap-nn raises `max_stride` to the largest stride of a head section
  without a message, so the run would train at a stride that its run id does not name.
  `train-sleap` refuses a `max_stride` below that stride, and an `output_stride` above
  `max_stride`. An override of the backbone's `output_stride` in `sleap_overrides` is
  refused as well, because sleap-nn replaces it with the smallest section stride. Set the
  `output_stride` field.
- **`convnext` and `swint`.** Their width is `backbone_size`, and `filters` and
  `filters_rate` are refused with them. They fill nothing but `rotation` and
  `input_scale`.
- **`sleap_overrides`.** A key that a typed field or the op writes is refused, and so is a
  section that holds one. That covers the epoch count, the seed, the validation fraction,
  the label paths, the checkpoint directory, the run name, and the path of every typed
  setting that is set, such as `data_config.preprocessing.scale` and
  `model_config.backbone_config.unet.filters`. One key would have two values. A key that
  names the path of an unset setting leaves that setting unset, so the override governs.
  Keys inside the chosen backbone or head section, and the `base_model` and `device`
  defaults, stay allowed. On Lightning Pose the same holds for `model.model_type`,
  `model.backbone` and `training.max_epochs`. The [ops reference](../../reference/ops.md)
  lists each refusal.

An exported model keeps its scale in the graph and needs frames whose scaled
size suits its stride.
[Faster SLEAP inference](run-a-tracker.md#faster-sleap-inference) covers both.

## 4. Use it

Either run the model directly over scoped videos, which bridges into `tracks/` like a
tracker does:

```bash
mosaic run -m dataset.yaml --kind infer-pose --params '{"model": "<run_id>"}'
```

`infer-points` and `infer-localizer` are the same shape for the other two model types.
A point model's `X`/`Y` is the point it was trained on, which is the body center only
when the annotated point was. `convert-points` records the CVAT `label` of each class's
points and refuses an export in which one class holds points of more than one label.
`infer-pose` and `infer-points` need their environment built and named first. Their
runner reads an entry's clips one after another, and an imgstore's chunk files when the
chunks are video, so neither needs a join or an export for those. A store whose chunks
are not video has to be exported first. Given the flags of the command above,
`mosaic prerequisites` prints the `export-store` runs that it needs. An entry of
several clips that includes a store is refused, because `export-joined` does not join
stores. The refusal names the `preprocess` command that makes the entry one file.
`infer-localizer` runs in mosaic's process, without an environment to build. It reads
clips and stores itself, and needs a join only for clips that differ in frame rate.

A YOLO or POLO model predicts at the number in `imgsz`. Under the default `"auto"` it
predicts at the size recorded with its mosaic training when you name it by its training
run id, and at 640 for any other model, a weights path included. A number in `imgsz`
must be above 0. The image size is part of the `run_id`. Stating the size that `"auto"`
gives names the same run as `"auto"`.

Or hand the model to a tracker as its detector:

```bash
mosaic track trex -m dataset.yaml --set detect_model=<run_id>
```

`detect_model` takes the training run's `run_id`, exactly as `infer-pose` does above.
A path to a weights file works too, if the weights came from somewhere else.

The difference is identity. Inference detects animals frame by frame; a tracker links
those detections across frames into individuals. An inference table's `id` numbers the
detections of each frame from 0, and one `id` in two frames need not be one animal. If
you need to know which animal is which, you want the tracker.

## 5. Train one model from several datasets

A detector usually gets better with annotations from more than one experiment, and a
good one is worth using everywhere. Both want the model to live somewhere that is not
any single experiment's dataset. That place is a **library**: an ordinary mosaic
dataset whose job is to hold models.

### Save annotations as revisions

Annotations reach a dataset as **revisions** of a keypoint set, under
`labels_raw/keypoints/<set>/rev1`, `rev2`, and so on. The Mosaic app saves one when
you train from the set or export it. From Python:

```python
from mosaic.core.annotations.projection import write_keypoint_set_revision

saved = write_keypoint_set_revision(
    ds, set_key="openfield", annotations=annotation_set, origin={"note": "after review"}
)
saved.revision   # 3
saved.written    # False if nothing had changed since revision 2
```

`annotation_set` is a `PoseAnnotationSet` from
`mosaic.core.annotations.pose_annotations`: every frame with whether it is finished and
the group and sequence it came from, every pose with its aliases and left-right keypoint
pairs, and every object. Save the whole set, not just what one model should see;
choosing that is the next step's job.

To bring in hand labels from DeepLabCut or Lightning Pose, read the
`CollectedData_<scorer>.csv` or `.h5` file, widen the set to a `PoseAnnotationSet` and
save it:

```python
from mosaic.core.annotations.pose_annotations import widen
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.annotations.readers import read_deeplabcut_labels

labels = read_deeplabcut_labels(
    "project/labeled-data/video1/CollectedData_me.csv",
    skeleton=(("nose", "neck"), ("neck", "tail")),
)
write_keypoint_set_revision(
    ds,
    set_key="openfield",
    annotations=widen(labels),
    origin={"file": "CollectedData_me.csv"},
)
```

The file holds neither the images nor the skeleton, so the reader reads each image's
size from the image and takes the skeleton, as pairs of keypoint names, from you.

- `image_root` is where the rows' image paths start. It defaults to the project root, two
  levels above a file inside `labeled-data/<video>/`, and otherwise to the file's own
  directory, which is where Lightning Pose keeps `CollectedData.csv`. A missing image is
  refused, naming the root that was tried.
- A multi-animal file gives one object per individual with a placed keypoint, with the
  individual's name as its `track_id`.
- A multi-animal file's unique bodyparts, which belong to no individual, are refused with
  their names. `drop_unique_bodyparts=True` drops them.
- A filled `x, y` pair is a placed keypoint and an empty cell is an absent one. A label
  file cannot express occlusion, so none is claimed.
- A `.h5` file in pandas' `table` format loads only with `MOSAIC_TRUST_PICKLED_FILES=1`.
- A prediction table, which carries `likelihood`, is refused. The `deeplabcut` track
  converter reads those.

Each revision holds that state as `annotations.mosaic.json`, and beside it a COCO
Keypoints export, `annotations.coco.json`, that CVAT and other COCO tools open. The
export holds the finished frames only, one category per pose, and each object's alias
under `attributes`.

A revision is never rewritten, and saving a state that did not change writes nothing.
That is what lets a model say exactly which annotations it was trained on.

### Build the library and claim what to train on

```bash
mosaic init libraries/lab

mosaic sources add -m libraries/lab/dataset.yaml --kind labels --series keypoints \
    --id mice-openfield --path /data/mice/labels_raw/keypoints/openfield \
    --file rev3/annotations.mosaic.json
mosaic sources add -m libraries/lab/dataset.yaml --kind labels --series keypoints \
    --id rats-arena --path /data/rats/labels_raw/keypoints/arena \
    --file rev1/annotations.mosaic.json

mosaic scan -m libraries/lab/dataset.yaml --kind labels
```

Name the revisions you want with `--file`. The list is then also the record of what
this library has trained on. To train on a later revision, add it with
`mosaic sources add-files` and scan again.

### Prepare, then train

```bash
mosaic run -m libraries/lab/dataset.yaml --kind prepare-training-data \
    --params '{"sets": [{"set_key": "openfield"}, {"set_key": "arena"}], "target": "yolo-pose"}'
```

This merges the sets into one training dataset and **copies the images in**, so the
library can be moved, and the datasets it drew from can be archived, without breaking
the model. `target` is `yolo-pose`, `polo`, `sleap` or `litpose`. Frames from one
recording are kept together in one split, so a validation score measures recordings the
model has not seen. Every sequence of a [divided
recording](../../dataset.md#divide-a-recording) is part of that recording. A revision
records the divided recording of each frame, as the dataset it was saved in declared the
frame's group then, so the library needs no link to that dataset. Declare a continuous
group before the save that should split by it. A revision saved earlier splits each of
its sequences on its own. `"split_by": "sequence"` keeps only each sequence together, so
the hours of one recording can fall on both sides of the split. `"split_by": "frame"`
splits image by image, and its scores are optimistic. The split is a hash of each
recording and the `"seed"`, so a recording keeps its split when others are added, and a
different `"seed"` changes the draw. `"split_by": "group"` keeps every sequence of a
label together, named in `sequence_groups` by sequence name, or by
`<origin_uuid>:<group>:<sequence>` (each part percent-encoded) where names repeat. A key
that matches no sequence is refused, and so is `sequence_groups` under the default
`"split_by": "recording"`.

With target `sleap` and a test share above 0, the test frames leave SLEAP training
altogether: neither `.slp` file holds them. Use `"split": [0.85, 0.15, 0]`
for `sleap` when a hold-out serves evaluation. Lightning Pose keeps its own split: it
draws validation from every frame with its own seed. For Lightning Pose only a hold-out
gives an honest evaluation.

### Keep annotations out for evaluation

`"holdout": [{"set_key": "arena"}]` keeps the named annotation sets out of training and
validation. Every frame that shares a split unit with a held-out frame (its recording,
its sequence under `"split_by": "sequence"`, or its group under `"split_by": "group"`)
leaves training and validation, so the model
has not seen the recordings it is scored on. The model's provenance lists the held-out
sets.

Only frames marked finished are trained on. A set whose objects use more than one pose
needs the one to train named, as `"pose": "mouse"`; objects of other poses are then
background. `"class_by": "alias"` trains each alias as its own class, and refuses a
set with an object of that pose that has none, since leaving it unlabelled would teach
the model it is background. A box the annotator did not draw is the padded one the
annotator saw; `"bbox"` replaces that padding for this run. A pose with left-right
keypoint pairs trains `yolo-pose` with horizontal flips, swapping each pair; one
without pairs trains without flips. A `yolo-pose` dataset also names its keypoints, in
the order of the pose, so the model trained on it carries the names and not the numbers
`0`, `1`, and so on.

Leave `revision` out to take the latest one claimed, or pin it with
`{"set_key": "openfield", "revision": 3}`. Either way the run is named by what the
revision contains, so the same annotations always give the same prepared dataset.

Then hand the trainer the **run id** the preparation returned:

```bash
mosaic run -m libraries/lab/dataset.yaml --kind train-pose \
    --params '{"data": "prepare-training-data.0.4-<digest>", "epochs": 100}'
```

Pass the run id rather than a path to its `data.yaml`. A path is a location, so the
same data at two paths would count as two different models.

### Fine-tune

`train-sleap` takes `base_model`, a run id (or a weights path), and trains on the new
annotations with its backbone and head starting from those weights, at epoch zero with a
fresh optimizer. The base must be a training of the same head. Fine-tuning is a new run,
with its own id.

A pose-head fine-tune follows its base. Each setting that the request leaves unset
(`filters`, `filters_rate`, `max_stride`, `output_stride` and `input_scale`) takes the
value that the base's training configuration states, so the new model has the base's
architecture and scale. A base without a configuration, or one that does not state a
setting, leaves it to sleap-nn's default. A base named by path adds its configuration to
the run's name, so editing that file names a new run. `rotation` fills as it does for any
pose head. `filters` and `filters_rate` stay refused with `base_model`.

When the run starts, a stated `output_stride` above the base's `max_stride` is refused,
and so is a stated `max_stride` below a stride that the base states. A base trained
outside SLEAP's profiles keeps the strides it states, whether or not they follow the
head's ratio. A fine-tune of an embedding model keeps its run id.

### Predict on frames

```bash
mosaic run -m libraries/lab/dataset.yaml --kind predict-frames \
    --params '{"model": ["<run_id>"], "frames_run_id": "<extract-frames run id>"}'
```

Runs a trained model on the frames of an extraction run, to pre-fill an annotation
tool or to score the model. Name a model by its run id, and a SLEAP top-down pair as two
ids, the centroid run and then the centered-instance run. The predictions land in
`frame_predictions/predict-frames/`. The default `conf_threshold` (0.05) is lower than
the inference ops' (0.25), to keep weak detections for an annotator to correct.
A YOLO or POLO model predicts at the number in `imgsz`. Under the default `"auto"` it
predicts at the size recorded with its mosaic training when you name it by its training
run id, and at 640 for any other model, a weights path included. A SLEAP or Lightning
Pose model reads no image size.

### Score a model

```bash
mosaic run -m libraries/lab/dataset.yaml --kind score-predictions \
    --params '{"prediction_runs": ["<predict-frames run id>"], "labels": [{"set_key": "arena"}]}'
```

Compares the predictions with the annotated frames: detection (found, false positives,
duplicates), PCK at 0.05, 0.1 and 0.2 of each instance's size, mOKS, and the rate of
swapped left-right keypoints, each with a bootstrap interval. `prediction_runs` are
the runs of one model, scored as one pool. By default the frames the model trained or
validated on are left out, so score a hold-out or frames the model never saw, and set
`"exclude_seen": false` only to see the optimistic number. When the model's training
frames cannot be traced, for example for a model fine-tuned from a model named by a
path, every frame is scored and the summary's `training_frames_known` is false, with
the reason in `training_frames_reason`.

A keypoint that the annotator left where the model put it is untouched, and is left out
of the keypoint metrics for every model, so the score does not reward the model that
pre-filled the frame. Untouched points are recognized only on objects that record the
predicting run, and every keypoint of any other object counts as moved. Untouched points
of a run that was not scored are compared without the keypoint map, which also reads a
keypoint moved exactly onto another predicted keypoint as untouched.

mOKS is not Ultralytics' pose mAP, which uses sigma `1/n_keypoints` unless
`kpt_oks_sigmas` is set, and not sleap-nn's evaluation, which drops false positives. Set
`oks_sigma` or `oks_sigmas` to compare. Read the result with
`mosaic.tracking.frame_predictions.read.read_score_summary`.

### Use the model from any dataset

```bash
mosaic links add -m /data/mice/dataset.yaml --id lab --path ../../libraries/lab \
  --provides models
mosaic run -m /data/mice/dataset.yaml --kind infer-pose --params '{"model": "<run_id>"}'
```

Once a dataset links a library, a model there is named by its run id exactly as one
trained locally is. Give the link as a relative path when the two datasets move
together.

To keep a model in a library instead of the dataset that trained it, copy its run root
with `copy_run_root(src, dst, kind="train-pose", run_id="<run_id>")` from
`mosaic.tracking.ops.copy_run_root`. The call is a dry run until you pass
`dry_run=False`, and its report names the files it would copy. The copy keeps the run
id and records the dataset it came from in `.mosaic-origin.json`. Copying again from
that dataset changes nothing, and a copy is refused with `CopyRefusedError` when the
library already holds the run id from another dataset.

### Ask a model what it saw

```bash
mosaic models provenance -m /data/mice/dataset.yaml train-pose.0.3-<digest>
```

Prints the prepared dataset behind the model, the pose that dataset was narrowed to,
and each annotation revision behind it, with whatever was recorded when the revision
was saved. If a dataset it drew from has since been archived, the answer says which
revisions are no longer on disk.

## Train an embedding model

`head: "embedding"` trains a network that maps the crop of each detection to an
appearance vector. It predicts no pose and runs only as the last model of a `sleap`
model list, after the detection models.
[Identify individuals by appearance](../analysis/identify-individuals.md) shows the whole
path. It needs sleap-nn 0.3.5 or later. An embedding model fine-tunes only from an
embedding base, and an embedding base fits no other head.

The objective of the training is contrastive: crops of one individual are pulled
together, and crops of different individuals are pushed apart. The scope names what counts
as one individual:

| Scope | Crops of the same individual are | Labels it needs |
| --- | --- | --- |
| `tracklet` | Crops of one track in one window | A `prepare-embedding-data` run |
| `global_id` | Crops with the same track name in any video | A `prepare-training-data` run with `track_by="alias"`, and the declaration below |
| `aug_view` | Two augmented views of one crop | Any labels |

Measured at sleap-nn's earlier defaults with a stem stride of 4, a loader batch of 64, 8
groups of 8 crops per training batch and a crop size of 320, the `aug_view` scope took
19.7 GB on a 20 GB GPU against 13.3 GB for `tracklet`, and on four similar mice it
retrieved no better than `tracklet`.

Labels from `prepare-embedding-data` train with the `tracklet` scope, and all other
labels with `global_id`. A scope is set at the key
`model_config.head_configs.embedding.embedding.objective.positives.scope`, in
`sleap_overrides`.

`global_id` rests on a claim that only you can make: each track name is one individual in
every video. The meaning of an alias differs between datasets. mosaic asks you to say it:

```json
{"head": "embedding", "labels": "prepare-training-data.0.4-<digest>",
 "sleap_overrides": {"data_config.identity.track_names_are_global": true}}
```

The run refuses, before it starts, each of these:

- `global_id` without that declaration.
- `global_id` on labels other than a `prepare-training-data` run with `track_by="alias"`.
  A path to a `.slp` is refused, because mosaic cannot read how its tracks were named. A
  preparation made before `track_by` was recorded fills it when you run it again.
- `tracklet` on labels other than a `prepare-embedding-data` run. A mosaic annotation
  preparation merges recordings into one SLEAP video per image size. Its tracks are not
  per-video tracks.
- `tracklet` with `negatives.restrict_same_video` other than `true`, which would draw the
  same animal from another window as a negative.
- `global_id` or `tracklet` on labels with fewer than two tracks.
- Labels with no validation file. The run validates on the `.slp` shards under `val/` of a
  labels directory, or on the `labels.val.slp` beside a `.slp`. It takes no
  `validation_fraction` split, because a random split puts frames of one track on both
  sides and inflates the retrieval score. `prepare-embedding-data` writes the shards.
- A `device` that names more than one CUDA index, and a `trainer_config.trainer_devices`
  other than 1.

Typed fields set the backbone and the training. Each is unset by default. Unset, a pose
head keeps sleap-nn's default, apart from `max_stride`, which a unet without `base_model`
fills from the head's profile ([Settings of each head](#settings-of-each-head)). An
embedding head takes the value that trained
[the four-mice embedding model](../analysis/identify-individuals.md#how-well-it-separates):

| Field | Sets | Embedding value |
| --- | --- | --- |
| `batch_size` | the batch of both data loaders. An embedding head draws each training batch from the objective's sampler, `groups_per_batch` times `samples_per_group` crops, so this sets its validation batch | 64 |
| `backbone_size` | the convnext or swint size: `tiny`, `small`, `base` or `large` (swint has no `large`) | `tiny` |
| `pretrained_backbone` | whether a convnext or swint backbone starts from the ImageNet weights of its size. sleap-nn downloads them at first use, also when the run fine-tunes from a base model, so on a node without network access set `false`, or put the checkpoint in the folder that `MOSAIC_PRETRAINED_DIR` names (with it set, a run refuses a missing one before it starts) | `true` |
| `stem_stride` | the stride of a convnext or swint stem. Its kernel stays at 4, so the ImageNet weights load at any stride | 4 |
| `max_stride` | the backbone's `max_stride`, where the embedding head pools | 16 times `stem_stride` on convnext and swint, 16 on unet |
| `optimizer` | `Adam` or `AdamW` | `AdamW` |
| `learning_rate` | the optimizer's learning rate | 1e-4 |
| `ensure_grayscale` | whether the images are converted to one channel | `false`, because color can tell animals apart. Set `true` for grayscale video |
| `cache_images` | whether sleap-nn holds the decoded images in memory | `false`. 2,880 RGB 1080p frames take about 17 GB |

sleap-nn's own defaults suit no embedding run: a stem stride of 2 filled 20 GB of GPU
memory, and the validation pass at a batch of 4 took more than 10 minutes for 20 steps
that a batch of 64 ran in about 35 s. `backbone_size`, `stem_stride` and a true
`pretrained_backbone` are refused with `unet`. sleap-nn sets a convnext or swint
`max_stride` to 16 times the stem stride, so another value is refused. On a pose head
sleap-nn trains ImageNet weights on RGB images, so `ensure_grayscale` with
`pretrained_backbone` is refused. An embedding run also initializes with xavier,
evaluates every epoch, and keeps the checkpoint with the best validation value of
`trainer_config.eval.select_metric`, the metric sleap-nn stops early on: rank-1 by
default, or the metric that `sleap_overrides` sets. The run writes
`trainer_config.model_ckpt.monitor` as `eval/val/<metric>` with its `mode`, `min` for
`eer` and `max` for the others. A `sleap_overrides` monitor or mode that disagrees with
the selection metric is refused. `sleap_overrides` applies after the typed fields.

sleap-nn sizes the crop from the labels. If it clips animals, set
`data_config.preprocessing.crop_size` in `sleap_overrides`. In
[a measured run on four mice](../analysis/identify-individuals.md#how-well-it-separates),
the automatic 256 pixel crop clipped 12 of 15,360 instances, and 288 pixels contained
all of them. A shorter epoch needs both `trainer_config.train_steps_per_epoch` and
`trainer_config.min_train_steps_per_epoch`, because sleap-nn raises the first to the
second without a message.

The run trains with light augmentation: rotation of up to 10 degrees and a 5% shift, and
no flips, erasing or intensity changes. Those would remove appearance cues that the
model learns. These are the values of that run, and a starting point.

## Augmentation

`train-pose` and `train-points` rotate each training image by up to 180 degrees, because
animals face any way. Their `augmentation` defaults to `standard`, which sets `degrees` to
180 and leaves every other Ultralytics key at its default. A request that omits
`augmentation` and one that states `"standard"` name one run. Set `"augmentation": null`
to train with Ultralytics' defaults and no rotation, or name another preset (`none`,
`light`, `medium` or `heavy`) or a dictionary of keys. `train_overrides` applies after the
augmentation, so a `degrees` set there wins.

Albumentations is opt-in. Build the training environment with
`uv sync --python 3.12 --extra augment` to add it. Ultralytics then applies Blur,
MedianBlur, ToGray and CLAHE at p=0.01 during YOLO and POLO training. Nothing records
which way a run went, so decide before you build: the choice belongs to the environment,
not to a mosaic extra.

## Worked examples

Two notebooks train a model from tracks nobody labelled by hand, on data they
download themselves:

- [`calms21-pose-training-and-tracking.ipynb`][calms21-pose] turns CalMS21's MARS
  keypoints into YOLO pose annotations through mosaic's `AnnotationSet`, trains with
  `train-pose`, and hands the result to TRex as a detector.
- [`shiners-polo-tracking.ipynb`][shiners-polo] does the same for POLO **point**
  labels, where a label row is `<class> <radius> <x> <y>` and the radius is derived
  from the data rather than typed in.

Both are bootstrapping rather than annotation -- the labels are as good as the
tracker that produced them -- and both say so.

[calms21-pose]: https://github.com/EcodylicScience/mosaic/blob/main/notebooks/calms21-pose-training-and-tracking.ipynb
[shiners-polo]: https://github.com/EcodylicScience/mosaic/blob/main/notebooks/shiners-polo-tracking.ipynb
