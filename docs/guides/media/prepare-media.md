# Prepare and index your media

Everything downstream reads video through the media index, so indexing comes first.
[The mosaic dataset](../../dataset.md) covers declaring a media source and scanning it;
this page covers what happens after, and the media work a dataset sometimes needs.

## What the index records

`ds.scan_media()` probes each file with `ffprobe` and writes one row per recording:
where the file is, its container and codec, resolution, duration, frame rate, frame
count, and a `video_uuid`. Features and trackers resolve video through those rows, not
by walking directories.

To inspect one file without a dataset:

```bash
mosaic media probe recording.mp4
mosaic media compare original.mp4 copy.mp4
```

`probe` prints the measured facts as JSON. Given an imgstore directory, it also prints
the store's camera serial, chunk size, chunk count and the codec of its first chunk.
`compare` reports whether two files are the same recording, and returns the verdict as
its exit code.

!!! note "Raw `.h264` files"

    A bare H.264 stream has no container, so its header metadata is unreliable. mosaic
    measures the true frame count and frame rate by scanning packets, and decodes such
    files sequentially. Nothing extra is required of you — just index them like any
    other recording.

## Transcode

Some recordings are awkward to seek or decode repeatedly. Transcode produces a
derivative beside the original and links the two, so features can read the derivative
while the index still points at what you recorded.

```bash
mosaic run -m dataset.yaml --kind transcode \
    --entries day1:trial01 --params '{"target": "analysis"}'
```

`target` is `analysis` (seekable, for repeated frame access) or `playback` (browser
friendly). Derivatives land in `media/` with their own index. `mosaic prune-media`
deletes any that nothing links to and no current recipe would rebuild.

A browser cannot play an [imgstore](#recordings-in-several-files), which is a
directory. `"target": "playback"` decodes it and writes one mp4 for the store, or for
each [division](#an-imgstore-divided-into-sequences) of it, holding its frames at its
frame rate. The `analysis` target refuses a store: mosaic reads a store directly, and
`export-store` writes the video that a tool opens. A store that is exported and played
is therefore encoded twice. `mosaic inventory` counts a store without a playback file
under `needs_transcode:image_store` of `transcode:playback`.

For a one-off file outside a dataset:

```bash
mosaic media transcode recording.mp4 --target analysis --output derivatives/
```

To crop, mask, trim or adjust a recording before a tracker reads it, see
[Pre-process media for a tracker](preprocess.md).

## Recordings in several files

A recording split into clips is one entry, and so is a Motif or Loopbio imgstore, a
directory of chunk files. `scan_media()` finds a store natively, one entry per store,
and every frame-reading feature opens it directly.

What a tool needs before it reads such an entry depends on how it reads:

| Tool | An entry of several clips | An imgstore |
| --- | --- | --- |
| TRex, SLEAP, Lightning Pose | `export-joined` | `export-store` |
| Ultralytics tracking, `infer-pose`, `infer-points` | Nothing | Nothing when its chunks are video, otherwise `export-store` |
| `infer-localizer` | `export-joined` only for clips at different frame rates | Nothing |

TRex, SLEAP and Lightning Pose open one video file, so mosaic writes the clips' join or
the store's video first. Ultralytics and the two inference ops read the entry's files
one after another, so nothing is copied. A store whose chunks hold images, raw arrays,
or Bayer or YUV data is still read through its export. The store's video has the
store's frame rate, measured from its frame times. The export ignores the rate that the
chunk files declare, and Motif declares 25 fps on every chunk.

`export-joined` labels the join at its first clip's frame rate, so a tracker that reads
the join counts time at that rate, whatever rate the later clips were recorded at. For
another label, make a media variant with no steps, `codec` `h264` and `fps` (the default
`av1` is refused without steps), and name it in the tracker's `media`:

```bash
mosaic run -m dataset.yaml --kind preprocess --entries day1:trial01 \
    --params '{"steps": [], "codec": "h264", "fps": 30}'
```

This re-encodes, where a join copies. The
[`preprocess` reference](../../reference/ops.md#preprocess) says under `fps` which
per-second columns of the tracker's table are dropped.

A store's row in the media index records the codec of its chunks and whether its frame
times keep a constant rate, both measured from the store, and the total size and newest
time of its metadata, chunk videos and chunk indexes, not of an image store's frame
files. A scan or `write_media_index` measures them again. `mosaic reprobe-media` leaves
them on a store row whose identity is unchanged, and rewrites them when it patches the
row for another reason, such as a new or changed store uuid or a stale facts cell.

[`mosaic prerequisites`](../../reference/cli.md#mosaic-prerequisites) takes the
`--kind`, `--params` and scope flags of a `mosaic run` command and prints the runs to
make first:

```bash
mosaic prerequisites -m dataset.yaml --kind trex \
    --params '{"detect_type": "background_subtraction"}'
```

```text
kind: trex
media: the entry media
runs: 1
  1. export-joined export-joined-67dcc35d06
     mosaic run -m /data/ds/dataset.yaml --kind export-joined --entries day1:trial01 --params '{"reencode":false}'
refusals: 0
command:
  mosaic run -m /data/ds/dataset.yaml --kind trex --params '{"detect_type":"background_subtraction"}'
```

Run the commands under `runs` in order, then the one under `command`. The verb does not
run them and leaves the dataset unchanged. An entry that cannot be made readable, such
as clips of two frame sizes, is listed under `refusals` with its cause and remedy, and
the op's command then names only the entries that the op can read. `--json` prints the
same as one object. A run that needs a file it does not have stops before it starts and
names the command that makes it.

For `mosaic track <kind>`, pass `--kind <kind>` and give its `--set` settings as one
`--params` object, such as `--params '{"media": "<run_id>"}'`. Of a tracker's settings,
`mosaic prerequisites` reads `media` and `camera`. For an entry of several cameras, name
the camera that the tracker reads, such as `--params '{"camera": "left"}'`.

### Imgstores from several cameras

The synchronized cameras of one Motif recording are one entry. `scan_media()` groups the
stores that share a `synchronizationuuid` under their shared base name (`rec` for
`rec.CAM1` and `rec.CAM2`), and each store becomes a `camera` row of that entry, named by
its `camera_serial`. A store recorded by an independent camera is an entry of its own.
The index records each store's serial in `camera_serial`. Cameras that record together
without a `synchronizationuuid` are declared as a camera set
([Several cameras](../../dataset.md#several-cameras)).

A scan refuses stores it cannot group, and writes nothing:

- The stores of one synchronized recording have different base names.
- A synchronized recording has two or more stores and one of them has no
  `camera_serial`, whether its folders are scanned together or one after another.
- Two stores that are not one synchronized recording derive the same entry, as when
  each camera's folder holds a store named by its start time alone
  (`cam1/20210219_112253` and `cam2/20210219_112253`). This holds whether the folders
  are scanned together or one after another, and for two stores of one camera as well.
  Rename the store directories apart, or assign each store its entry with
  `write_media_index`.

`write_media_index` refuses a scope holding unsynchronized stores of different cameras,
unless one declared camera set holds their serials. The stores of one camera under one
scope join its entry as clips.

### An imgstore divided into sequences

A long recording, such as a day of one Motif camera, can be divided into sequences of
whole chunks, each read as an entry. Declare the media source with
`--divide-frames` ([Divide a recording](../../dataset.md#divide-a-recording)), or give a
`MediaIndexScope` a `division`. Each sequence's row in the media index has the store's
`abs_path` and the trailing cells of its chunks, and the sequence reads only those
chunks. Its frame 0 is the first frame of its first chunk. A tool that opens the files
itself is handed those chunks, or the `export-store` video of the sequence. A
synchronized set of stores is not divided.

## Extract frames to annotate

```bash
mosaic run -m dataset.yaml --kind extract-frames
```

Writes 20 PNGs per video into `media/frames`, picked by `kmeans`: visually diverse frames,
so the annotation budget is not spent on near duplicates. `--params '{"n_frames": 40}'`
changes the count, and `"method": "uniform"` spreads the sample evenly across each video
instead. The method names are matched exactly: `"KMeans"` is refused rather than folded to
lower case. Narrow with `--entries`, `--groups` or `--sequences`; naming a selector inside
`--params` is refused. [Train a pose model](../tracking/train-a-pose-model.md) picks up
from here.

When a video is replaced after its frames were extracted, and the media index was updated
([`mosaic reprobe-media`](../../reference/cli.md#mosaic-reprobe-media)), a repeated run
fails that entry and keeps its frames, because annotations name them by path. Set a new
`revision`, such as `--params '{"revision": 1}'`, to extract the current video as a new
run. A video that is read through a transcode is transcoded again first. `mosaic
inventory` reports the earlier run as `complete-but-drifted`.

### Extract the frames you choose

To annotate particular frames — where a tracker loses an animal, say — list them with
`method: "list"`. Each item names an entry and the frame indices to write for it:

```json
{
  "method": "list",
  "frames": [
    {"sequence": "trial01", "indices": [1745, 3487, 14237]},
    {"group": "day2", "sequence": "trial07", "indices": [0, 600]}
  ]
}
```

```bash
mosaic run -m dataset.yaml --kind extract-frames --params @frames.json
```

```python
from mosaic.tracking import extract_frames
from mosaic.tracking.frame_extraction import EntryFrames, ExtractFramesParams

params = ExtractFramesParams(
    method="list",
    frames=(EntryFrames(group="", sequence="trial01", indices=(1745, 3487, 14237)),),
)
extract_frames(ds, params)
```

An index counts from 0 across a recording's clips in order, which is the axis of its
tracks' `frame` column, so frame numbers read off a track table can be listed as they
are. Order and repeats do not matter. The list chooses the entries: without a selector
every listed entry is extracted, and `--entries` narrows the list. `n_frames`,
`start_frame` and `end_frame` are refused under `list`, and an index past the end of a
recording is refused before anything is written. Each camera is checked against its own
length. A camera with a clip whose frames were never counted has no known length, and
listing frames for it is refused until `mosaic reprobe-media --apply` has counted them.

### Leave out frames you already annotated

`exclude` takes the same items as `frames` and keeps those frames out of a `uniform` or
`kmeans` sample. `exclude_spacing` also removes the candidates at most that many
frames from one:

```json
{"method": "kmeans", "n_frames": 20,
 "exclude": [{"sequence": "trial01", "indices": [1745, 3487]}]}
```

An entry the run does not cover is ignored, and `list` refuses `exclude`. Excluded
indices are checked as listed ones are. A `uniform` or `kmeans` run that excludes nothing
from a camera reads it whether or not its frames were counted.

From Python, `entry_frames_from_mapping` builds `frames` or `exclude` from a mapping of
`(group, sequence)` to frame indices. With `skip_empty=True` it drops an entry that has
no frames, which leaves the run the same as one that never named the entry:

```python
from mosaic.tracking.frame_extraction import (
    ExtractFramesParams,
    entry_frames_from_mapping,
)

annotated = {("", "trial01"): [1745, 3487], ("", "trial02"): []}
params = ExtractFramesParams(
    n_frames=20, exclude=entry_frames_from_mapping(annotated, skip_empty=True)
)
```

### Extract frames that `select-frames` chose

`select-frames` proposes frames from a tracks variant: where an id jumps, keypoint
confidence is low or a keypoint is missing, two rows are one animal, or fewer animals
than `n_expected` are found. It reads a variant that a tracker or an infer op
published from the full media, and refuses a converted, resampled or trimmed one,
because only the full media has a frame axis that matches the video.

```bash
mosaic run -m dataset.yaml --kind select-frames \
    --params '{"source_tracks_run_id": "<tracks run id>", "n_frames": 20}'
mosaic run -m dataset.yaml --kind extract-frames \
    --params @selections/select-frames/<run id>/extract-frames.params.json
```

The second command extracts the selection with method `list`. Pass `exclude` to
`select-frames` with the frames already annotated, and the selection stays clear of
them.

### A recording whose clips differ in frame rate

A recording split into clips at different rates (30, 29.95 and 31 fps, say) cannot be
read as one timeline from its clips. Frame extraction reads it from its joined video
instead, under every method, and refuses the recording until one exists. Given the
flags of the extraction, `mosaic prerequisites` prints the join to run first:

```bash
mosaic prerequisites -m dataset.yaml --kind extract-frames \
    --params '{"n_frames": 20, "method": "kmeans"}'
```

## Calibrate for physical units

Tracks from a tracker are in video pixels. To get centimeters, record a per-video scale
on the media index, then run the `scale-to-cm` feature:

```python
ds.set_media_calibration(0.043)                              # every recording
ds.set_media_calibration(0.051, group="day2", sequence="trial07")   # one of them
ds.set_media_calibration(0.047, recording="23036146_20210219_112253")  # one recording
ds.set_media_calibration(0.049, recording="night", camera="left")      # one of its cameras
```

A scale is not a [camera calibration](../../dataset.md#camera-calibrations), which
describes where each camera of a rig stands.

`recording=` names a recording as `mosaic describe --json` lists it, and the value is
written on the media row of each of its sequences. A sequence that a later scan adds to a
divided recording, such as the next hour of a store, takes the scale of its camera's
earlier sequences. `ds.media_calibration(group, sequence)` reads a sequence's scale and
refuses when its cameras record different scales. Pass `camera=` to read one of them.
`scale-to-cm` and `hidra` read the scale of the camera that the sequence's tracks were
made from, also through another feature's output. Where the tracks name no one camera,
or only some of the inputs name one, every camera of the sequence must record one scale.
A camera that the tracks name and that the media no longer lists for the sequence is
refused, whatever the other inputs name.

A file keeps its scale when its media row is written again: by a rescan,
`ds.write_media_index` or `rearrange_media`, also in another sequence or with new content.
Calibrate again after you replace a video with one of another scale.

```python
from mosaic.behavior.feature_library import ScaleToCm

ds.run_feature(ScaleToCm(params={"mode": "convert"}))
```

`mode="convert"` returns a whole track-shaped table in centimeters, which downstream
features can read like any other tracks input. The default `mode="derive"` adds
suffixed copies of the length columns instead. The feature refuses to run on an
uncalibrated dataset rather than assuming a factor.

The scale is not part of the run id. Each row records the scale its entry read, so after
`set_media_calibration` changes or clears a sequence's scale, running the feature again
recomputes that sequence alone under the same run id (a cleared scale is refused as an
uncalibrated one is), and `mosaic inventory` reports the run `complete-but-drifted`.
A feature that reads the converted output recomputes that sequence once the conversion
has, under its own run id, and `mosaic inventory` reports it drifted until then. A run
from before the toolkit recorded the scale gains the record, and recomputes each such
sequence once, only when you run the feature directly with `mosaic run` or
`run_feature`. A recipe that serves it does not notice a later recalibration. Run each
media-scaled `scale-to-cm` run once directly after upgrading.

## Reference

[Ops](../../reference/ops.md) has every parameter for `transcode`, `export-store` and
`extract-frames`; [CLI](../../reference/cli.md) has the `mosaic media` commands.
