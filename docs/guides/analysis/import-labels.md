# Import behavior annotations

Manual behavior annotations — who did what, when — come in as **labels**. Supervised
classifiers train on them, `overlay` draws them, and clustering is scored against them.

Three steps, the same shape as importing tracks: declare where the files are, scan,
convert.

Keypoint annotations for training a pose model are a different kind of label and
arrive a different way, as saved revisions: see [train a pose
model](../tracking/train-a-pose-model.md#5-train-one-model-from-several-datasets).

A behavior scoring that the platform stores is read as saved revisions as well, with no
conversion: a classifier step names the scoring in its `labels` value, as
[Train on a scoring's revisions](classifier-scoring-revisions.md)
describes.

```bash
mosaic sources add -m dataset.yaml --kind labels \
    --path /data/boris_exports --patterns '*.csv' --src-format boris_aggregated_csv
mosaic scan -m dataset.yaml --kind labels
mosaic convert-labels -m dataset.yaml --kind behavior
```

From Python:

```python
from mosaic.core.manifest import LabelsScanSource

ds.add_scan_source(LabelsScanSource(
    id="boris",
    path="/data/boris_exports",
    patterns=("*.csv",),
    src_format="boris_aggregated_csv",
))
ds.scan_labels()
ds.convert_all_labels(kind="behavior")
```

That writes `labels/behavior/<group>__<sequence>.npz`, one per entry, with a row per
frame per individual. Every feature that reads labels reads them from there.

`convert-labels --json` reports the labels variant it wrote into, and how many files
it wrote, converted again, and kept.

Run `mosaic scan --kind labels` and `convert-labels` again after a label file changes.
A file is converted again when the scan now records another checksum for the source
it came from, and kept otherwise, so an unchanged file writes nothing. A source
declared with `--no-md5` (`md5: false`) has no checksum to compare: its files are kept, the run
says how many, and `--overwrite` converts them again. Two files that produce the same
observation and subject are refused, naming both.

## Convert as a recipe step

The conversion can also be a step of a recipe, so one request converts the tracks and
the labels and computes on them. The scan stays a separate command: a conversion step
whose format has no scanned file is refused when the recipe is planned.

```json
{"steps": [
  {"id": "tracks", "type": "op", "kind": "convert-tracks",
   "params": {"source_format": "tracktor_corrected_tsv"}},
  {"id": "labels", "type": "op", "kind": "convert-labels",
   "params": {"kind": "behavior", "source_format": "boris_aggregated_csv",
              "params": {"fps": 30.0}}}
]}
```

`params` takes the converter's settings below, and refuses one the converter does not
declare. A feature's `labels` field then takes `{"step": "labels"}`, which reads the
labels that step writes, even where the dataset holds another conversion of them.

A label conversion runs after every step of the recipe that writes tracks, wherever
the recipe declares it. A converter of second-based events (the two BORIS formats and a
custom template) places each event on the entry's tracks, and so needs them first.

## The formats mosaic reads

| `--src-format` | Reads |
| --- | --- |
| `boris_aggregated_csv` | BORIS Aggregated Events export, CSV or TSV |
| `boris_pandas_pickle` | BORIS pandas DataFrame pickle, only with `MOSAIC_TRUST_PICKLED_FILES=1` |
| `calms21_npy` | CalMS21 `.npy` behavior annotations, which need `MOSAIC_TRUST_PICKLED_FILES=1`. It also reads a `.json` that a dataset declared under this name before `calms21_json` existed |
| `calms21_json` | CalMS21 `.json` behavior annotations, which load without the flag. Declare a `.json` source with this format, as the tracks source over the same files |
| `lmt_sqlite` | [Live Mouse Tracker](../tracking/import.md#live-mouse-tracker-databases) events (kind `lmt_events`) and animals (kind `id_tags`) |
| `sleap_slp_events` | The behavior bouts of a [SLEAP labels file](#sleap-labels-files) (`.slp`) or package (`.pkg.slp`), read through `sleap-io` |

A pickle or a CalMS21 `.npy` can run code when it loads, so mosaic refuses one unless
you set `MOSAIC_TRUST_PICKLED_FILES=1` for files you trust. A refused file fails the
whole conversion and the message names it. The safe forms are the BORIS aggregated
CSV/TSV export and the original CalMS21 `.json`, which load without the flag. See
[files mosaic will not unpickle](../tracking/import.md#files-mosaic-will-not-unpickle).

`boris_aggregated_csv`, `boris_pandas_pickle`, `calms21_npy`, `calms21_json` and
`sleap_slp_events` produce the `behavior` label kind. `predictions_table` reads a
model's or a second annotator's per-frame predictions into the `predictions` kind
instead: see
[score predictions made outside mosaic](classifier-score-and-evaluate.md#score-predictions-made-outside-mosaic).
If your annotation tool is not here, write a converter for it: see
[converters for your own format](#converters-for-your-own-format).

A CalMS21 file names its classes in each sequence's `metadata.vocab`. The Task 1 and
Task 2 sequences convert into the `behavior` kind, with the ids `attack` 0,
`investigation` 1, `mount` 2 and `other_interaction` 3. A Task 3 sequence labels one
behavior beside `other`, so it converts into the kind that its behavior names, such as
`approach`, with `other` 0 and the behavior 1. Convert each kind with its own
`--kind`, and read it with a labels source of that kind. A kind that no sequence of the
selected files belongs to is refused while it holds no labels, and so is a sequence
whose vocabulary is neither of the two.

`lmt_sqlite` reads the same Live Mouse Tracker `.sqlite` that the track converter of
that name reads, and the kind you convert picks what it reads. The
[import guide](../tracking/import.md#live-mouse-tracker-databases) has the commands,
the rebuild of a database's events and the tags of a recording.

`--kind lmt_events` reads the file's events, one segment per event, into one
dataset-wide vocabulary of the stored event names, so every file of a variant gives the
same name the same label id. A name with a comma is written without it in `label_names`.
An event name the converter does not know refuses the whole conversion: name it in
`extra_event_names` to label it, or in `skip_event_names` to leave it out.
`quality_events` (by default `Flickering`, `Detection` and `Undetected`) marks the names
that record the quality of the tracking instead of a behavior, and `label-statistics`
ignores their frames unless its states name them. Each event is placed by its time on
the frames of the tracks variant named by `tracks_run_id`, and an event whose time holds
no tracks frame is left out and listed in the file's `dropped_event_ids`. The file is in
the `segments_v1` format: segments alone, with no label per frame, because events
overlap and involve up to four animals. `label-statistics` reads it. Every reader that
goes frame by frame refuses it and names the file.

## Converters for your own format

A label converter subclasses `LabelConverter`. It declares the raw format it
reads (`src_format`), the label kind it produces (`label_kind`) and a `version`,
and implements `convert`.

**An installed package** is found by every process that has the package: the
command line, a queue's workers and mosaic-api. Declare the converter in the
package's `pyproject.toml`:

```toml
[project.entry-points."mosaic.label_converters"]
"acme__ethovision_csv.behavior" = "acme_labels.converters:EthovisionConverter"
```

The entry point's name is the `src_format` and the `label_kind` joined by a dot.
**Write it in quotes.** TOML reads an unquoted dot as a nested table, so
`acme__ethovision_csv.behavior = ...` declares no entry point of that name. The
format is a namespace and a name joined by two underscores, under the rule of
[installed track converters](../tracking/write-a-converter.md#shipping-it). The
label kind is lowercase letters, digits and underscores. A format can feed two
kinds, with one entry point each, and every class of one format names a sequence
from a file's stem by the same rule.

mosaic refuses an entry point rather than guess, and the built-ins keep working.
It refuses one whose name has no label kind, breaks the namespace rule, repeats
another entry point's name or is a built-in's pair. It refuses one whose class is
not a `LabelConverter`, whose `src_format` and `label_kind` differ from the
name, whose `version` is not digits separated by dots or which fails to load. It
also refuses a second class of one format that names sequences by another rule,
or that answers undeclared kinds (`data_named_kinds`) as the first does. The
entry points are decided in the order of their names. Asking for a refused
format raises an error that names the entry point and its package.

The labels index records the package and its version in the
`converter_distribution` column of each file it converted. That record is not
part of the variant's identifier. Raise the class's `version` when its output
changes.

**A notebook** is the Python-only route. Register the class with
`@register_label_converter` before the first call that names the format. A fresh
`mosaic` process never runs the cell, so the command line refuses the format by
name.

## SLEAP labels files

`sleap_slp_events` reads the bouts that a SLEAP labels file or package of one video
holds as events: a behavior, the track that acts, the track acted on (none for a
self-directed bout) and a first and last frame, both inclusive. It needs the
`sleap-io` extra, and the
[`sleap_slp` track converter](../tracking/import.md#sleap-labels-files) reads the
same file, so a track has the same `id` in both. Index the files as a labels source
with `--patterns '*.slp'`.

A package (`.pkg.slp`) is read as the `.slp` it packages, and `x.pkg.slp` is the
sequence `x`. A source that holds `x.slp` beside `x.pkg.slp` scans both, and
`convert-labels` refuses their shared entry and names both files.
`--exclude-patterns '*.pkg.slp'` keeps the plain files. A file of several videos is
refused.

```bash
mosaic convert-labels -m dataset.yaml --kind behavior --source-format sleap_slp_events \
    --params '{"classes": ["approach", "attack"], "directed": "pair",
               "scored_key": "behaviors_labeled"}'
```

| Parameter | Does |
| --- | --- |
| `classes` | The behaviors, which take the ids 1 to K in this order, and 0 is `none`. A plain name is the event type of that name. `{"name": "sniffall", "members": ["sniff", "sniffface"]}` is a union that any member's bout covers. A union may set `"absent": "allow"` for the files that lack some of its members ([below](#absent-members)). At least one |
| `directed` | `"pair"` labels each directed pair of tracks, `(agent, target)`, and `"self"` each track alone. `"both"` puts both kinds of row in one file, and only `layout: "multi_label"` takes it. A bout of a listed type on a kind of row that `directed` leaves out refuses the conversion |
| `layout` | `"classes"` (the default) writes one class per frame of each labeled row. `"multi_label"` writes a [`multi_label_v1` file](#behaviors-that-overlap) of bouts and scored ranges |
| `scored_key` | The provenance key that lists the scored triplets. Unset scores every class on every row of every track |
| `events_key` | The provenance key that lists the bouts, read in place of the file's events. Unset reads the file's events |
| `missing_events` | With `events_key` set: `"refuse"` (the default) fails on a file whose provenance lacks the key, and `"events"` reads that file's bouts from its own events. Setting it without `events_key` is refused |
| `overlap` | `"refuse"` (the default) fails where two classes cover one row on one frame and names the frames. `"priority"` keeps the class listed first. Leave it at `"refuse"` under `layout: "multi_label"`, where classes may overlap |

A file may annotate only some of its animals and behaviors. The key that `scored_key`
names holds the `agent,target,action` triplets that were annotated, as a list or as the
text of a JSON or Python list, such as `['mouse1,mouse2,approach', 'mouse1,self,rear']`.
A self-directed action has the target `self`.

- **Scored.** A frame of a scored triplet that no bout covers is a negative: class 0,
  written as an event. A row is labeled when every class is scored on it, and a union
  is scored when any of its members is.
- **Unscored.** An unlisted triplet is unknown for the whole file. Its row has no
  event, so it takes the file's `background_id` of `-1`, **unlabeled**: templates leave
  it out and scoring drops it, whatever bouts the file holds on it. A frame past the
  file's last labeled frame is unlabeled too.
- **No scored triplet.** An empty list gives a file with no labeled row.
- **Refused.** A `scored_key` the provenance lacks, a value that is no list of triplets,
  a triplet that names a track the file lacks (`self` is allowed only as the target),
  and a bout of a listed type that names no track, starts before frame 0, ends before it
  starts or is directed the other way than `directed`. Every bout of a listed type is
  checked, on a row that the file scores or not. A class counts as scored in a file when
  any member is scored on any row, or on every row without `scored_key`. Every member of
  a scored class must be an event type of the file, so a misspelled member of a union is
  refused where a sibling is scored, and the message names the class and the member. A
  scored type with no bout is an event type of the file and passes. `"absent": "allow"`
  relaxes this for one class ([absent members](#absent-members)).
- **Not scored anywhere.** A class that the file scores on no row converts with no
  labeled row, so one head converts every video of a dataset.

### Absent members

Recordings that each annotate a different subset of related behaviors list only their
own subset among the file's event types. One union over all of them would be refused
on each file that lacks a member. Set `"absent": "allow"` on the class to convert them
with one shared recipe:

```json
{"name": "sniffall", "members": ["sniff", "sniffbody", "sniffface"], "absent": "allow"}
```

On a file whose event types lack `sniffbody`, the member has no bouts. The class is
otherwise unchanged: a row is scored when any member is scored on it, and a bout of any
present member covers its frames. The file's event types stay the vocabulary, with
`events_key` as with the file's events.

A scored class of which the file holds **no** member is still refused, with the
members named. That is the misspelled union that `"refuse"` catches, so a typo in every
member does not turn the class into all negatives. A class that the file scores on no
row converts as before, whatever it lists. The default, `"refuse"`, and a plain name
are unchanged, and a recipe that never sets `absent` keeps its identity.

### Bouts from the provenance

A file may keep a second set of bouts in its provenance, such as the bouts as first
annotated beside the corrected ones that it holds as events. `events_key` names that
key, and the conversion reads those bouts in place of the file's events. The value is a
list, or the text of a JSON or Python list, of rows `[agent, target, action,
start_frame, stop_frame]`, such as `['mouse1', 'mouse2', 'sniff', 3, 958]`. The agent
and the target are track names of the file, the target is `self` for a self-directed
bout, and the action is an event type of the file. The stop frame is **exclusive**: the
bout covers `start_frame` to `stop_frame - 1`, where the file's own events end on an
inclusive frame.

Every other parameter applies to these bouts as to the events: `classes` and their
unions, `directed`, `scored_key`, `overlap`, and the refusals above, with the file and
the key named in the message. The event types of the file stay the vocabulary, so a
class lists the file's event types, not the actions that its rows happen to hold, and a
scored class with no row under the key is all negative. The conversion refuses a missing
key, a value that is no list of rows of 5 items, a row whose agent or target names no
track of the file (`self` only as the target) or one track as both, an action that is no
event type of the file, a frame that is not an integer, and a row that stops at or before
its start.

A conversion runs over every file of the format, and a release may carry the original
bouts only on the files whose bouts were corrected. Set `"missing_events": "events"` to
read a file that lacks the key from its own events, which are then its original bouts.
Only an absent key falls back: a key that is present and malformed is refused, so a
broken list is not hidden by the fallback.

Each row of a pair feature then takes the class of its own direction, so
`mouse1`'s approach to `mouse2` labels the rows focal on `mouse1` and leaves the rows
focal on `mouse2` unlabeled where the file does not score that direction.

## Behaviors that overlap

A `classes` file stores one class per frame of each row. It cannot say that `mouse1`
sniffs `mouse2` while rearing, or record behaviors annotated on different pairs of
animals. `layout: "multi_label"` writes a `multi_label_v1` file, which stores what the
annotator recorded:

- **Bouts**: a behavior of one acting track on one target over a range of frames. Bouts
  may overlap, within a behavior and across behaviors.
- **Scored ranges**: the frames on which the annotator decided, for one
  `(individual, target, behavior)`, whether the behavior happened. A track of `-1` is
  the scene as the actor, and self or the scene as the target. A target of `-1` in a
  bout or a scored range matches every target of its individual. A row of one track,
  `(mouse, -1)`, takes the bouts and scored ranges of every target of the mouse.

```bash
mosaic convert-labels -m dataset.yaml --kind behavior --source-format sleap_slp_events \
    --params '{"classes": ["sniff", "rear"], "directed": "both", "layout": "multi_label",
               "scored_key": "behaviors_labeled"}'
```

Each row and behavior takes one of three values, the **scoring rule**:

| Value | When |
| --- | --- |
| `1` | A bout of the behavior covers the frame on that row |
| `0` | Only a scored range of the behavior covers the frame on that row |
| `-1` | No scored range covers it: the row is **unlabeled** for that behavior |

The converter scores each `(individual, target, behavior)` separately. One row can be
labeled for `sniff` and unlabeled for `rear`. A frame outside every scored range of a
behavior is not a negative for it. The file stores intervals, and its size is
independent of the number of frames.

Under `layout: "multi_label"` the converter reads the parameters above this way:

- Each class is a behavior, with the id it has in `classes`. The file omits `none`.
- A `scored_key` triplet scores each class listing its action on that row, from frame 0
  to the file's last frame. Other classes need not be scored on it. Without
  `scored_key`, every class is scored on every row.
- A bout is kept on the rows where its class is scored. `directed: "both"` gives pair
  rows and self rows, `(mouse, -1)`, in one file.

A reader refuses a file that breaks a rule of the format and names the file and the
first row. For example, a bout needs a scored range of its exact triple: a range of
`(mouse1, -1, rear)` does not cover the pair bout `(mouse1, mouse2, rear)`.

A file of this format is read one behavior at a time, through `behavior` on a labels
source: see
[Select one behavior of a multi-label file](classifier-score-and-evaluate.md#select-one-behavior-of-a-multi-label-file).
A reader of frames without `behavior` refuses the file and names it.

The manifest records one `label_format` per kind, from the kind's last conversion. A
`behavior` kind with a `classes` variant and a `multi_label` variant records the format
of whichever was converted last. Each file is read by the format it records, and its row
of the labels index records the same. Both variants coexist.

## Settings worth knowing

Pass converter parameters as JSON:

```bash
mosaic convert-labels -m dataset.yaml --kind behavior \
    --params '{"fps": 30.0, "subject_id_map": {"resident": 0, "intruder": 1}}'
```

| Parameter | Does |
| --- | --- |
| `fps` | Converts BORIS's second-based start and stop times into frames for an entry that has no tracks. An entry with tracks maps each time to the last frame whose track `time` is at or before it, so the labels follow a table that dropped frames. Convert the tracks first |
| `tracks_run_id` (`--tracks-run-id`) | The tracks variant BORIS's events are placed on. Name the variant the features will read, such as the `resample-tracks` one: the labels are on its frames, and the labels variant names it, so each tracks variant has its own labels. Unset uses the variant the entries the labels name have, and entries on different variants are refused. An entry with no tracks in that variant gets no label file and is reported as a failed entry (`partial`): convert its tracks and run `mosaic convert-labels` again, which writes only the missing files. With `tracks_run_id` unset, so is an entry whose [tracks are all of unknown camera](../../concepts/tracks.md#tracks-of-unknown-camera). A resubmitted pipeline runs the step only when some raw file has no entry whose label file was converted from that file as it is now, and a run then converts every lost entry. A file with another converted entry is not planned unless another file makes the step run, so run `mosaic convert-labels` again for it |
| `subject_id_map` | Maps BORIS subject names onto the `id` values in your tracks. Get this wrong and the labels attach to the wrong animal |
| `background_label` | What an unannotated frame is called. `"none"` by default, and always label id 0 |
| `pair_behaviors` | Behaviors that belong to a pair rather than to one individual. The partner is the one value of the event's BORIS modifiers (a vertical bar separates values) that names another subject of the same observation, and the event is written for both orders, `[s, p]` and `[p, s]`, on each frame. An event with no such value or with more than one, or whose subject or partner is missing from `subject_id_map`, is refused and the message names it |
| `include_point_events` | Whether zero-duration events become single-frame labels |

`subject_id_map` is the one to check first: BORIS records subject names, tracks record
integer ids, and nothing can align them for you.

## Labeled, background and unlabeled frames

Each converted file records its `background_id`: the label a frame with no annotated
event takes. A BORIS file's background is its `background_label`, at id 0. CalMS21 has
no background class, because all four of its classes are behaviors, so its files
record `-1`.

A label of `-1` means **unlabeled**: nobody annotated that row, and it is not any
class. Templates leave unlabeled rows out, and scoring drops and counts them.

Labels attach to rows, not just to frames. A row of a pair feature takes the label of
its own direction, so a CalMS21 label, which describes the resident's behavior toward
the intruder, labels the resident-focal row and leaves the intruder-focal row
unlabeled. An individual label applies to that individual's rows and to the pair rows
focal on it, and a label with no subject applies to every row of the frame.

A table with no `id` or `id1` and `id2` columns, such as the frames of a video, is
aligned by frame alone, and a pair label stored in one direction with its first id the
larger, such as a CalMS21 `[1, 0]` event, would be dropped there as the second direction
of a pair. That read is refused, naming the file and the labels, instead of leaving
their frames unlabeled. Give the table its ids, or store the pair in both directions.

A label file holds one value per frame or per event. A `labels` array of more than one
dimension is refused, naming the file and its shape.

Files converted before mosaic recorded `background_id` still load. A BORIS file takes
its background from the conversion's recorded parameters. Any other such file warns
(`LegacyLabelFileWarning`) and reads unannotated frames as `-1`, or as a class named
`none` if it has one. Convert the labels again to record the background and silence
the warning. The dataset then holds two label variants, so pass `labels_run_id=` to
choose one, or remove the old one. For a recipe, pass
`--labels-run-id behavior=<variant>` to `mosaic pipeline plan`, `submit` and `run`,
or `labels_run_ids` to the MCP tools `plan_recipe` and `submit_pipeline`.

## Check the result

```python
from mosaic.core.helpers import load_labels_auto

labels = load_labels_auto(
    ds.get_root("labels") / "behavior" / "<run_id>" / "day1__trial01.npz"
)
```

Labels are stored per conversion run, in `labels/behavior/<run_id>/<entry>.npz`.
`load_labels_auto` returns one label per frame, with the file's background for a frame
no event covers.

`mosaic inventory` reports label coverage beside everything else. The surest check is
visual: render an overlay and watch whether the labels track the right animal.

## Next

- [Train a behavior classifier](train-a-classifier.md) — the labels' main consumer.
- [Render an annotated video](../media/render-a-video.md) — draw them back onto the
  recording to check they landed on the right animal.
