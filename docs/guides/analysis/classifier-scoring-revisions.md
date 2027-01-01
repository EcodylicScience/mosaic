# Train on a scoring's revisions

A behavior scoring that the platform saved is a revision of the `behavior` label
series, `labels_raw/behavior/<scoring id>/rev<N>/`. A step reads it where it would read
a converted label file, with no `convert-labels` step, when its `labels` value names the
scoring:

```json
{"labels": {"kind": "behavior", "revisions": [{"key": "7"}], "categories": [1, 2]}}
```

- **`key` is the scoring's id.** A reference without `revision` reads the latest
  revision indexed when the run is planned, and a submitted request keeps the revision
  its plan read. A scoring saved afterwards changes neither the run nor its labels.
  `revision` names a number, and `origin_uuid` chooses between two datasets that saved
  revisions under one key. A new request for a later revision recomputes the entries
  with changed events. A fit that read one is fitted again. A request that keeps an
  older revision reads complete over the results of that revision while a newer one
  exists. `mosaic inventory` compares with the latest revision and reports the same run
  as `complete-but-drifted`. A notebook `Pipeline` takes the revision from the
  reference alone and refuses `scoring_revisions` in a step's run arguments. For a
  `revision` that does not exist, its `run`, `status`, `load` and `clean` raise
  `IdentityDeferred`, and nothing is computed or deleted. `evaluate-labels`,
  `extract-labeled-templates` and `fit-label-map` compute each entry from their whole
  scope. Any changed entry runs them again.
- **`categories` lists the interval categories to learn, by the API's ids.** Unset reads
  every interval category. A point category, or an id the ethogram lacks, is refused and
  the message lists the interval ids. Class ids are the category ids, `0` is a scored
  frame without an event, and `-1` is unlabeled.
- **A revision reads per frame, or as multi-label bouts.** Per frame, an individual's
  frame takes the category of the event that covers it, `0` inside the span its
  individual was scored over, and is unlabeled elsewhere. A frame that two categories
  cover is unlabeled unless `remap` sends both to one id. A source that sets `behavior`,
  the name of one interval category, reads a binary problem, as it does for a
  [`multi_label_v1` file](classifier-score-and-evaluate.md#select-one-behavior-of-a-multi-label-file).
  `multi-head-classifier` reads every category as bouts that may overlap. `remap` and
  `mask` act on the category ids.
- **Twelve features read revisions:** `calibrate-probabilities`, `evaluate-labels`,
  `event-response`, `extract-labeled-templates`, `fit-label-map`, `label-statistics`,
  `lightning-action`, `multi-head-classifier`, `overlay`, `probability-ensemble`,
  `sequence-classifier` and `tune-threshold`. The overlay draws a revision's labels as
  ground truth, one class per frame. `xgboost` reads the labels of its
  `extract-labeled-templates` step. `feral` and `label-predictions` refuse `revisions`.
- **A revision labels objects through the links of one tracks variant.** An event names
  an individual of the scoring, and the scoring links it to a tracked object of a
  variant. The step reads the variant its `tracks` input names, or the one its input
  runs read. Where only the `tracks` input holds more than one, name one with
  `--tracks-run-id` or `tracks_run_id`. A plan refuses a step whose input rows lack an
  individual. When `mosaic reconcile` gives the variant another id,
  [save a revision that links the new
  id](../pipelines/keep-organized.md#tracks-of-several-cameras-that-name-none) before
  you apply it.
- **A scoring revision cannot label lined-up rows.** Rows joined from two variants, such
  as those of [`align-views`](features.md#line-up-several-cameras), are refused, and
  `tracks_run_id` does not help there. Read the scoring before the join, with one
  classifier per camera and `align-views` over the classifiers, with `ids="shared"` where
  an id names the same animal in every camera, or use
  [converted labels](import-labels.md).
- **A run reports the labels it leaves out.** Three losses are counted:
  events with an unlinked individual or partner (no object in the variant), events that
  name the same individual as partner, and overlapped frames. Each entry that loses
  any gets a `labels_left_out` event in the run's log with the three counts.
  `mosaic status` prints a line for it, and the status tools list it with
  `entries_labels_left_out`. The entry still runs and the run is not `partial`. A
  source whose events are all unlinked in the variant is refused instead, naming
  `tracks_run_id`. A revision with no events, or with events whose partner is only
  their own individual, passes that check. A run is refused when no entry of its
  scope has a sequence in the revisions, such as a revision with no sequences, and
  `load_values` then reads every frame as unlabeled.

In a notebook, `load_values` reads a revision beside a tracks column or a result, and
`tracks_run_id` names the variant when the sources read more than one:

```python
import warnings

from mosaic.core.pipeline import LabelsLeftOutWarning, load_values
from mosaic.core.pipeline.types import (
    GroundTruthLabelsSource, LabelRevisionRef, ResultColumn,
)

scoring = GroundTruthLabelsSource(revisions=(LabelRevisionRef(key="7"),))
with warnings.catch_warnings():
    warnings.simplefilter("error", LabelsLeftOutWarning)
    frame = load_values(
        ds, [ResultColumn(...), scoring], tracks_run_id="<tracks variant>"
    )
```

Each entry that loses labels issues one `LabelsLeftOutWarning`, naming the entry, the
scoring, the revision and the counts. The filter above turns it into an error. The call
refuses a source whose events are all unlinked in the variant, as a run does.
