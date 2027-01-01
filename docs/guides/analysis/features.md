# Features

Everything mosaic computes is a **feature**: a registered plugin that reads
standardized tracks, or another feature's output, and writes parquet under
`features/<name>/<run_id>/`.

**The library is meant to be extended.** The features that ship with the
distribution are the ones that have been needed so far, not a closed set — they are
plugins registered through a decorator, and yours registers the same way. When the
quantity you want is not here, [write it](write-your-own-feature.md); it will chain,
cache and appear in the reference exactly like the shipped ones.

## Running one

```bash
mosaic run -m dataset.yaml --feature speed-angvel
```

or from Python, which is what a notebook does:

```python
from mosaic.core.dataset import open_dataset
from mosaic.behavior.feature_library import SpeedAngvel
from mosaic.core.scope import Scope

ds = open_dataset("dataset.yaml")
result = ds.run_feature(SpeedAngvel(), scope=Scope(entries=[("", "trial01")]))
```

If you run the exact same call twice, the second call computes nothing: the `run_id` is a hash of the
parameters, inputs and frame range, so identical work is already on disk. That is
also what makes a parameter sweep organize itself — see [Reproducibility, run_id and
caching](../../concepts/reproducibility.md).


## What the library holds

[The features reference](../../reference/features.md) is the complete list with every
parameter, generated from the registry. For some parameters, such as the wavelet
frequencies or the grouping distance, the [help cards](../../reference/help-cards.md) say
how to choose a value for your own data. Grouped by the question they answer:

**Individual.** `speed-angvel` (speed, and angular velocity where the input has an
`ANGLE` column, which a [`derive-columns`](#row-arithmetic) step can write),
`heading` (body orientation from keypoints, under a method you name),
`keypoint-kinematics` (smoothed speed and acceleration of every keypoint, distances
between keypoints, and with `heading` each keypoint's velocity and position in the
animal's own frame), `trajectory-smooth`, `body-scale`, `body-length` (length along a
chain of keypoints, or one a tracker measured), `scale-to-cm`, `scale-to-bl` (lengths in
body lengths, for comparing animals of different sizes), `individual-wavelet` (the log
power of chosen columns at a band of frequencies, or with `method` the MotionMapper
log amplitude), `track-subsample` (`uniform` keeps every animal of a frame at constant
stride; `kmeans` and `clips` pick postural representatives from the keypoints, `kmeans`
animal rows and `clips` runs of consecutive frames of one animal, and refuse a table
without keypoints), `pose-egocentric` (each keypoint in the animal's own
body frame, from a left-right pair or a front-rear pair of keypoints, over 2D and 3D
tracks; see [Posture in the body frame](#posture-in-the-body-frame)), and
`roi-occupancy` (which regions of an arena each position lies in; see
[Time in regions](#time-in-regions)).

`body-length` reports the median over each individual's rows of the length along a
chain of keypoints. `statistic` takes `median`, `mean` or `percentile` (with
`percentile` from 0 to 100), and `per: sequence` pools every row of the entry, so every
individual records the same value. Set `segment_statistic` to apply the statistic to
each segment over the rows where that segment is finite and sum them in chain order,
which keeps a segment's rows when another keypoint is missing. With `dimensions: 3` it
measures a world-frame table (`mosaic_world_v1`) in 3D over `poseX`, `poseY` and
`poseZ`, and with `source: keypoints` it refuses such a table under the default
`dimensions: 2`. `dimensions: 3` and `segment_statistic` need `source: keypoints`.

`movement-smooth` smooths positions with the `movement` library's `rolling` or `savgol`
filter, which round them to float32. `rolling_edges: zero_padded` instead takes the
rolling mean as `np.convolve(x, np.ones(window) / window, mode="same")` of each
individual's series of each coordinate, on the table's frames, in float64. The samples
beyond an end count as 0, so values near an end are pulled toward 0, and a series
shorter than `window` is NaN throughout. A NaN sample makes NaN every output whose
window covers it, so fill gaps first with `movement-filter-interpolate`. It needs
`method: rolling`, `statistic: mean` and an odd `window`, and refuses `min_periods`, an
`fps`, and a `polyorder` or `savgol_mode` off its default, none of which it reads. The
step still needs `movement` installed, though it computes without importing it.

**Whatever came in.** `temporal-stack` (gives a frame its context window, each
individual or pair stacked alone) and the global fitters below key their output the way
their input was keyed. Their level is the level you feed them.

**Pair.** One row per ordered pair per frame: the `pair-*` family — `pair-position`,
`pair-egocentric`, `pair-keypoints` (each partner keypoint's position and velocity in
the focal's body frame, and chosen distances between the two animals' keypoints),
`pair-facing`, `pair-wavelet`, `pair-posedistance-pca`, `pair-interaction-filter` — plus
`orientation-rel` and `approach-avoidance`. For 3D tracks in the world frame,
`pair-world` measures distance, bearing, elevation, relative heading and approach speed
in meters and radians, as float64, and `pair-posedistance-pca` with `dimensions: 3`
measures its keypoint distances in 3D. `visual-network` says which individuals each one can see, by
casting rays from its eyes against every body outline, and writes only the visible
pairs. Set its `include_hidden` before `temporal-stack` or `frame-aggregate`, which
expect every pair in every frame. `pair-position`, `pair-egocentric`,
`approach-avoidance` and `pair-posedistance-pca` drop a frame where either animal has
no row after cleaning. Their `interpolation.keep_untracked_frames` keeps the frames
where one animal is tracked, with a tracked flag per animal. See
[kept frames](../../concepts/features.md#a-pair-row-where-one-animal-is-untracked)
for what a kept frame holds.

**Neighbors and social forces.** `nearest-neighbor` and its `nn-delta-response` /
`nn-delta-bins` chain, and `attention-target`. These describe an individual's
relationship to the others around it, so their rows are keyed per individual, not per
pair. `neighbor-delta-response` writes the same response against every neighbor, one
row per focal and neighbor, and `nn-delta-bins` maps either: where neighbors sit
(`occupancy`), and how the focal turns and speeds against them, within a
`start_time`/`end_time` window. Its `time_shuffle` gives the chance-level map.

`neighbor-delta-response` also reads other position columns (`x_col`, `y_col`) and
takes a vector per focal row as the frame of the offsets in place of the heading:
`reference_cols` (`[vx, vy]`) sets the direction `neighbor_x` runs along, and a row
whose vector is zero or missing is left out. `response_cols` (`[ax, ay]`, the focal's
own row) adds `response_par` and `response_perp`, that vector along and across the
direction, and leaves out a row where either is not finite. `partner_cols` (`[vx, vy]`,
the neighbor's row in the same frame) adds `partner_par`, `partner_perp` and
`partner_norm`, NaN where the neighbor has no value, and under `time_shuffle` it moves
with the neighbor's position. Each list is two distinct columns. `delta_response: false`
skips the windowed delta: no `dx` to `dspeed` column is written, `time` and the speed
column are not read, the window no longer limits the rows, and a non-default
`diff_numframes`, `wrap_angle`, `divide_dangle_by_frames` or `scale_dangle_by_fps` is
refused. `neighbor_columns` lists numeric columns that each pair row carries for both
individuals: `<column>` from the focal's row and `neighbor_<column>` from the neighbor's
row in the same frame, float64 and NaN where the neighbor has no value. A column whose
output name the feature already writes, such as `dist` (`neighbor_dist`), is refused.
Under `time_shuffle` the neighbor's values move with its position, with those of
`partner_cols`.

`neighbor-map` counts the offsets of `neighbor-delta-response` on a square grid around
the focal, `half_width` to each side, in `bins` by `bins` bins. `density` is the
neighbors per focal observation and per squared unit of the offsets, so recordings of
different lengths compare. It rises with the number of neighbors and falls with the
space they have. Animals that ignore each other therefore still fill the map, near zero
only in an arena much larger than the map. The same chain with `time_shuffle` measures
that level: compare groups or arenas of different sizes each with their own shuffled
map. The `occupancy` of `nn-delta-bins` is a share of the binned neighbors, which sums
to 1 whatever the level. To compare recordings whose animals differ in size, run
`body-length` and `scale-to-bl` with `mode: convert` first. They divide by one length
per sequence, and `half_width` is then in body lengths.

**The group as a whole.** `collective-motion-metrics` (polarization and rotation
order parameters, and the discrete states they imply), `local-order-metrics`,
`ffgroups` and `ffgroups-metrics`, `frame-aggregate`, `social-motion-summary`.
Set `hull_perimeter` on `collective-motion-metrics` to add the column `hull_perimeter`,
the perimeter of the convex hull of each frame's (or subgroup's) finite positions. It is
written under every `area_method`, `none` included, and is NaN below three distinct
positions or for collinear points. Unlike `area` and `density`, it does not follow
`min_individuals`: it is written whenever three distinct positions exist. The hull takes
the points in the order of their ids, repeated positions included, so its last digit can
differ from a perimeter computed over the sorted distinct positions, the points `area`
uses.
`frame-aggregate`, `sequence-aggregate` and `individual-aggregate` reduce columns with a
shared set of parameters: to one row per frame, per sequence or per individual. Each of
`columns` is reduced by each of `aggs` into `<column>_<agg>`. An input with an `arena`
column gives one row per arena, and `subgroup_col` splits the rows by a column such as a
tag. Give `subgroup_col` a list of columns to split by every combination of their
values, such as a tag and a phase: the output lists them in the order given, after
`arena`, and a row with a missing value in any of them is dropped. A list of one column
is that column, and a repeated column is refused. Every column in `columns`,
`keep_columns` and `subgroup_col` must be in the input, and a recipe that lacks one is
refused when it is planned. A `keep_columns` or `subgroup_col` entry named like a column
an aggregation writes, such as `x_mean`, is refused. Over pair rows,
`individual-aggregate` reduces every row of a focal `id1` to that individual's row.
`frame-aggregate` and `sequence-aggregate` take `pairs`, which governs `sum`, `count`
and, in `sequence-aggregate`, `duration`: `once` reads one row per pair,
`each_perspective` every ordered pair row. Under `auto`, the default, a recipe's plan
picks `once` when every column, binned columns included, is declared symmetric by its
producer, such as `AB_dist`, and neither `filter_expr` nor `subsets` is set. It picks
every row otherwise. A direct run has no recipe to resolve `auto` and reads every row.
Set `pairs` to `once` there. With `threshold`, each column becomes whether its value
passes `threshold_op` (`>` by default, or `>=`, `<`, `<=`) against it, and a missing
value stays missing, so `mean`, `count` and `duration` leave it out.
`sequence-aggregate` and `individual-aggregate` also take `duration`, the seconds in
which a column has a value, or passes the `threshold` comparison, and `share`, the
fraction of the seconds in which a column holds each of its values, written as
`<column>_share_<value>`. Both weigh a row by its `time`, so a table that dropped frames
is measured in the seconds it covers. For a summary per window, set `bin_s` on
`sequence-aggregate` or `individual-aggregate`: each row goes to the bin `floor(time /
bin_s)`, anchored at time 0 of the recording, and the output has one row per entry or
individual and bin, with `bin_start` and `bin_end` in seconds. A bin that no row starts
in is not written, and `duration` and `share` credit a row that crosses a bin edge to
each bin by the seconds it overlaps. An entry whose `filter_expr` keeps no row still
writes a row for each group of its keys, 0 for `sum`, `count` and `duration`, and NaN
for every other aggregation, in all three aggregates, so every entry of a run has the
same columns. The groups are the entry in `sequence-aggregate`, each individual in
`individual-aggregate`, and each frame that had rows before the filter in
`frame-aggregate`. A group that the filter empties while other groups of the entry keep
rows has no row. With `bin_s`, a `sequence-aggregate` or `individual-aggregate` entry
that the filters empty writes the blank row of each group in each bin that a row of the
group starts in before the filters, so a step that joins the output by its bins finds a
row in each of them.

`first_pass`, which needs `threshold`, writes `<column>_first_pass`: the smallest value
of `order_col` among the rows that pass the comparison, and NaN for a group where no row
passes. `order_col` is `time` by default, so the result is the time a value first passes
the threshold. Set it to another numeric column, such as a stimulus time or a lag, to
order the rows by that column, and only with `first_pass` in `aggs`. A row where
`order_col` is missing is skipped, and every row is read under any `pairs` rule.

`subsets` maps names to filters in the syntax of `filter_expr`, each applied after it,
and reduces the rows each filter keeps, so several windows or conditions come from one
step. Subsets may overlap, so a row that two keep counts in both. The output has a text
column `subset`, after the subgroup columns, holding the name, and `duration` and
`share` weigh a row by the seconds from before the filters. A subset that keeps no row
of an entry has a blank row, for each group of the entry, so every entry has a row for
each subset. `subset` may not be a kept or subgroup column, and an input that has a
`subset` column is refused.

`value_bins` splits the rows by the values of numeric columns. Each entry names a
`column` and its `edges`: a list of at least two finite numbers that strictly increase,
or `{"linspace": [start, stop, num]}` or `{"arange": [start, stop, step]}`, read as
numpy's `linspace` and `arange`, with at most 10000 edges listed or generated, where a
number may be the text `pi` or `-pi`. So `{"linspace": ["-pi", "pi", 20]}` is
`np.linspace(-np.pi, np.pi, 20)`. A row goes to the bin `searchsorted(edges, x,
side="right") - 1`. With `closed_last`, true by default, a value on the last edge is in
the last bin, as in `numpy.histogram`, and with `closed_last: false` the last bin is
half open, as in `numpy.digitize`. A row whose value is missing, or below the first edge
or above the last, is in no bin and is dropped, and with several columns a row needs a
bin in each. The output has a nullable integer column `<column>_bin`, the 0-based bin,
for each entry, after `subset` and before `bin_start`. The binned column may also be in
`columns`, and `duration` and `share` weigh a row by the seconds from before the bins
drop rows. A bin that no row falls in has no row, unless `dense` is true: then every bin
is written for each combination of the other keys that has a row, with `0` for `sum`,
`count` and `duration` and NaN for the other aggregations, and `sequence-aggregate`
writes the full grid of bins for an entry that has no row in any. `<column>_bin` may not
be a kept or subgroup column, a kept column may not differ between the bins of a group
under `dense`, and `dense` needs `value_bins`.

`circmean` and `circstd` reduce a column of angles in radians: `circmean` writes
`<column>_circmean`, the mean direction in `[-pi, pi)` (`scipy.stats.circmean` with
`high=pi` and `low=-pi`), and `circstd` writes `<column>_circstd`, the circular standard
deviation (`scipy.stats.circstd`). Each reads the group's non-null values in the order
of the input rows, so the last bit of a result depends on that order, and gives NaN for
a group with none. Both read every row under any `pairs` rule, and are refused with
`threshold` and with `transform: "abs"`. A column in degrees goes through
`derive-columns` first, for example `deg2rad(angle_deg)`. Each makes one SciPy call per
group. Both run much slower than `mean` over many small groups, such as a frame
aggregate of a long recording.

`quantile` writes one column for each of `quantiles`, each a number from 0 to 1, named
`<column>_quantile_<text>`, where the text is the quantile as a percent without trailing
zeros and with the point written `_`: 0.95 gives `95`, 0.995 gives `99_5` and 0.5 gives
`50`. The value is `numpy.quantile(values, q, method=quantile_method)` over the group's
non-null values, with `quantile_method` one of numpy's method names (`linear` by
default), and NaN for a group with none. `hazen` is the method of Octave's `prctile`. It
reads every row under any `pairs` rule. Each of `quantile` and `quantiles` needs the
other, `quantile_method` other than `linear` needs `quantile`, and two quantiles that
give one text are refused.

**Tags.** `sequence-tag-columns` attaches a sequence's tags to each row of its input,
the same value on every row of the sequence, whatever the row's id. It reads any input:
tracks with or without tracklets, or the table of another step, such as a
`sequence-aggregate` summary (one row per sequence) or a pair table. It copies the
input's key columns where the input has them (`frame`, `time`, `group`, `sequence`,
`id`, `id1`, `id2`, `perspective`, `arena`, `bin_start`, `bin_end`). A tagged summary
joins back to the summary it came from. `fields` names the tags to attach, each one a
tag of the dataset's [sequence tags](../../dataset.md#sequence-tags), and
`field_renames` maps a tag's name to the column that carries it. A column takes its
tag's type: a `label` is a boolean that is false where unassigned, and any other
unassigned value, like every value of a sequence the tag table lacks, is null. A plan
refuses a field that is not a tag of the table, a column named like one the step writes
(`group`, `sequence`, `id`, `frame`, `time`) or like a key column that its input always
has, including by a rename, and two fields that would write one column. It cautions
where a declared input may have the key column, and the run then fails each entry whose
input has it. Rename such a field in `field_renames`. The step writes only the input's
keys and the tags. A later step that also needs positions takes `tracks` first and the
tag step second:

```json
{"id": "sex", "type": "feature", "feature": "sequence-tag-columns",
 "inputs": ["tracks"], "params": {"fields": ["sex"]}},
{"id": "motion", "type": "feature", "feature": "collective-motion-metrics",
 "inputs": ["tracks", {"step": "sex"}], "params": {"subgroup_col": "sex"}}
```

The motion metrics are then computed per frame for each value of `sex`.

Editing a tag recomputes the entries whose values of the named tags changed, and the
steps that read them. The step's run id stays, and every other entry and step keeps its
run. Changing the type of a named tag gives the step a new run id. Importing the same
values again leaves every entry as it is.

**Responses to events.** `event-response` measures a value, by default the speed of
`speed-angvel`, around each onset, one row per individual and event: the baseline mean
over `baseline_s` before it, the minimum and mean over `response_s` after it, and the
latency from the onset to the first value at or above `recover_fraction` times its
baseline after the response window's minimum (NaN, with `recovered` false, when it does
not; `recovered` is null when the baseline or the response has no value).
`recovery_time_s` is the survival time that goes with `recovered`: the latency when it
recovered, the time observed without recovering when not. A single low sample sets the
minimum, so filter a noisy value first: `speed-angvel` writes `speed_smooth` when
`smooth_window` is set (use it as `value_column`), and `trajectory-smooth` smooths the
positions before `speed-angvel`. `event` counts an individual's own onsets under
`onset_column` and `labels`; `onset_time` joins one stimulus across individuals. Give
the onsets as `onset_times`, as the rising edge of `onset_column` (`onset_value` names
the active value of a text column, such as `Y` for Tracktor's `stimuli`), or as the runs
of `onset_classes` in a `labels` kind. The windows and the latency follow the `time`
column in seconds, so a table that dropped frames is measured the same way.
`individual-aggregate` then summarizes the rows.

**Correlation between two individuals.** `pair-series-correlation` correlates one column
between the two individuals of each pair over the frames on which both have a value, and
writes two rows per pair, one from each individual's side. Only individuals of one arena
form a pair. It correlates `ANGLE` unless `value_column` names another column, and a
tracks table carries no `ANGLE`, so run `heading` first. `method` is `pearson` for the
column as written, or `circular` for the Fisher-Lee correlation of two angles in
radians, which does not depend on where the angles wrap. `n_samples` counts the shared
frames. A pair with fewer than `min_samples` frames, or a series that does not vary, has
a NaN correlation. Set `max_lag_s` to search the lags within that many seconds for the
largest correlation: `peak_correlation` is its value and `peak_lag_s` its lag, positive
when the second individual (`id2`) follows the first and negative on the other row of
the pair. A lag is a whole number of frame steps, and a table whose time steps are
uneven logs a warning that names `resample-tracks`. `sequence-aggregate` then summarizes
a sequence:

```json
{"id": "heading", "type": "feature", "feature": "heading", "inputs": ["tracks"]},
{"id": "correlation", "type": "feature", "feature": "pair-series-correlation",
 "inputs": [{"step": "heading"}],
 "params": {"method": "circular", "max_lag_s": 2.0}},
{"id": "by_sequence", "type": "feature", "feature": "sequence-aggregate",
 "inputs": [{"step": "correlation"}],
 "params": {"columns": ["correlation"], "aggs": ["mean"]}}
```

**A label sequence as a fingerprint.** `label-statistics` reduces labels to one row per
individual: how much of the time each state occupies, how often it starts, how long its
bouts last and what tends to follow it. It reads ground-truth labels or a categorical
column such as AR-HMM's `syllable`, so the same row compares annotated and discovered
behavior. A table of pair rows without an `id`, such as a clustering of pair features,
gives one row per `id1`, `id2` and `perspective`, each a series of its own. Ground truth
over pairs takes scene-level labels: a file with a segment or an event that names an
individual is refused. A group-level table without an `id` or pair columns, such as
`collective-motion-metrics` writes, gives one row per entry; set `subgroup_col` to split
it by a column such as `event`.

`states` names the states to report, and with them the columns. Unset over ground truth,
they are the label file's `label_names`. Unset over a column, the step collects the
column's values from every entry in scope, less those in `ignore`, and every entry gets
the same columns. More than 1,000 distinct values, a fractional value and a scope without
a value are refused. A step that collects behaves as follows:

- Its run depends on its scope. A run over other entries has another run id, so an added
  sequence computes the step again for every entry.
- It reads every entry before it writes any. One entry that cannot be read fails the run,
  not that entry.
- A pipeline step whose input lacks an entry of the scope is refused unless partial
  input is allowed (`--allow-partial`). A direct run (`run_feature`, `mosaic run`)
  collects over the entries its input has, without a warning.
- Two runs over different entries can differ in columns. Name `states` where summaries of
  several runs are compared, such as a fit and its later application to new sequences.
- When `labels` names another feature's run and that run is computed again under the same
  run id, the saved states and the rows stay as they were, and the step is not marked as
  drifted. A new value is refused when an entry is next computed. Refit to collect again:
  `refit=True` in Python, `--refit` on `mosaic run`, or `--refit STEP` on the `mosaic
  pipeline` commands. `overwrite` reuses the saved states, and so refuses the new value
  too. A column of the step's own input has no such gap.

With `k` states the transition probabilities are `k (k - 1)` columns, 9,900 for 100
clusters. Set `transitions` to false for a clustering with many classes;
`transition_entropy` is still written.

**Models fitted over a collection.** t-SNE, k-means, Ward, AR-HMM, keypoint-MoSeq,
VAME and the supervised classifiers. See [Find behaviors without
labels](discover-behaviors.md), [Train a behavior classifier](train-a-classifier.md)
and [Identify individuals by appearance](identify-individuals.md); each feature is
listed with its parameters under *Global* in the
[features reference](../../reference/features.md).

**Image and video artifacts.** `egocentric-crop` and `interaction-crop-pipeline` cut
animal-centered clips; `overlay` renders an annotated video. See
[Render an annotated video](../media/render-a-video.md).

## Row arithmetic

`derive-columns` appends columns computed from the arithmetic of other columns, so a
unit change or a threshold does not need code. Its `columns` param is a list of
entries, each a `name` and an `expr`, computed in order:

```python
from mosaic.behavior.feature_library import DeriveColumns

ds.run_feature(
    DeriveColumns(
        params={
            "columns": [
                {"name": "speed_m", "expr": "speed * 30 / 100"},
                {"name": "fast", "expr": "speed_m > 0.5"},
            ]
        }
    )
)
```

An expression reads whole columns with numpy arithmetic: `+ - * / // % **`, the
comparisons, `&`, `|` and `~` on booleans, `x if c else y`, and the functions `abs`,
`sqrt`, `exp`, `log`, `floor`, `ceil`, `sin`, `cos`, `deg2rad`, `rad2deg`, `arccos`,
`arctan2`, `minimum`, `maximum`, `isnull`, `notnull` and `fillna`, with the constants
`pi`, `nan` and `inf`. A number in an expression is a float, and operators of equal
precedence run left to right. A missing value propagates through arithmetic. An
ordering or equality comparison with one is false and `!=` is true, so write
`nan if isnull(x) else ...` when a missing position should stay missing.

The output holds the input's rows in their order and every input column, then each new
column in list order, as `float64`, `int64` or `bool`. A later entry may read an earlier
one, and an expression that reads a later entry's column is refused when the step is
declared. A name that the input already has, a metadata column's name (group, sequence,
frame, time, id, id1, id2, perspective, arena), `pi`, `nan`, `inf` and a name listed
twice are refused. An expression that reads a column the input lacks fails the entry,
naming the expression and the column.

## Recording coverage

`track-coverage` summarizes, for each recording, how much of its length holds animals.
A rule names columns and a mode: a row passes when every column (`all`) or at least one
column (`any`) is finite. The default rule is `xy`, over `X` and `Y` with mode `all`:

```python
from mosaic.behavior.feature_library import TrackCoverage

ds.run_feature(
    TrackCoverage(
        params={
            "rules": [
                {"name": "xy", "columns": ["X", "Y"], "mode": "all"},
                {"name": "pose", "columns": ["poseX0", "poseY0"], "mode": "any"},
            ],
            "gap_quantiles": [0.95, 0.99],
            "gap_thresholds": [20],
        }
    )
)
```

The output has one row per recording, and per arena when the input has an `arena`
column, and a row with a null arena in such an input is refused. The span is every frame
from the first to the last of the table, so a frame without a row finds no animal
present. `n_ids` is the number of distinct ids,
`n_frames` the length of the span and `n_frames_with_rows` the frames that have a row.
Each rule writes, prefixed with its name, `frames_all` (frames where every id passes),
`frames_none` (frames where no id passes), and the gaps, the runs of consecutive frames
where no id passes: `n_gaps`, `gap_mean` (NaN without gaps), `gap_max` (0 without
gaps), `gap_quantile_<text>` for each of `gap_quantiles` (named as the aggregates'
quantiles are, and NaN without gaps) and `gaps_over_<t>` for each of `gap_thresholds`,
the gaps strictly longer than `t` frames. With a `time` column it also writes
`time_step_median` and `time_step_max`, the differences of each frame's first time
between consecutive frames that have rows, NaN with fewer than two such frames.
`quantile_method` is numpy's, `linear` by default, and needs `gap_quantiles`.

A row without an id belongs to no id, and two rows of one id in a frame count once.
Because it counts frames where every id passes, the rule reads ids that name one animal
over time. For a percentage, follow it with `derive-columns`, for example
`xy_frames_none / n_frames * 100`. The feature reads finiteness alone, so it runs over a
table in any track space.

## Posture in the body frame

`pose-egocentric` writes `ego_x{k}` and `ego_y{k}` for each keypoint `k`, and over 3D
tracks `ego_z{k}`, in a frame that follows the animal. Feed them to the template chain
and `global-kmeans` to cluster posture, as `pair-posedistance-pca` does for a pair. The
declared space of the tracks chooses the frame:

- A pixel or centimeter table (`image_px`, `plane_cm`) runs the image-plane frame in the
  stored coordinates, `x` right and `y` down. With `heading` (front, rear), forward is
  `front - rear` and `ego_y` points to the side that is up on screen when the body faces
  screen right. With `lateral` (left, right), that side is `left - right` and forward is
  a quarter turn from it. There is no `ego_z`.
- A world-frame table (`mosaic_world_v1`) runs the 3D frame: +Z stays world up, and the
  frame turns with the body about the vertical axis only.

In a view from above that is not mirrored, `ego_y` is the subject's left in both frames.
In a mirrored view, such as a camera below the arena or a flipped image, `heading`'s
`ego_y` is the subject's right and `lateral`'s forward points backward. Compare
recordings of one view with each other, and do not mix opposite views.

`context: true` adds `body_yaw`, `origin_x`, `origin_y` and, over 3D tracks, `origin_z`.
`body_yaw` turns from stored `+x` toward stored `+y`: counterclockwise seen from above
over 3D tracks, clockwise on screen over 2D tracks, which is the sign of `heading`'s
angle for the same front and rear keypoints. `context` stays off by default in both
modes, so a model fitted on every numeric column does not read it.

The step refuses an entry, with a message that names the remedy, when the table's
columns disagree with its declared space (a pixel table carrying `poseZ*`, or a world
table without them), when its inputs declare more than one space, and when a 2D table's
space is unknown. A 3D table of unknown space runs the 3D frame. These refusals come when
the step runs, not when it is planned, because the table's columns are read then. When
worker processes are asked for, the step runs in threads.

## Features and track spaces

A feature declares the spaces it computes in. Tracks are in pixels, centimeters or, for
3D data, world meters (see [what a tracker
reports](../../concepts/tracks.md#spatial-columns-are-in-one-of-three-spaces)). Most
features that read `X` and `Y` are planar and refuse a world-frame table, except
`body-length` with `dimensions: 3`; `pair-world` refuses a planar one, and
`pose-egocentric` runs the body frame of the table's space. The refusal is `schema_family_mismatch`. It comes before anything runs, from a run
and from a recipe when it is planned or, for tracks the recipe itself writes, when the
step starts. Features whose computation does not depend on the space
(`keypoint-kinematics` measures in the table's own units, meters on a world table) and
features that read no spatial column (the aggregates) accept every space, as do
`derive-columns`, which computes in the units of its table, and `track-coverage`, which
reads finiteness alone. `pair-posedistance-pca` accepts every space too, and its
`dimensions` param decides: at `dimensions: 2` a world-frame table fails when the step
runs, not when it is planned, and the message names `dimensions: 3`. The steps that read
only the results of earlier steps (`global-kmeans`, `global-tsne`, `arhmm` and
`xgboost`, for example) and the two wavelets accept every space as well. `feral`,
`hidra`, `vame`, `kpms` and the identity models stay planar.

**A feature that changes the unit says so.** `scale-to-cm` with `mode="convert"` returns
a table in centimeters, and `scale-to-bl` with `mode="convert"` one in body lengths
(`body_lengths`, a space of its own, not the `body-length` feature). Each run records the
space of its output in `params.json` as `_output_track_space`, and a feature that reads
the table is checked against that space, from a run and, for a stored parent, from a
recipe's plan. A feature that declares only `image_px` refuses the centimeter table, and
a planar feature, which computes in `image_px` and `plane_cm`, accepts it. A planar
feature refuses the body-length table by name. Only a feature that declares `body_lengths`
or every space accepts it. A run stored before the record keeps the space of its input,
and running the conversion again records it. The record moves no run id.

## Chaining

A feature reads tracks by default, or another feature's output when you pass the
`Result` its run returned:

```python
from mosaic.behavior.feature_library import TrajectorySmooth
from mosaic.core.pipeline.types import Inputs

smoothed = ds.run_feature(TrajectorySmooth())
ds.run_feature(SpeedAngvel(inputs=Inputs((smoothed,))))
```

A hand-written `Result` names the upstream's storage directory under `features/`,
`<slug>__from__<inputs>` for a feature that reads inputs, such as
`Result(feature="trajectory-smooth__from__tracks")`. A bare slug names no stored run
and is refused with `UnrunFeatureInput`.

The upstream identity enters the downstream `run_id`, so a result computed from
smoothed tracks can never be mistaken for the same feature computed from raw ones.

For chains of more than two steps, and for chains that also contain tracking or media
work, use a pipeline: [Chain steps into a recipe](../pipelines/chain-steps.md).

## Read selected per-frame columns

Use `plan_values` to see which entries have every requested column source.
For example, given the `speed_run` returned by a speed feature, read its
`speed` beside each animal's coordinates:

```python
from mosaic.core.pipeline import plan_values
from mosaic.core.pipeline.types import ResultColumn, TracksColumn

sources = [
    TracksColumn(column="X"),
    TracksColumn(column="Y"),
    ResultColumn(column="speed").from_result(speed_run),
]
plan = plan_values(ds, sources)
print(plan.missing)
for entry in plan.iter_values():
    print(entry.head())
```

Planning reads indexes and Parquet footers. The plan records each entry's paths and
output schema. Iteration reads the current values at those paths, joins the rows on
their shared keys, and yields one table per entry with matching rows. Duplicate join
keys on both sides can raise `ValuesPlanRefused` during iteration. A tracks table that
is [not stored](../tracking/import.md#convert-without-storing-the-tables) is converted
during iteration. A failed read raises `SourceReadFailed` there. It is not a
`ValuesPlanRefused`. Use `iter_values(ds, sources)` for a single pass or `load_values`
to collect filtered rows and labels in a notebook.

### Choose the rows and add tags

`load_values` returns one table. By default it keeps the rows that every source has.
With `keep="first"` it keeps every row of the first tracks or result source, and a value
that another source lacks is null:

```python
from mosaic.core.pipeline import load_values

frame = load_values(ds, sources, tags=["treatment"], keep="first")
```

When a join leaves rows out, the call issues one `RowsUnmatchedWarning`, which names
the source, the number of rows and the number of entries. The counts are taken before
the frame, time and pair filters. An entry that a source lacks, or has no row for, is
left out with either value of `keep`. With `keep="first"`, a later source
that has several rows for one value of the keys it shares with the sources before it,
such as the tracks after a table with one row per frame, is refused.

`tags` adds [sequence tags](../../dataset.md#sequence-tags) as columns, with the
sequence's value on every row and the types that `sequence-tag-columns` writes.
`tag_revision=` reads an earlier revision of the tags. An individual tag, an unknown tag
and a tag named like another column are refused.

## Summaries across entries

To compare groups of recordings or individuals, such as strains or sexes, reduce each
recording or individual to one row and then summarize the rows by group. A feature run
summarizes by its rows, so a run of one row per frame is not a candidate.

**Keep the labels.** `frame-aggregate`, `sequence-aggregate` and `individual-aggregate`
write only their reduction keys and their aggregates. `keep_columns` carries columns of
the input to each output row, after the reduction keys, so a label such as `strain`
reaches the rows that are compared. A kept column must take one value over the rows
reduced together, null counting as a value. A group that disagrees, or an input
without the column, fails the entry and the run lists it in `failed_entries`. A label
of the tracks table, such as Tracktor's `strain`, comes through by listing `"tracks"`
after the feature's output among the aggregate's inputs:

```json
{"id": "by_recording", "type": "feature", "feature": "sequence-aggregate",
 "inputs": [{"step": "speed"}, "tracks"],
 "params": {"columns": ["speed"], "aggs": ["mean"],
            "keep_columns": ["strain", "sex"]}}
```

The tracks table comes second, so a column that both hold is read from the feature. A
plan cautions that it cannot check a label of the tracks table, and refuses a kept
column that no input can provide, when the tracks table is not among the inputs. The
feature's output cannot take `"tracks"` beside it when it is pair-level, so a tracks
label does not reach a pair feature's aggregate: key it by a dataset group or by a
column that the pair feature's own input carries.

**Summarize.** In Python:

```python
from mosaic.core.pipeline import summarize_run

summary = summarize_run(
    ds,
    result,
    by=["strain", "sex"],
    columns="speed_mean",
    tests=["kruskal"],
    where={"sex": ["female", "male"]},
)
summary.groups, summary.statistics, summary.kruskal
```

On the command line, with the run's ref as `mosaic inventory` prints it:

```bash
mosaic summarize feature/<storage>/<run_id> -m dataset.yaml \
    --by strain --by sex --column speed_mean --test kruskal \
    --where sex=female --where sex=male
```

`by` takes `group`, `sequence`, an identity column the run writes, any other column it
writes, such as a kept label, or a [sequence tag](../../dataset.md#sequence-tags).
Several keys cross into one grouping. `where` keeps the rows whose key takes one of the
values listed, and a key of `where` need not be in `by`. `--json` prints the same
summary as `RunSummaryWire`, and `--allow-partial` reads a run that lacks entries or is
not finished. Rows with a null key are counted in `rows_without_key`, and the entries
that have no row in `entries_without_rows`.

A `where` value from the command line, or a string in a `where` of the MCP tool, is read
as text and as a number or a boolean where the key holds one. `--where n_inds=1` keeps
the integer 1, `--where code=1` keeps the text `"1"` of a text key, and `true` and
`false`, in any case, match a boolean key. A JSON number in an MCP call, or a Python
number, matches an integer or float key alike, and a boolean matches a boolean key.
`where` in Python does not read a string as a number or a boolean.

**By sequence tag.** A `by` or `where` key that names a sequence tag and is not a column
of the run groups or filters the entries by the tag's value. The strain or sex then
needs no `keep_columns` or `sequence-tag-columns` step. A column that the run writes
wins over a tag of its name, and a key that is neither is refused, listing the columns
and the tags. A tag key takes its tag's type: `text` and `categorical` read as text,
`int` as an integer, `float` as floating point, and `bool` and `label` as booleans, a
`label` being false where it is not assigned. An entry with no value of the tag leaves
its rows out, counted in `rows_without_key`. An individual tag is refused as a key. Copy
it into a column of the run with `id-tag-columns` and summarize that run.

```bash
mosaic summarize feature/<storage>/<run_id> -m dataset.yaml \
    --by genotype --column speed_mean --test kruskal \
    --tag treated --tag-revision 3
```

`--tag NAME=VALUE`, repeatable, selects the entries that have a tag, as
`mosaic pipeline plan --tag` does, and `--tag NAME` names a `label`. It excludes
`--entry`, and beside `--group` it keeps the selected entries of those groups.
`--tag-revision N` reads revision N of the tags for the selection and for the tag keys,
and without it both read the latest. A summary reads the tags when it runs. Changing a
tag leaves every run as it is and changes only the groups of the next summary. `--json`
records `tag_keys` and `tag_revision`, the `revision` and `digest` that were read.
`tag_revision` is null when neither a tag key nor a `--tag` read the tags. In Python,
`summarize_run` takes `tag_revision`.

A pool of several values of a tag, compared as one group, is one more tag that you
write: a column of the CSV that you [import](../../dataset.md#sequence-tags). Group by
it.

**The statistics.** Each group and column has `n`, `n_missing`, `mean`, `sd` (`ddof=1`),
`sem` and `median`. A NaN or infinite cell is missing, so one infinite value does not
turn a mean infinite. Each column is handled alone: a row missing one column still
counts in another. `mean` and `median` are NaN when `n` is 0, and `sd` and `sem` when
`n` is below 2.

**The tests.** `kruskal` is Kruskal-Wallis across all groups of a column. `mannwhitney`
is a two-sided Mann-Whitney test for every pair of groups, with `p_holm`, Holm's
step-down adjustment over the pairs of that column. Columns are not adjusted against
each other: a table of many columns holds an uncorrected family, and the correction
across them is yours. A test row without a statistic names its `reason`:
`too_few_groups`, `no_values` or `no_variation` (every value the test reads is equal).
`mannwhitney` over more than 12 groups is refused before it runs, since 66 pairs per
column leave little power. Narrow with `where`, group by fewer keys, or run `kruskal`
alone.

**The unit of analysis.** A row is one observation: a recording for `sequence-aggregate`
and an individual for `individual-aggregate`. A run with a `frame` or a `time` column is
refused, because frames of one recording are not independent and a test over them
returns p values near zero. Reduce it first. Rows of one recording are not independent
either. When a recording holds several rows (`max_rows_per_entry` above 1) and a key is
constant within it, as a strain is, the tests count each individual of a recording as a
replicate of its strain. `n_entries` beside `n_rows` shows how many recordings stand
behind a group, so read it before reading a p value.

**Through MCP.** `preview_output` with `mode: "summary"` takes `by`, `tests`, `where`,
`columns`, `groups`, `sequence_tags`, `tag_revision` and `allow_partial` and returns the
same summary. `sequence_tags` selects entries as `--tag` does, as
`{"genotype": ["wt"], "treated": []}`, with `[]` naming a label. A summary has no
default bound: about 265 characters per group and column, so about 150 groups of one
column fit under the 40,000 characters a result may hold. The tests add to that.
`mann_whitney` takes about 190 characters per pair and column with one short key, and
about 230 with three, more for longer key text. Its limit of 12 groups makes 66 pairs,
so 12,700 to 15,000 characters per column, and three columns of 12 groups exceed a
result. `kruskal` adds a small row per column. A larger design is refused with
`result_too_large`, which names `where`, `columns` and `by`. The command line and
`summarize_run` return it whole.

**What this does not do.** Variance components, mixed models, heritability, interaction
terms and other multi-factor designs are not part of mosaic. A summary crosses its keys
into one grouping, and its tests compare those groups as the levels of one factor. For
a factorial analysis, or a test per frame, read the rows in your own code with
`load_run_matrix`. To read a label beside the values, call `plan_run_read(..., keys=[...])`
and `read_run`, which `load_run_matrix` calls in turn, and the keys come back in
`.index`.

## Filled positions

`trajectory-smooth` fills every missing or speed-flagged centroid position by
interpolation, so features that need continuous positions (groups, distances,
fission-fusion events) can run, and it marks each row it filled:

- `interpolated` and `interp_run_frames`, the length of the filled run;
- `unbridgeable`, a run whose straight line between the positions on either side is
  faster than `speed_threshold`, usually a jump between two animals;
- `long_interp`, a run of more rows than `long_run_frames`.

A filled position lies at its row's `time`, so a run that spans a dropped frame is
filled by seconds, not by row count. The windows (`expand_frames`, `savgol_window`,
`long_run_frames`, and `speed-angvel`'s `smooth_window` and `step_size`) count rows. On a
table whose time steps are uneven, a window spans uneven seconds and the run logs a
warning that names the feature, the largest step and `resample-tracks`. Run
`resample-tracks` first for evenly spaced rows.

Exclude the marks where per-frame values become per-animal numbers. Put the
`trajectory-smooth` step among the summary's inputs and name the marks in its
`exclude_cols`, as `social-motion-summary` and `ffgroups-metrics` take them.
`social-motion-summary` refuses a recipe whose inputs lack a column it names. With
`exclude_scope="frame"`, one flagged animal excludes its whole frame in its arena.

## Time in regions

`roi-occupancy` says where in its arena each animal is. A region is a named shape:
a feeder, a nest, the disc around the center. For each region it writes `in_<name>`
(null where the row has no position) and `dist_<name>`, the signed distance to the
region's edge in pixels, negative inside. `roi` names the first region that holds the
row, in `priority` order, and `none` when the animal is seen outside every region. A row
without a position has a null `roi`, not `none`. Regions are defined inline in `rois`,
or stored on the arenas of a layout and named there ([Arenas](../../dataset.md#arenas)
has the shapes, placement and anchors).

**An arena you did not declare.** Flies walking a circular dish, where you want the time
in the center disc, need no layout. `boundary="estimate"` fits a circle to the extent of
each arena's positions, and a region placed relative to the arena resolves against that
fit:

```python
from mosaic.behavior.feature_library import RoiOccupancy
from mosaic.core.regions import CircleShape, Roi

center = Roi(name="center", placement="arena", shape=CircleShape(cx=0, cy=0, r=0.5))
ds.run_feature(RoiOccupancy(params={"rois": [center], "boundary": "estimate"}))
```

The fit is written beside the occupancy as `boundary_cx`, `boundary_cy` and
`boundary_r`, constant within an arena, with `boundary_rows`, the positions it read. Check
it against the video or across entries. It suits animals that reach the wall, as
wall-following flies do. A sparse track underestimates the arena, and the recorded radius
shows it. `estimate_quantile` trims outlying positions, and `estimate_shape="rect"` fits a
rectangle. The fit reads every frame of the arena, so it depends on the frame range.

**A region on each tank.** For a grid of tanks, store the region on the layout, assign the
arenas, and run the feature on the assigned variant. Each row tests its own tank's
region:

```python
from mosaic.core.arenas import ArenaLayout
from mosaic.core.regions import RectShape, Roi

feeder = Roi(
    name="feeder",
    placement="arena",
    anchor="right",
    shape=RectShape(x0=-0.3, y0=-0.2, x1=0, y1=0.2),
)
layout = ArenaLayout.grid(xs=[0, 506, 1012], ys=[0, 534, 1068], rois=[feeder])
ds.set_arena_layout(layout, group="tanks01")
```

The layout is set per recording: `group=` names the recording's group, and `sequence=`
names an undivided recording's sequence. Set it again for each recording.

```bash
mosaic run -m dataset.yaml --kind assign-arenas \
    --params '{"source_tracks_run_id": "<tracks run id>"}'
mosaic run -m dataset.yaml --feature roi-occupancy \
    --tracks-run-id assign-arenas.0.1-<digest> --params '{"rois": ["feeder"]}'
```

`source_tracks_run_id` names the tracks to assign, and [Arenas](../../dataset.md#arenas)
says how to find it. `--tracks-run-id` names the assigned tracks variant, not the
`run_id` that the first command prints. `mosaic inventory -m dataset.yaml` lists the
variant as `tracks-variant/assign-arenas.0.1-<digest>`, and the part after the slash is
the id.

A stored name that an arena lacks fails that entry, naming both. An entry of several
arenas needs the `arena` column that `assign-arenas` writes.

**Time in each region.** Two steps of `sequence-aggregate` over the `roi-occupancy`
output of the dish above give one row per recording. `duration` of `in_center` with
`threshold: 0.5` is the seconds in the center, and `share` of `roi` is the fraction of
the time in each region. `share` refuses `threshold`, so it takes its own step:

```json
{"id": "occupancy", "type": "feature", "feature": "roi-occupancy",
 "params": {"rois": [{"name": "center", "placement": "arena",
                       "shape": {"kind": "circle", "cx": 0, "cy": 0, "r": 0.5}}],
            "boundary": "estimate"}},
{"id": "seconds_in_center", "type": "feature", "feature": "sequence-aggregate",
 "inputs": [{"step": "occupancy"}],
 "params": {"columns": ["in_center"], "aggs": ["duration"], "threshold": 0.5}},
{"id": "share_by_region", "type": "feature", "feature": "sequence-aggregate",
 "inputs": [{"step": "occupancy"}],
 "params": {"columns": ["roi"], "aggs": ["share"], "categories": ["center", "none"]}}
```

The columns are `in_center_duration` and `roi_share_center` and `roi_share_none`. A row
without a position counts in neither step: it adds no seconds to the first and none to
the denominator of the second. While `categories` is unset, each entry writes a column
for each value it holds, so entries may differ in columns. Set `categories` to the
regions plus `none` before you summarize across entries, because `mosaic summarize`
refuses entries whose share columns differ.

**Distance from the center.** `center_distance=true` adds `arena_center_dist`, the
distance in pixels from the boundary's center, and `arena_radius_norm`, that distance as
a fraction of the way to the wall: 0 at the center, 1 on the wall. On a concave polygon
the wall is the nearest crossing, so a position beyond a notch reads above 1 although it
is inside. Use a circle or a rect boundary, or regions, where that matters.

**Angle about a point.** `center_angle=true` adds `arena_center_angle`, the angle in
radians from the center to the position (`arctan2(y - cy, x - cx)`, in `[-pi, pi]`),
and `arena_center_angle_step`, its change since the same id's row on the previous
frame. The center is `angle_center` as `[x, y]` in source pixels, which needs no layout,
or else the center of the arena's boundary (the fitted one under `boundary="estimate"`).
A step is the plain difference where that lies in `[-pi, pi]`, and wraps by `2 pi` only
where it falls outside. It is NaN on an id's first row, after a missing frame, where
either angle is NaN, and on every row of an entry whose ids restart each frame, because
an id matched across two frames is not one animal. The first step is NaN rather than 0,
so a `sequence-aggregate` `mean` with `threshold: 0` divides by the steps that exist.
`rois` may be left out when `center_angle` is set, and the feature then writes no
`in_`, `dist_` or `roi` column. It is refused with neither.

**Pixels only.** Positions, regions and distances are source pixels. The feature refuses
the output of `scale-to-cm` and `scale-to-bl`. Read the pixel tracks, then scale the
distances: `scale-to-cm` with `columns=["dist_feeder"]` writes `dist_feeder_cm`. A chain
that passes through `scale-to-cm` or `scale-to-bl` in `convert` mode further upstream is
refused too, as a space mismatch, when the run recorded its output space (see [Features
and track spaces](#features-and-track-spaces)). A chain stored by an earlier release
records none and reads as pixels, so run the conversion again before `roi-occupancy`.

## Line up several cameras

`align-views` writes one table per entry from the tables of several cameras of that
entry. It places the rows of each camera on the frames of one reference camera by the
[camera clocks](../../dataset.md#camera-clocks), so a classifier can read what every
camera saw of one moment. This recipe tracks each camera, computes speeds per camera,
lines them up and trains a classifier over them:

```json
{
  "schema_version": 1,
  "name": "lined-up-classifier",
  "steps": [
    {"id": "trex", "type": "op", "kind": "trex",
     "params": {"detect_type": "background_subtraction"}},
    {"id": "speed", "type": "feature", "feature": "speed-angvel",
     "inputs": ["tracks"], "tracks": {"step": "trex"}},
    {"id": "agg", "type": "feature", "feature": "frame-aggregate",
     "inputs": [{"step": "speed"}],
     "params": {"columns": ["speed"], "aggs": ["mean"]}},
    {"id": "labels", "type": "op", "kind": "convert-labels",
     "params": {"source_format": "calms21_npy"}},
    {"id": "lined", "type": "feature", "feature": "align-views",
     "inputs": [],
     "params": {"views": {"step": "agg", "cameras": "all"},
                "reference_camera": "a"}},
    {"id": "labeled", "type": "feature", "feature": "extract-labeled-templates",
     "inputs": [{"step": "lined"}],
     "params": {"labels": {"step": "labels"}, "n_per_class": 500}},
    {"id": "classify", "type": "feature", "feature": "xgboost",
     "inputs": [{"step": "lined"}],
     "params": {"templates": {"step": "labeled"}, "default_class": 0}},
    {"id": "evaluate", "type": "feature", "feature": "evaluate-labels",
     "inputs": [{"step": "classify"}],
     "params": {"labels": {"step": "labels"}}}
  ]
}
```

```bash
mosaic pipeline run -m dataset.yaml @lined.json \
    --step-scope 'labeled={"groups": ["train"]}' \
    --step-scope 'evaluate={"groups": ["test"]}'
```

`trex`, `speed` and `agg` run once per camera
([Cameras in a recipe](../../concepts/tracks.md#cameras-in-a-recipe)), and `lined` runs
once. `a` and `b` are the cameras here. `align-views` takes `"inputs": []`, and its
`views` param names what each camera reads: a step for all cameras as above, or a
mapping from camera to a tracks variant or to a feature run. A mapping that gives one
camera the variant or run of another is refused by the plan, at `params.views`, before any
step runs.

### What the table holds

The columns are `frame`, `time`, `group`, `sequence` and the identity columns, then for
each camera, in name order, `paired__<camera>` and every other column of that camera's
table as `<column>__<camera>`. The frames and `time` are those of `reference_camera`,
which has no `paired__` column. Bookkeeping columns and `camera` are left out. Integer
columns become `Int64` and boolean ones `boolean`.

`time` is the time of the reference camera's table, not the camera clock. The tracks of a
TRex, SLEAP, Lightning Pose or Ultralytics run count it from the frame number and the
video's average frame rate, so after lost frames it can be apart from the clock by more
than a second. Two lined-up tables of one entry with different reference cameras therefore
do not share `time`, and are not to be joined on it. A frame without a time in the
reference camera's table, such as one without a row there, gets a time interpolated over
the camera clock between the frames around it that have one. Before the first or after the
last of those, it gets its time on the clock, shifted as that first or last frame is.

| Value | Means |
| --- | --- |
| a null beside `paired__<camera>` true | that camera has no row for the frame, or its row has a null |
| a null beside `paired__<camera>` false | the camera has no frame paired with this one |
| a null of the reference camera | it has no row for the frame, or its row has a null |

A frame of another camera without a partner has no row.
`mosaic status -m dataset.yaml --execution-id <id>`, with an id from
`mosaic runs -m dataset.yaml`, prints a line for each of the first 20 entries with such
frames, and `entries_views_unpaired` counts them all. Both cover the entries that the
attempt computed. A step that reuses a result therefore shows 0. A full pairing there,
or in `mosaic clocks report`, is no proof that the pairs are right.

An expression names a column with its camera, such as `speed_mean__a - speed_mean__b`
in `derive-columns`, which cannot name a camera whose name is not made of letters, digits
and underscores. A `filter_expr` names such a column in backticks, such as
`` `speed_mean__top-view` > 1 ``. Steps also read the names under `<column>__` as
belonging to `<column>`. A view column whose name already contains `__` can therefore
fall under a column of another camera: `x__b` of camera `a` is written `x__b__a`, under
`x__b`, which is `x` of camera `b`.

### Before you align

- **Name the reference camera for the labels.** Labels name no camera and are read by
  frame number, so set `reference_camera` to the camera on whose video they were made.
  `mosaic pipeline score` says which camera it read them on.
- **Check which frames the labels cover.** A conversion that places timed events on the
  tracks, as for BORIS files, can label only the frames of those tracks, here those of
  the reference camera. A row that another camera alone supplies before the first of
  them or after the last reads as the background class of the label file, `none` by
  default, and is trained and scored as that class. The class does not differ from that
  of an unmarked frame. Reading such rows issues one `UncoveredRowsWarning`
  (`mosaic.core.pipeline`), with the number of rows and the entries with the most. A
  recipe run writes the warning to its log only, and `mosaic status` and the status
  tools do not report it. A run warns only for what it computes, so one served from its
  finished result is silent. `load_values` over the same rows and labels source warns.
  To leave them out, mask the background class in the step's `labels`, such as `{"step":
  "labels", "mask": [0]}`. This leaves out every frame of the class, not only the
  uncovered ones. `background_label` renames the class and leaves these rows in it.
  `label-statistics` reads events as they are, so it gives such a row no class.
- **Read the notes** of `mosaic scan` and `mosaic clocks build`. A counter that started
  differently or stood still pairs wrong frames with `paired__` true. Two cameras exactly
  half a period apart pair on almost no frame, and a larger `pair_tolerance_s` does not
  help.
- **Name every camera.** A camera without a name cannot be a view. A camera renamed
  after tracking is tracked again. A recipe leaves an entry of one camera out of the
  step.
- **Keep one row per frame and view.** Under the default `ids="per_view"` a view has no
  identity columns: reduce it with `frame-aggregate`, and reduce keypoints per view too.
  `ids="shared"` states that one id is one animal in every view, and the rows join on the
  ids. A plan refuses `per_view` over rows of individuals before any step runs, where the
  table of a view certainly has an id column, and the tracks count ids or a tracker of the
  recipe is still to write them. Otherwise an entry with ids fails when the step runs.
- **Keep one arena per view.** A view with rows of two arenas repeats its frames and is
  refused, so keep one arena with the `filter_expr` of `frame-aggregate`, such as
  `arena == 'left'`. `speed-angvel` drops `arena`, and a mean over its table mixes the
  arenas without a warning. Give that `frame-aggregate` the tracks as well, with
  `"inputs": ["tracks", {"step": "speed"}]` and `"tracks": {"step": "trex"}`.
- **Give context before this step.** Run `temporal-stack` per camera, between `agg` and
  `lined` in the recipe above. A frame without a partner is a row of nulls in the
  lined-up table, and the smoothing of `temporal-stack` spreads each null over
  4 x `sigma_stack` frames to each side, 120 by default, without a warning. Between
  cameras of different rates this can empty every column of a camera. The columns are
  then named such as `speed_mean__t+00__b`. `individual-wavelet` needs an `id`, so run it
  per camera before `frame-aggregate`.
- **Smooth before this step, sample after it.** Run `trajectory-smooth` and every other
  step that reads positions per camera, because the lined-up table is not a tracks table.
  Do not resample: a resampled view is refused, and `resample-tracks` cannot read the
  lined-up table. Draw samples after aligning, because two cameras sampled out of phase
  meet on few frames. Filter rows on either side with the `filter_expr` of
  `frame-aggregate`. The step itself takes no `join`, `overlap_frames` or frame or time
  filter.

### Entries that fail

An entry that lacks the table of a camera fails as `view_missing`, and the message says
why. One failed entry stops a classifier's steps until you narrow the step's scope or set
`allow_partial`. A scoring takes no `allow_partial`, so to score the classifier, narrow
the lined-up step and every step that reads it to the entries that have every camera.
`mosaic pipeline score` warns of held-out entries that are left out or lack a camera, and
of another entry without a camera that keeps a score from being written. A pipeline step
may not try a failed entry again for a minute
([Failed entries](../../concepts/pipelines.md#failed-entries-waiting-and-quarantined)),
so wait after a repair such as `mosaic clocks build`.

**Identities.** Under `ids="shared"` a row with a missing or negative id is refused.
Drop such rows with `frame-aggregate`, with the identity columns in `subgroup_col` and
`filter_expr` `id >= 0`. A camera without an identified animal in an entry cannot be
aligned that way. The ids of `assign-identities` are positions among the identity names
of one run, so the runs of all cameras need the same names.

**Animals that a camera never saw.** A camera whose table has no rows in an entry gets
the columns that the other tables of its tracks variant have at the time of the run. A
column that a later table adds is taken up by a run with overwrite.

**Clocks.** `align-views` reads the clocks as they are written. A third camera of the
entry, one that `views` does not name, does not fail it when it is a plain video without
a clock, or when its clock is current and either the cameras of `views` share a
`clock_id` or every clocked camera has an `offset_s`. It fails the entry when a clock of
any camera is stale or damaged, a store has no clock, a clock names a camera that left
the media index, or a clocked camera has no `offset_s` while `views` are on two
`clock_id`s. [Build](../../dataset.md#build-and-report) the clocks again when a
`clock_missing` refusal says so. Results already written are served until a build changes
the clock. A replaced `frametimes.npy` is not noticed before a build.

**Tables of other frames.** An entry fails when a view's table was resampled, when
nothing records what it was made from, when it is numbered from another first frame than
the clock, when it was made from a file of another length, or when its tool lost frames.
The message names the camera. A recipe reuses the tables that a tracker has already
written, so run the tracker or the conversion of that camera by itself, with overwrite,
and then the steps after it.

### What is not detected

In these cases a row holds values of another moment, and `paired__` is true.

| Case | What to do |
| --- | --- |
| A video was replaced by another. The status reports `media_drift` | Track it again, then run the steps after it again |
| A video was transcoded to another rate with the same number of frames, or to another number while a camera of the entry also changed, was added or removed, or a linked dataset lists other cameras | Track it again, then the steps after it |
| A video was transcoded to another number of frames after a tracker run under a frame window, or on a trimmed or decimated variant | Track it again, then the steps after it |
| A table of an earlier transcode records no media composition, or the media are in the `media` root | Track it again, then the steps after it |
| A tracker that records no number of frames read, as SLEAP, lost frames, or a tool read more frames than the video holds | Transcode the video and track it again |
| A converted table was made by another tool on the original video, while the clock counts a transcoded file, as always with a variable frame rate | Make the table on the file that mosaic reads |
| A feature run, or a table of `assign-arenas` or `assign-identities`, is older than the tracks | Compute it again after a tracker ran again |
| The tracks row behind a feature run or an assigned table is gone, or one of the rows behind a resampled table was removed | Compute that run or table again from current tracks |
| A table of `assign-arenas` or `assign-identities` was made from a tracks table without a variant id, and that table is of an earlier transcode or lost frames | Track the camera again, make the assigned table from the new tracks, then run the steps after it again |
| A table records no first frame and is numbered from another one than the clock, also in a feature run that joins it with another input | Convert it again after the recordings of its continuous group changed |
| A `frametimes.npy` was replaced after the clocks were built | Run `mosaic clocks build` |
| The counters of two cameras started or stood still differently | Read the notes of the build and declare the [clock](../../dataset.md#declare-a-clock) that fits |
| The labels were made on another camera than `reference_camera` | Set `reference_camera` to the labeled camera |

### Where the result is used

A recipe checks that a table that is joined with the lined-up one is on the frames of
`reference_camera`. `mosaic run` and `run_feature` do not check it. A dataset without the
media of the cameras reads a lined-up run of a linked dataset as an input. A scoring
revision cannot label lined-up rows: see
[Scoring revisions](classifier-scoring-revisions.md).

## The rule that catches most mistakes

**Inputs must align at one entity level.** A per-individual result has one row per
individual per frame; a pair result has one row per *ordered* pair per frame. They
share only `frame`, so merging them would pair every individual with every pair and fit
downstream on rows that never existed.

mosaic refuses that merge and names both levels rather than performing it. A
classifier, a global model or a pair feature reads per-individual results beside a
pair result put first: each pair row gets the focal's columns as `<column>__id1` and
the other's as `<column>__id2`. [Individual results on pair
rows](../../concepts/features.md#individual-results-on-pair-rows) gives the rules.

A table that names nobody and shares no `frame` or `time` with the other input, such as
a `sequence-aggregate` output, joins by its bins, its arena or the entry: both inputs
with `bin_start` and `bin_end`, or `arena`, join on them, and otherwise its row is
repeated onto every row of the entry. It must have one row per key, and the input with
the finest rows goes first. A table that names nobody and shares `frame` or `time` joins
on them like any input. [Tables that name
nobody](../../concepts/features.md#tables-that-name-nobody) gives the cases.

Two pair results join one-to-one on `frame`, `id1` and `id2`, and both carry
`perspective`. [What identifies a pair
row](../../concepts/features.md#what-identifies-a-pair-row) has the key and what
`perspective` holds; [Features and composition](../../concepts/features.md) has the
tracks-variant rule.
