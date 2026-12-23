---
name: consolidate-into-mosaic
description: Use when the user asks to consolidate, keep, hand over or save an analysis in mosaic ("consolidate this into mosaic", "put this measure into mosaic", "make this reproducible"), and when picking up an analysis that a mosaic dataset already holds. Turns a finished exploration in Python into features, a recipe and notes that the next session can rerun and extend.
---

# Consolidate an analysis into mosaic

The result is a dataset from which someone without your files and this conversation can rerun the numbers, change a
setting, and add recordings. Exploring in plain Python was right. Move what is worth keeping, not every trial.

## Read first

- `mosaic agent guide | grep -n '^## '`, then only the sections you need, 200 lines at a time. The whole guide is cut
  by most tools. "Running features" (its "Custom features" part covers definitions) and "Pipelines and inventory"
  cover most of this task.
- `mosaic notes show -m dataset.yaml`, `mosaic inventory -m dataset.yaml` and the dataset's `recipes/`, if someone
  worked here before.
- No dataset yet: "Bringing data in" in the guide. Check that the converted tracks equal what the scripts read.

## Consolidate

1. **Decide what moves:** the measures the conclusion rests on, and the test behind it. List the rest as not moved.
2. **Use a built-in step where it gives the script's values.** Search with `mosaic features list --query WORD`, read its
   definition with `mosaic features describe NAME`, compare on one recording. Smoothing or cleaning that differs is a
   different measure.
3. **Write a definition for what is missing** (`mosaic features define NAME FILE -m dataset.yaml`; a recipe then names
   it `def:NAME`).
   - It computes from the tracks or from another step. It never loads a number a script made.
   - Every threshold, window and rate is a parameter.
   - Split where someone will want to change one part: cleaning, measure and statistics are separate steps when
     the later one can read the earlier one's output.
   - If the measure makes sense per time window, give it a window parameter now (empty means the whole recording).
     One definition cannot import another, so a later variant would copy the code.
4. **Save the recipe in the dataset** (`recipes/NAME.json`) and the recordings as selections
   (`mosaic selection save all -m dataset.yaml --group G`, or `--entry GROUP:SEQUENCE` per recording): all of them as
   `all`, and the ones the statistics use. The recipe file does not hold its recordings, so the full run command goes
   into the notes:
   `mosaic pipeline run -m dataset.yaml --recipe @recipes/NAME.json --entry @all --step-scope 'stats={"selection":"for-stats"}'`
   (the last option is for a step, here `stats`, that reads fewer).
5. **Check it.** Run the recipe, read the values from the run's output, and compare every one with the script's. State
   the largest difference. Find the cause of any difference, do not explain it away.
6. **Write the notes** (`mosaic notes set -m dataset.yaml --from-file FILE`), below. Copy the original scripts and
   report into a folder of the dataset.

## Notes: what they must hold

- **Question and data:** what was recorded, how the tracks were prepared, what the tags mean.
- **Measure:** one sentence, and the name of the definition.
- **Run it:** the exact command, and the selections.
- **Result:** numbers with n, the test and its corrections, run ids, date, and what it does not show.
- **Checked:** against what, and the largest difference.
- **Tried and rejected**, with the reason. **Open:** doubts about data or labels.
- **Not in mosaic:** findings that were not moved, and which recordings and labels they rest on.

## Pick up and extend

- Rerun the saved recipe over new recordings. A selection is frozen, so save the recordings under a new name and name
  it in the command. A step that computes each recording alone computes only the new ones, and a step that fits over
  its recordings fits again under a new run id. Do not write the measure again.
- **Before rerunning after a label or tag changed,** copy the old result table into the dataset's record folder. A
  repeated fit replaces it under the same run id. `mosaic inventory -m dataset.yaml` shows the step that read the label
  or tag as `complete-but-drifted`. A later step, such as the statistics, can still read `complete` until the recipe is
  rerun, so treat every step after a drifted one as old. Write in the notes that the old run no longer stands for the
  old numbers once it is repeated.
- **A measure per time window** is the same definition with a window: its own parameter if it has one, else one step
  per window, `"id": "m{i}", "zip": {"i": [0, 1], "a": [0, 60], "b": [60, 120]}` with
  `"run": {"filter_start_time": "{a}", "filter_end_time": "{b}"}` (seconds). The cut comes before the step, so cleaning
  near an edge does not see past it.
- **Repeat the open data checks on new recordings** (duplicates, jumps, still animals, whatever the notes list).
- **Every new step goes into a saved recipe,** and every number in a report names its run or a script saved in the
  dataset. Nothing that a number rests on stays in `/tmp`. A script in the dataset reads and writes inside the dataset,
  by relative paths, so that it runs for the next person.
- Use a saved selection for recordings.
- **Update the notes line by line.** Keep what is still true, date the change, and put the report's caveats there too.
  Copy the report into the dataset.
