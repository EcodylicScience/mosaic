# Move or share a dataset

Copying a dataset folder leaves behind the files that its sources read from elsewhere.
`mosaic export` writes the whole dataset, those files included, to one **project
file**. `mosaic import` makes a dataset of that file on any computer. What an export
copies, every refusal and the limits of a copy are in
[Details of an export and import](../../dataset.md#details-of-an-export-and-import).

## Export

Let every job end. Then see what the export would write, and write it:

```bash
mosaic export -m dataset.yaml --out ../mice.mosaic --dry-run
mosaic export -m dataset.yaml --out ../mice.mosaic
```

`--out` names a new file in a folder that exists, outside the dataset folder. The export
needs write access to the dataset folder and does not change the dataset. The file is not
compressed and is about as large as the data in it.

```
An export to ../mice.mosaic writes 6 files, 10.7 KB.
Copied in from outside the dataset: 2 files, 3.4 KB
  dataset/imported/media/videos/videos/first.mp4 from /data/videos/first.mp4 (media)
  dataset/imported/media/videos/videos/second.mp4 from /data/videos/second.mp4 (media)
Left out: 3 files
  *.lock (working state of runs, 2 files)
  .mosaic/dataset.lock (working state of runs)
Notes: 1
  Run logs and driver leases name the users and hosts that ran the work.
```

A dry run writes nothing and lists every reason to refuse. Each section of the report
shows its first 20 lines, and `--json` lists all of them.

## What stays behind

The file holds the dataset folder and the raw files that sources and index rows name
outside it. These stay out:

- Working state of runs, such as tracker working folders under `_tracking/`, mosaic's
  own empty lock files and temporary files. A `.lock` file of yours, such as `uv.lock`,
  is exported.
- In the folder of a source outside the dataset, the files that no scan takes and no row
  names, links to nothing, and linked subfolders, which are not entered. The report has a
  note for each such folder, with the counts and the first five names. To bring a linked
  subfolder, declare it as a source of its own.
- A source that lists its files gets no note: only the listed files, and files that
  belong to them, are copied.
- Images outside the dataset that label files name by an absolute path. The report lists
  them as `inside a label file` for the dataset's own labels and as `unsafe image path`
  for labels claimed from elsewhere. Keep those images, or move them into the dataset and
  save the labels again before the export.

## Import

```bash
mosaic import ../mice.mosaic --out ~/datasets/mice
```

`--out` names a new folder whose parent exists. The import needs free space for another
copy of the data. It checks the whole file first, and refuses a file that is damaged or
that this computer cannot store. It runs nothing from the file.

## Before you delete the original

Read the notes and the "Left out" and "Paths kept as recorded" sections of the report,
with `--json` for the full lists. What [stays behind](#what-stays-behind) exists only in
the original.

## Before you run anything in the copy

- **Review the code.** A run executes the feature definitions and loads the models of the
  dataset. The import lists both. Take a project file only from someone you trust.
- **Running requests.** The import lists requests that still read as running and prints a
  command for each. Use that command, not a plain `mosaic cancel`, which can stop the
  original's job.
- **Origin.** Run logs name users and hosts, and recorded parameters and the report name
  paths on the original computer.

## When the export refuses

The export names every path, and writes the file when every reason is gone.

| Refusal | What to do |
| --- | --- |
| The dataset links another dataset | Remove each link with `mosaic links remove`, and add it again with `mosaic links add` after the export. |
| A link among raw files | Replace the link by its file, or move it out of the raw folder, then scan. [Which links are accepted](../../dataset.md#links-in-raw-folders). |
| A running job | Wait for it to end, or cancel it in the dataset where it was started. |
| A file from outside that is missing or cannot be read | Restore it, or use `--leave-out-missing`. |
| A file or folder of the dataset that cannot be read | Give yourself the permission to read it, or move it out of the dataset. |

The message says what to do for the others, which
[the details](../../dataset.md#other-refusals) list too.

## From Python

```python
from pathlib import Path

from mosaic.core.dataset import open_dataset
from mosaic.core.project_file import export_dataset, import_dataset, plan_export

ds = open_dataset("dataset.yaml")
plan = plan_export(ds)  # reads only; plan.refusals says why it cannot be exported
export_dataset(ds, Path("../mice.mosaic"))
result = import_dataset(Path("../mice.mosaic"), Path("../copy"))
```
