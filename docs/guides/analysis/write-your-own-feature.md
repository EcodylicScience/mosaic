# Write your own feature

The feature library is a registry, not a fixed menu. A feature you write registers
through the same decorator the shipped ones use, and from that moment it chains,
caches, gets a `run_id` and appears in the generated reference exactly like them.

Two templates in the library are the starting point. Copy one, rename the class and
its `name`, and fill in the logic:

- [`feature_template__per_sequence.py`](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/behavior/feature_library/feature_template__per_sequence.py)
  — a stateless transform: reads one sequence, writes one sequence. `speed-angvel` is
  the real feature to read beside it.
- [`feature_template__global.py`](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/behavior/feature_library/feature_template__global.py)
  — fit once over a collection, then apply per sequence. `global-tsne` and
  `global-ward` are the real ones.

Neither is registered: the decorator is commented out and neither is imported by the
package, so copying one does not add a half-finished feature to the registry.

## The protocol

Nine attributes and four methods.

| Attribute | Answers |
| --- | --- |
| `name` | The registry slug, as typed at `--feature` |
| `version` | Bump it when the meaning of the output changes; it re-addresses every run |
| `category` | Which group it appears under in the reference and in a diagram |
| `parallelizable` | Whether sequences may be processed concurrently. One instance applies every entry it is handed, in every mode |
| `scope_dependent` | Whether the output depends on which sequences were in scope |
| `accepts_overlap` | Whether `apply` may be handed rows from neighboring sequences |
| `emits` | At what entity level the output rows are keyed |
| `follows_ids` | Whether `apply` follows `id` across frames; `True` unless it reads each row alone. A feature that declares nothing reads `True` |
| `consumed_roots` | Source roots the feature opens directly, past its inputs, and four roots that are not source roots: `arenas` (the digest of the entry's arena layout), `tags` (of the entry's values of the named sequence tags), `behavior` (of the behavior revisions read for the entry) and `clocks` (of the entry's camera clocks; read them with `read_entry_clocks` in `mosaic.core.pipeline.clock_index`) |

```python
def load_state(self, run_root, artifact_paths, dependency_lookups) -> bool: ...
def fit(self, inputs: InputStream) -> None: ...
def save_state(self, run_root: Path) -> None: ...
def apply(self, df: pd.DataFrame) -> pd.DataFrame: ...
```

A stateless feature returns `True` from `load_state`, leaves `fit` and `save_state`
empty, and does all its work in `apply`. A global one restores a fitted model in
`load_state`, builds it in `fit`, persists it in `save_state`, and maps with it in
`apply`.

A feature that needs a package outside the base install declares it in a
`prerequisites` tuple, and imports it through the same declaration:

```python
from mosaic.optional_dependency import OptionalModule

MOVEMENT = OptionalModule("movement", "movement", "the movement-library features")

class MovementSmooth:
    prerequisites = (MOVEMENT,)

    def apply(self, df):
        _ = MOVEMENT.load()
        ...
```

The arguments are the import name, the mosaic extra that installs it, and what needs
it. Where the package is not installed, the pipeline catalog lists the feature as
unavailable, and `mosaic pipeline validate` reports a step running it as a problem
whose message says what to install.

## `emits` is the one to get right

`emits` has no default, and it is the one where a wrong answer is silent.

It declares what your output rows are keyed by — `"individual"`, `"pair"`,
`"unidentified"` (a per-frame aggregate over everyone present), or `"as-input"`
(whatever came in goes out). It is what lets a chain be refused *before it runs*: a
pair-level output joined to an individual-level one shares only `frame`, so the merge
is a cartesian product rather than an alignment. A pair-producing feature left
declared as individual would have exactly that join permitted.

Declare `"as-input"` only where the level genuinely follows the input. A feature that
always produces the same level declares that level, even when its only legal input
happens to share it.

### What a pair row looks like

Declaring `"pair"` commits you to one row per **ordered** pair per frame: `id1` is the
focal, `id2` the other. The key is `(frame, id1, id2)`. `perspective` is derived from
the ids: 0 when `id1` is the lower id, and 1 on the mirror row. Write it anyway,
beside the ids. A symmetric quantity — a distance, a mutual-interaction flag — is written the
same on both rows rather than collapsed into one.

Two habits to avoid, because neither raises:

- Writing the same `id1`/`id2` on both perspectives. `id1` then means the focal on
  some features and the lower id on yours, and a merge between them binds every row
  to the wrong perspective while silently dropping half of one side.
- Rebuilding your output frame and copying the identity across by name. Use
  `meta_columns(df)` from `feature_library/helpers.py`; a hand-written list is how
  `perspective` gets left behind, and mosaic reads it as part of a row's identity.

## Parameters are a Pydantic model

Never a bare dict. Add typed fields with defaults on the nested `Params` class; the
`run_id` hash covers them, so every field affects reproducibility — except one tagged
`Annotated[T, HASH_EXCLUDE]`, which is for throughput knobs like a batch size that
should not bust the cache when retuned.

Do not reuse one field for two meanings across versions. Bump `version` instead.

`Declared` describes a field. Its `descriptive_name` is a label for a client that draws
a form from the params schema, which publishes it as `x-mosaic-descriptive-name`:

```python
speed: Annotated[
    float,
    Declared(
        "The maximum plausible speed.", unit="cm/s", descriptive_name="Maximum speed"
    ),
] = 200.0
```

Write two to five words in sentence case, at most 40 characters, without the unit or a
closing period. A client shows the field's name for an unlabeled field or where it does
not support the key. The parameter table of `mosaic features describe` adds a `name`
column when a field has a label, and a param row of the MCP server then has a
`descriptive_name`.

`examples` on `Declared` suggests values for a field without restricting it. The schema
publishes them as `examples`:

```python
image_format: Annotated[
    str, Declared("The image file format.", examples=["png", "jpg"])
] = "png"
```

`focus_parameters` names the top-level fields that a person sets first, at most five, in
the order to show them. A name that the class does not have is left out of the schema
without an error:

```python
class Params(Params):
    focus_parameters: ClassVar[tuple[str, ...]] = ("speed",)
```

## Registration

A decorator only runs when its module is imported, and mosaic imports only its own
modules and those that installed packages declare. Where the module lives decides what
can reach it:

- **In the tree.** Put it in `feature_library/`, uncomment `@register_feature`, and
  add the import line to `feature_library/__init__.py`. It is then reachable from
  `mosaic run --feature`, appears in `mosaic features list`, and lands in the
  generated reference.
- **In an installed package.** [Declare an entry point](#ship-a-feature-in-a-package),
  and every process that has the package can run it.
- **In a notebook.** Import your module before you build the pipeline and it
  registers on import. This is Python-API only. A fresh `mosaic` process does not
  import it, and the CLI cannot see it. A cell that is run again replaces its class.
  A class of another module or name cannot take a registered class name or `name`,
  so `register_feature` refuses a class that would take a built-in's.
- **In a dataset.** [Define the feature](#define-a-feature-in-a-dataset) from its
  file, and every process that opens the dataset can run it.

## Ship a feature in a package

An installed package is found by the command line, a queue's workers and mosaic-api.
Use it for a feature that several datasets share or that needs packages of its own.
Declare the class in the package's `pyproject.toml`:

```toml
[project.entry-points."mosaic.features"]
acme__tail-beat = "acme_features.tail:TailBeat"
```

The entry point's name is the feature's `name`, and its object is the class. The name is
a namespace and a name joined by two underscores. Each part is lowercase letters and
digits in words joined by single hyphens, and neither part is `from`, which a storage
directory name reserves. Its runs are stored as `acme__tail-beat__from__tracks`. No
built-in feature name contains `__`, so a later built-in cannot take yours. Name the
namespace after your package. mosaic does not check that it matches.

A converter's `src_format` uses the same two underscores with other characters:
underscores and no hyphens. A package that ships both is simplest with a one-word
namespace, such as `acme`, which both rules accept.

mosaic refuses an entry point rather than guess, and the built-ins keep working. It
refuses one whose name breaks the rule or repeats another entry point's, whose class has
another `name`, lacks an attribute, model or method of a feature, declares columns that
the step catalog cannot read, has a `version` that is not digits separated by dots, or
fails to load. A recipe or a command that names a refused or absent feature says why,
and names the group. A module may decorate its classes with `@register_feature` or
leave registration to the entry points. When mosaic imports a module, for a feature or
for an entry point of another group such as a converter's or a sequence head's, a
decorated class that no entry point of `mosaic.features` names is refused. When your
own code imports the module before mosaic does, such a class is registered as your own,
as in a notebook.

Look up a mosaic feature, a converter or the step catalog inside a function, not at the
top of a plugin module. A lookup loads the installed packages, and one made while your
module is still being imported can leave its features or converters refused.

Install the package in the environment of the command line, in every queue worker image
and in the environment of mosaic-api. A process reads the installed packages once, so
restart a running MCP server or notebook kernel after an install. Raise the class's
`version` when its output changes. A new release of the package that leaves the output
unchanged keeps every run id. The feature index records the package and its version in
the `feature_distribution` column of each entry it computed, and that record is not
part of the run id.

## Define a feature in a dataset

A definition stores a feature's source in the dataset, as `def:<name>`. The CLI, a
recipe, the MCP server and every worker that opens the dataset then find it, with no
change to mosaic and no registration. Write one Python file that declares the feature
class, with the definition's name as the class's `name`, and store it:

```bash
mosaic features define my-feature my_feature.py --manifest study/dataset.yaml
```

From Python, `define_feature(ds, "my-feature", source_bytes)` in
`mosaic.core.pipeline.definitions.define` does the same. A name is lowercase kebab-case
of at most 64 characters and may not equal a built-in feature's. The file, with any
[helper files](#share-code-between-definitions) it imports, is imported in a child
process and checked against the rules below as far as a check can test them. The
version bump, determinism in `apply` and the environments that other machines run in
stay the author's to keep. A definition that fails a check is refused with every
finding, listed under `detail.findings` with `--json`.

Defining the same files again reuses their version. Other files add a version and make
it current. A new version gives new run ids, and the runs of earlier versions stay
readable. A feature's slug names which version runs:

- `def:my-feature` is the current version when a recipe is validated or planned. A
  plan pins the version's digest, and a request runs that version after a later
  definition moves `current`.
- `def:my-feature@<digest>` names one version, by 12 to 64 hex characters of its
  digest, as `mosaic features list --manifest study/dataset.yaml` shows them.
  Pin a recipe this way to keep it on a version.

Use the slug as the feature of a step, or run it alone:

```bash
mosaic run -m study/dataset.yaml --feature def:my-feature
```

`mosaic features list`, `mosaic features describe def:my-feature` and
`mosaic pipeline validate` list, describe and check definitions when given
`--manifest`, and without it know only the built-ins. A run writes under
`features/def.my-feature__from__tracks/`, since `:` is not allowed in a folder name on
every platform. Definitions are unavailable to a `Dataset` built in code with roots
that omit `feature_definitions`.

### Rules for the code

Start from the per-sequence template above, with these differences:

- **Relative imports for helper files, absolute imports for everything else.** Write
  `from mosaic.behavior.feature_library.helpers import meta_columns`. A relative
  import reaches a [helper file](#share-code-between-definitions) given with the
  definition and nothing else, so `from .helpers import ...` fails unless you give a
  `helpers.py`. Import `series_columns` and `iter_series` from
  `mosaic.core.individuals`:
  `from mosaic.core.individuals import iter_series, series_columns`. Leave
  `register_feature` out, as the template does. The files are UTF-8 of at most 1 MiB
  together. Only the class of the feature's file whose `name` matches the definition's
  counts. Other classes and functions in the files are allowed. Do not declare
  `__mosaic_definition__`.
- **Import only what the environment has.** A definition runs wherever a step runs:
  your machine, the MCP server's, a queue worker's. A module missing there fails the
  step.
- **Be deterministic**, at import as well as in `apply`. A file that reads its
  environment while it is imported can declare different params in two imports, and
  its load then fails with `definition_mismatch`.
- **Bump `version` when the output's meaning changes.** An edit gives new run ids
  whether or not you bump it. The version is the run id's prefix and what a request
  checks to find that a producer moved.
- **Do not call `register_feature`.** An import that changes a registry (features,
  ops, converters, track schemas) is refused. A definition stays out of the registries.
- **Declare the flags as class constants**, outside `__init__`. Planning reads
  `parallelizable`, `scope_dependent`, `accepts_overlap`, `emits`, `consumed_roots`,
  `fits` and `costly_fit` from the class, and an instance that sets one runs under a
  different value than it was planned with. `parallelizable`, `scope_dependent`,
  `accepts_overlap`, `emits` and `consumed_roots` are required.
- **Declare `track_spaces` when the feature reads tracks.** A feature that declares
  nothing computes in `image_px` and `plane_cm`, and a plan or run over world-frame
  tracks (`world_m`, meters, `mosaic_world_v1`) refuses it with
  `schema_family_mismatch`. `define` reads no tracks and cannot see that. Declare
  `track_spaces = frozenset({"world_m"})` for a feature that reads `Z`. Declare every
  space (`frozenset(TRACK_SPACES)`, from `mosaic.core.spaces`) only for a feature whose
  result does not depend on the units or on the number of axes, or one with a
  `dimensions` param that refuses a table of the other kind when it runs, through
  `refuse_dimension_mismatch` (`mosaic.behavior.feature_library.helpers`). The
  per-sequence template declares the two planar spaces, so a feature copied from it
  stays refused over world-frame tracks until its author widens the set. The global
  template reads results only and declares every space. For a feature that reads only
  results the declaration sets only where the catalog lists it, since the step that
  reads the tracks is the one checked, and a feature that declares nothing is listed
  under every space.
- **Give `temporal_reach` as an int or `None`.** A function of the params and a
  `temporal_reach_by_option` are refused, because planning reads the reach without
  the class.
- **Type the params from a closed set.** Every field has a default and is one of:
  `bool`, `int`, `float`, `str` or `None`; a `Literal` of those; a `list`, a `tuple`
  (`tuple[T, ...]` or a fixed length) or a `dict` with `str` keys of these types; a
  union of them; a toolkit config model such as `PoseConfig`; or a model defined in the
  feature's file or a helper file from the same types, subclassing `DeclaredModel` or
  `NestedParams`. A reference
  to another run (`Result`, `ArtifactSpec`, a labels source) is refused, except the
  field `model` of a feature that fits ([below](#apply-a-fit-in-another-step)).
  Constraints (`gt`, `ge`, `lt`, `le`, `multiple_of`, `min_length`, `max_length`,
  `pattern`), `Declared` and `HASH_EXCLUDE` go at the top level of a field:
  `Annotated[list[str] | None, Declared(...)]`.
  `Optional[Annotated[list[str], Declared(...)]]` is refused. Describe a field with
  `Declared`, because `Field(description=...)` is refused, and give its examples there
  too, because `Field(examples=...)` is refused. `Field` takes a default, a
  default factory and the constraints above, and any other argument is refused.
- **Leave the params models plain.** No validator, serializer, computed field, alias,
  `model_config`, `model_post_init` or `__init__`, on `Params` or on a model it
  contains. Planning rebuilds the model from its fields alone, and each of these
  changes validation or the dump outside them.
- **A label is part of the source.** Adding a `descriptive_name` to a field in one of
  the definition's files makes a new version, as any edit does. A label inherited from a
  toolkit `Params` appears only in versions defined after the toolkit has it. A sidecar
  that records a label or examples, written or inherited, has format version 4 or later,
  which an older toolkit refuses.
- **Leave `focus_parameters` out.** A definition that sets it in one of its files is
  refused, because the model that planning rebuilds lacks the list. A list inherited
  from a toolkit `Params` is accepted and not recorded.
- **Subclass the toolkit's `Inputs`** with items of `TrackInput`, `Result` or both,
  and declare nothing on it but `_require` and `_track_input`. The per-sequence
  template declares `Inputs[TrackInput | Result]`, which reads raw tracks, another
  feature's output or both. `TrackInputs` is for a feature that needs the track frame
  (`X` and `Y`). A recipe refuses it after a feature that writes neither, such as
  `keypoint-kinematics`, so a definition that reads such a feature's columns declares
  `Inputs[TrackInput | Result]` or `Inputs[Result]`.

The class must also build as `MyFeature(MyFeature.Inputs(...), None)`, as the template
does.

### Extend a built-in feature

A definition can subclass a built-in feature and its `Params`, and add or override
fields, without repeating the parent's. A field that it overrides states its own
`Declared`, because planning does not see the parent's for it:

```python
from typing import Annotated

from mosaic.behavior.visualization_library.egocentric_crop import EgocentricCrop
from mosaic.core.params import Declared


class FilledHeadingCrop(EgocentricCrop):
    """Egocentric crops with a carried heading."""

    name = "filled-heading-crop"
    version = "1"

    class Params(EgocentricCrop.Params):
        fill_limit: Annotated[int, Declared("The frames a heading is carried.")] = 0
```

These built-in classes pass the checks when extended this way:

<!-- extensible built-ins -->
`ApproachAvoidance`, `AttentionTarget`, `BodyScaleFeature`, `EgocentricCrop`,
`FFGroups`, `FFGroupsMetrics`, `HeadingFeature`, `NearestNeighbor`,
`NearestNeighborDelta`, `PairFacing`, `PairPositionFeatures`, `PairSeriesCorrelation`,
`SequenceTagColumns`, `TrackSubsample`
<!-- end extensible built-ins -->

Every other built-in is refused, because the rules above apply to what a definition
inherits: a validator on its params or inputs, a param that refers to another run (a
model, templates, labels or another run's result), or a param type, default or
`temporal_reach` outside what a definition may declare. The findings of
`mosaic features define` name each one.

### Share code between definitions

A definition can be stored with helper files: Python files that the feature's file
imports by a relative import. Several features of a study can then be built on one
file that you keep once. For example, `excursions.py` holds a shared base:

```python
"""Shared base of the nest-excursion features."""

from mosaic.behavior.feature_library.feature_template__per_sequence import (
    MyPerSequenceFeature,
)
from mosaic.core.params import Params


class ExcursionFeature(MyPerSequenceFeature):
    """Reads the rows of an entry and leaves `measure` to the subclass."""

    class Params(Params):
        """No parameters."""

    def apply(self, df):
        return self.measure(df[df["speed"] > 0])
```

`outbound_speed.py` is one of the features built on it:

```python
from .excursions import ExcursionFeature


class OutboundSpeed(ExcursionFeature):
    """The speed of each animal on its way out."""

    name = "outbound-speed"
    version = "1"

    def measure(self, moving):
        return moving[["frame", "time", "id", "speed"]]
```

The example reads the column `speed`, which a track table does not have, so it runs on
the output of `speed-angvel`. Store the feature with its helper, repeating `--helper`
for each helper file, and run it:

```bash
mosaic features define outbound-speed outbound_speed.py \
    --helper excursions.py --manifest study/dataset.yaml
mosaic run -m study/dataset.yaml --feature speed-angvel
mosaic run -m study/dataset.yaml --feature def:outbound-speed \
    --inputs '[{"feature": "speed-angvel__from__tracks"}]'
```

From Python, `helpers` maps each helper's module name to the file's text or bytes. Here
`ds` is the open dataset:

```python
from pathlib import Path

from mosaic.core.pipeline.definitions.define import define_feature

_ = define_feature(
    ds,
    "outbound-speed",
    Path("outbound_speed.py").read_bytes(),
    helpers={"excursions": Path("excursions.py").read_bytes()},
)
```

The MCP server's `manage_dataset` takes one file. Store a definition with helpers
through the CLI or Python. The server then lists, plans and runs it like any other.

- **A helper holds any code the feature could hold:** functions, constants, a feature
  base class, a `Params` base, nested models, or a class whose instances `save_state`
  pickles. A whole feature can be a helper of another one that subclasses it. The
  [rules for the code](#rules-for-the-code) apply to helper files as to the feature's
  file. The definition's class stays in the feature's file.
- **A helper is named by its file.** `excursions.py` is the module `excursions`. A name
  is lowercase letters, digits and `_`, starts with a letter or with one `_` and a
  letter, has at most 64 characters and is not a Python keyword. Two helpers cannot
  share a name, and the feature's file cannot be its own helper.
- **Import a helper by a relative import,** `from .excursions import ExcursionFeature`
  or `from . import excursions`. A helper imports another helper the same way. Every
  other import is absolute. `from ..x` and `from .a.b` are refused.
- **Give exactly the helpers that are imported.** A relative import of a file that was
  not given is refused, and so is a helper that no chain of relative imports leads to
  from the feature's file. The check reads the code without running it, so a module
  name passed to `importlib.import_module` does not count.
- **Do not give a global of the feature's file the name of a helper.** Importing the
  helper, from any of the files, puts its module under that name.
- **Each version keeps a copy of its helpers.** Editing your file changes no stored
  version. Define the feature again to add a version with the new helper, which has new
  run ids, and do so for each feature built on it. Renaming, adding or removing a helper
  also makes a new version. Older versions keep their copy and their run ids. The
  [dataset's folder](../../dataset.md#dataset-folder-layout) holds the copies.

To see which stored versions use which helper file:

```bash
mosaic features helpers --manifest study/dataset.yaml
```

The features with one copy of a file are listed together, and each helper whose current
versions have different contents is named on standard error. `mosaic features list
--manifest` and `mosaic features describe def:outbound-speed --manifest` show the
helpers of a version too. From Python, `definition_helpers(ds)` in
`mosaic.core.pipeline.definitions.store` returns the same rows.

### Apply a fit in another step

A definition that sets `fits = True` can apply its own fit in a later step. Declare a
field named `model`, the one reference a definition may declare, and read the fit's
state from the run root that the step receives as `artifact_paths["model"]`:

```python
from mosaic.core.pipeline.types import DefinitionModel

class Params(Params):
    model: Annotated[DefinitionModel | None, Declared("The fit to apply.")] = None

def load_state(self, run_root, artifact_paths, dependency_lookups) -> bool:
    path = artifact_paths.get("model", run_root) / "model.joblib"
    ...
```

A recipe fits in one step and names that step as `model` in another:

```json
{"id": "fit", "type": "feature", "feature": "def:my-feature",
 "inputs": [{"step": "kinematics"}]},
{"id": "apply", "type": "feature", "feature": "def:my-feature",
 "inputs": [{"step": "kinematics"}], "params": {"model": {"step": "fit"}}}
```

- **A step given a `model` applies it and fits nothing.** A `load_state` that reads
  the state from `run_root` alone finds none, and the run is refused with
  `definition_model_refused` (reason `not_loaded`).
- **Params written by hand name the fit's `run_id`**, as `{"feature":
  "def.my-feature__from__<inputs>", "run_id": "<run id>"}`. The `feature` is the
  storage folder of the fit under `features/`, which names the fit's inputs. A fit over
  `keypoint-kinematics` stores under
  `def.my-feature__from__keypoint-kinematics__from__tracks`. A `model` without a run id
  is refused with `definition_model_missing` (reason `unpinned`), and its message and
  `detail.candidates` list the fits of this version. The reasons `missing` (no such
  run) and `unfitted` (the fit has not saved its state) share the code.
- **A fit of another version is refused** with `definition_model_refused` (reason
  `other_version`). Fit again with the current version, or pin the step to the version
  that fitted it as `def:my-feature@<digest>`. A `model` that names a run of another
  feature or a fit over other inputs is refused with `other_feature`, since an apply
  reads the same inputs as its fit. A run that applies a model itself is refused with
  `is_apply`.
- **Built-in features share these two codes.** A built-in's `model`, or the `init_from`
  of `sequence-classifier`, that leads to a run holding no model is refused with
  `definition_model_refused` (`is_apply`) or `definition_model_missing` (`unpinned`, or
  `unfitted` for a run whose `params.json` is gone or unreadable). `detail.name` is then
  the built-in's name. `unpinned` also refuses a built-in's `model` or `init_from`
  without a run id when the storage holds more than one fit
  ([naming a model](../../concepts/pipelines.md)). One fit is still taken.
- **`load_state` reads only the files `save_state` wrote.** Mosaic records a digest of
  those files with the fit, and each step records the digest of every fit its params
  reference, such as `model`. A fit written again under the same run id recomputes the
  entries of every step that reads it. A file that `fit` leaves in the run root is not
  covered.
- **`load_state` prepares a fit for an empty root.** A fit whose inputs changed is
  fitted again under its run id, and `load_state` is then offered an empty directory.
  Read what `fit` needs, such as templates or labels, and return `False`. A `load_state`
  that returns `True` for an empty directory loads its state from elsewhere, and the run
  raises `CannotFitAgain`.
- **A `fit` that writes into its run root takes it from `bind_run_root`.** Define
  `bind_run_root(self, run_root: Path)`. Mosaic calls it with the run's directory after
  `load_state` returns `False`. A `fit` that writes into the directory `load_state` was
  given raises `CannotFitAgain` when the run fits again.
- **A fit over some entries sets `scope_dependent = True`.** Its run id then names the
  entries it fit on. Without it, a fit over a subset has the run id of a fit over every
  entry, and whichever ran first is the fit both apply. A definition that fits from its
  stream declares `scope_dependent = True` to have its entries compared. A definition
  that declares it with `fits = False`, as `evaluate-labels` does, is treated the same
  way. Mosaic records the inputs of such a run, fits it again when they change and warns
  when a run predates the record.
- **A fit in a linked dataset** is read through the link, and an apply compares against
  it there.

### Trust

A definition is Python, run with every privilege of the process that runs a step naming
it: your account at a workstation, the server's under the MCP server, the worker's
identity on a queue. It runs outside any sandbox. The check at definition runs in a
child process, which keeps your session clean and isolates nothing else.

- Whoever can write a dataset's `feature_definitions/` folder runs code as whoever
  later runs a step naming `def:` on it. A recipe pinned to `def:<name>@<digest>`
  runs that version only, and one naming `def:<name>` runs whichever version is
  current when it is planned.
- Opening, listing, describing, validating and planning a dataset you received runs none
  of its code. Running or verifying (`mosaic pipeline verify`) a recipe that names a
  `def:` step does, and loads only that step's definition at its pinned version. Read
  `feature_definitions/<name>/<date>_<digest>.py` and every file in the
  `<date>_<digest>/` folder beside it first. `mosaic features list --manifest` shows the
  digest.
- Your CLI and Python calls run without a flag, because you already run code as
  yourself. The MCP server runs definitions only when its operator
  [allows them](../../agents.md#feature-definitions).

## Determinism

Identical parameters and inputs must produce an identical `run_id` and identical
output. No unseeded random state, no iteration order that depends on a dict built
from a filesystem walk, no wall-clock in the output. The cache is only trustworthy
because this holds.

## Write it out with `run_feature`

Never write into `features/` by hand. `run_feature` owns the output layout, the index
row and the `run_id` registration, and a side-loaded file desynchronizes all three.
