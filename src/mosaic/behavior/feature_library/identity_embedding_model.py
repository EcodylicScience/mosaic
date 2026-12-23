"""GlobalIdentityEmbedding feature.

Sibling of
:class:`~mosaic.behavior.feature_library.identity_model.GlobalIdentityModel`
that uses any timm-resolvable image backbone as a frozen embedding
extractor and keeps one prototype per identity, the mean of its training
crops' embeddings. The exported network scores a crop by cosine-similarity
k-NN against those prototypes; this feature scores nothing. Nothing is
trained, so there is no per-animal training cycle -- ``fit()`` only computes
prototypes.

Choosing between this and ``global-identity-dinov2-temporal``: this one trains
nothing and embeds **single frames**, so it is a training-free baseline
fitted in one pass. That one trains a small head on **clips**, so it
can learn identity cues that only appear over time (gait, posture dynamics) and
needs a training cycle. Run the cheap one first.

Mosaic distributes no model weights. Whatever ``model_name`` names is fetched
at run time under its own license -- see
:mod:`mosaic.behavior.model_library.identity_embedding`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, ClassVar, TypedDict, final

import joblib
import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.behavior.model_library.identity_embedding import DEFAULT_MODEL_NAME
from mosaic.behavior.model_library.timm_backbone import TIMM
from mosaic.core.pipeline.column_contract import Provides, Requirement
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputRequire,
    Inputs,
    InputStream,
    JoblibArtifact,
    JoblibLoadSpec,
    Result,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared, Params
from mosaic.core.spaces import TrackSpace
from mosaic.optional_dependency import Prerequisite

from ._identity_model_descriptions import (
    CHANNELS_DESCRIPTION,
    CROP_IMAGES_CAUSES,
    CROP_ROOT_DESCRIPTION,
    GROUP_AS_IDENTITY_DESCRIPTION,
    IDENTITIES_DESCRIPTION,
    WEIGHTS_NAME_DESCRIPTION,
)
from .helpers import write_bundle
from .named_model import named_model_file
from .registry import register_feature

# --- Model artifact ---

# The exported weights are a torch ``.pth``, and an ArtifactSpec can only load
# npz / parquet / joblib -- so the referencable artifact is this joblib sidecar,
# written beside the checkpoint and naming it. Same shape as
# ``lightning_action_feature``. The name is fixed rather than derived from
# ``weights_name`` because dependency resolution globs it, and the run root also
# holds ``identity_names.joblib`` and ``training_history.joblib``.
_BUNDLE_NAME = "identity_embedding_model.joblib"


class EmbeddingIdentityBundle(TypedDict):
    """Sidecar naming the exported embedding-identity checkpoint.

    Attributes:
        weights: Checkpoint filename, relative to the bundle's directory.
        identity_names: Class order the checkpoint was exported with.
        version: Feature version that wrote the bundle.
    """

    weights: str
    identity_names: list[str]
    version: str


class EmbeddingIdentityArtifact(JoblibArtifact[EmbeddingIdentityBundle]):
    """Fitted embedding-identity bundle (identity_embedding_model.joblib)."""

    feature: str = "global-identity-embedding"
    pattern: str = _BUNDLE_NAME
    load: JoblibLoadSpec = Field(default_factory=JoblibLoadSpec)


# --- Feature class ---

_MODEL_DESCRIPTION = (
    "A pre-fitted EmbeddingIdentityArtifact to load, such as a fit step "
    "scoped to the training groups. Unset, the model fits from the crops "
    "named by identities or group_as_identity over the entries in scope. Set, "
    "nothing is fitted, the entries in scope leave the run id, and a model "
    "that cannot be found is refused."
)

_MODEL_NAME_DESCRIPTION = (
    "A bare timm architecture tag or a Hugging Face hub id naming the "
    "frozen embedding backbone. Mosaic ships no weights, and whatever "
    "this names downloads at run time under its own license."
)

_IMAGE_SIZE_DESCRIPTION = (
    "The crop resize target as (height, width). Unset, this follows "
    "the backbone's declared input size."
)

_BATCH_SIZE_DESCRIPTION = "The embedding batch size."

_MAX_IMAGES_PER_IDENTITY_DESCRIPTION = "The cap on training crops kept per identity."


@final
@register_feature
class GlobalIdentityEmbedding:
    """Fit an identity model from frozen backbone embeddings + k-NN.

    Takes EgocentricCrop output as input, cut with ``output_mode`` ``"frames"``
    or ``"both"``, and reads the crop images from ``crop_root``. Each identity
    is specified as a mapping of identity names to lists of sequences
    containing that individual alone. Computes a prototype embedding per
    identity from the training crops and exports them. The run's per-entry
    output is its input, unchanged: this feature predicts no identity.

    Example::

        ego_result = dataset.run_feature(
            EgocentricCrop(params={"output_mode": "frames"})
        )
        crop_root = (
            dataset.get_root("features") / ego_result.feature / ego_result.run_id
        )

        # The default backbone: MIT-licensed, commercially usable.
        identity_model = GlobalIdentityEmbedding(
            Inputs((ego_result,)),
            params={
                "identities": {
                    "mouse_A": ["cage1/day1_mouseA_alone"],
                    "mouse_B": ["cage1/day1_mouseB_alone"],
                    "mouse_C": ["cage1/day2_mouseC_alone"],
                    "mouse_D": ["cage1/day1_mouseD_alone"],
                },
                "crop_root": str(crop_root),
            },
        )
        result = dataset.run_feature(identity_model)

        # Wildlife-pretrained weights instead: markedly stronger for animal
        # re-identification, and CC-BY-NC-4.0, so not for commercial use.
        academic = GlobalIdentityEmbedding(
            Inputs((ego_result,)),
            params={
                "identities": {...},
                "crop_root": str(crop_root),
                "model_name": "BVRA/MegaDescriptor-L-384",
            },
        )

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.identity_embedding_model.GlobalIdentityEmbedding.Params`.
    """

    category = "global"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    # Learns from its inputs. ``__init__`` clears this and ``scope_dependent`` for a
    # run given a model, which loads it and fits nothing.
    fits = True
    # The backbone runs on the best device under `device="auto"`, CUDA first.
    resource_class = "gpu"
    fitted_model_fields = ("model",)
    name: str = "global-identity-embedding"
    version: str = "0.1"
    parallelizable = False
    # fit() reads the ambient stream -- both to discover the label set under
    # group_as_identity and to collect the training crops -- so the scope IS the
    # training set and belongs in the identifier (P2f). An inference run pins
    # ``model`` instead and carries its training set by reference, so fit and
    # apply are two runs with two identifiers rather than one that silently
    # reuses a network fitted on a narrower scope. ``__init__`` clears this for
    # that run: it hashes the model and no scope, and passes its input through.
    scope_dependent = True
    relates: RelatesLevel = "none"
    accepts_overlap = (
        False  # trains per entry; a neighbour's rows carry another entry's labels
    )
    consumed_roots: tuple[str, ...] = ()
    prerequisites: tuple[Prerequisite, ...] = (TIMM,)
    emits: EmitsLevel = "as-input"
    follows_ids: bool = True
    # The fit reads crop images cut in pixels, so the catalog does not list it
    # under world_m.
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset({"image_px", "plane_cm"})
    # Fit reads crop images from disk, and apply returns its input unchanged.
    requires: ClassVar[tuple[Requirement, ...]] = ()
    provides: ClassVar[Provides] = Provides(passthrough=True)
    ModelArtifact = EmbeddingIdentityArtifact

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "any"

    class Params(Params):
        """Embedding-identity model parameters."""

        # Pre-fitted model reference: when set (and resolvable), fit is skipped.
        model: Annotated[
            EmbeddingIdentityArtifact | None,
            Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use"),
        ] = None

        # Primary: explicit identity -> sequences mapping
        identities: Annotated[
            dict[str, list[str]] | None,
            Declared(
                IDENTITIES_DESCRIPTION, descriptive_name="Entries of each identity"
            ),
        ] = None
        # Convenience shortcut: treat each group as one identity
        group_as_identity: Annotated[
            bool,
            Declared(
                GROUP_AS_IDENTITY_DESCRIPTION,
                descriptive_name="Use groups as identities",
            ),
        ] = False

        # Backbone selection. Changing ``model_name`` is a licensing decision as
        # well as an accuracy one -- see the class docstring.
        model_name: Annotated[
            str, Declared(_MODEL_NAME_DESCRIPTION, descriptive_name="Backbone network")
        ] = DEFAULT_MODEL_NAME
        # None means follow the backbone's declared input size.
        image_size: Annotated[
            tuple[int, int] | None,
            Declared(
                _IMAGE_SIZE_DESCRIPTION, unit="px", descriptive_name="Model input size"
            ),
        ] = None
        channels: Annotated[
            int,
            Declared(
                CHANNELS_DESCRIPTION,
                examples=[1, 3],
                descriptive_name="Number of image channels",
            ),
        ] = 3

        # Inference
        batch_size: Annotated[
            int, Declared(_BATCH_SIZE_DESCRIPTION, descriptive_name="Batch size")
        ] = Field(default=32, ge=1)

        # Sampling
        max_images_per_identity: Annotated[
            int,
            Declared(
                _MAX_IMAGES_PER_IDENTITY_DESCRIPTION,
                descriptive_name="Maximum crops per identity",
            ),
        ] = Field(default=2000, ge=1)

        # Export
        weights_name: Annotated[
            str,
            Declared(WEIGHTS_NAME_DESCRIPTION, descriptive_name="Checkpoint file name"),
        ] = "identity_embedding"

        # The EgocentricCrop run's directory. Fitting needs it.
        crop_root: Annotated[
            str | None,
            Declared(
                CROP_ROOT_DESCRIPTION, descriptive_name="Folder of egocentric crops"
            ),
        ] = None

    def __init__(
        self,
        inputs: GlobalIdentityEmbedding.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        # A run given a model loads it and learns nothing: a held-out group may be
        # in its scope, and the scope is not part of what the run is.
        self.scope_dependent = self.params.model is None
        self.fits = self.params.model is None

        self._network: object | None = None
        self._history: dict[str, list[float]] | None = None
        self._identity_names: list[str] | None = None

    # --- Feature protocol ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        from mosaic.behavior.model_library.identity_embedding import (
            EmbeddingIdentityNetwork,
        )

        self._network = None
        self._history = None
        self._identity_names = None

        # Branch 1: this run's own cached checkpoint.
        cached_path = run_root / f"{self.params.weights_name}.pth"
        if cached_path.exists():
            self._network = EmbeddingIdentityNetwork.from_checkpoint(cached_path)
            history_path = run_root / "training_history.joblib"
            if history_path.exists():
                self._history = joblib.load(history_path)
            names_path = run_root / "identity_names.joblib"
            if names_path.exists():
                self._identity_names = joblib.load(names_path)
            return True

        # Branch 2: a pre-fitted model pinned in params. The checkpoint name
        # comes from the bundle, never from self.params -- an inference run's
        # weights_name need not match the training run's.
        # A model that was named and is not there is refused: fitting in its place
        # would store a network of this scope under an id that names the missing one.
        if self.params.model is not None:
            bundle_path = named_model_file(self.name, self.params.model, artifact_paths)
            bundle = self.params.model.from_path(bundle_path)
            self._network = EmbeddingIdentityNetwork.from_checkpoint(
                bundle_path.parent / bundle["weights"]
            )
            self._identity_names = list(bundle["identity_names"])
            return True

        return False

    def fit(self, inputs: InputStream) -> None:
        from mosaic.behavior.model_library.identity_common import (
            build_label_mapping,
            load_crop_frames,
        )
        from mosaic.behavior.model_library.identity_embedding import (
            EmbeddingIdentityNetwork,
        )

        p = self.params

        seq_to_label, identity_names = build_label_mapping(p, inputs)
        self._identity_names = identity_names
        num_classes = len(identity_names)

        if num_classes < 2:
            msg = (
                f"[identity-embedding] Need at least 2 identities, "
                f"got {num_classes}: {identity_names}"
            )
            raise ValueError(msg)

        print(
            f"[identity-embedding] training with {num_classes} identities: "
            f"{identity_names}",
            file=sys.stderr,
        )

        # Collect images per identity
        all_images: dict[int, list[np.ndarray]] = {i: [] for i in range(num_classes)}
        for entry_key, df in inputs():
            label = seq_to_label.get(entry_key)
            if label is None:
                continue
            frames = load_crop_frames(
                entry_key,
                df,
                crop_root=p.crop_root,
                channels=p.channels,
                max_frames=p.max_images_per_identity,
            )
            if frames:
                all_images[label].extend(frames)

        # Cap per-identity and report counts
        images_list: list[np.ndarray] = []
        labels_list: list[int] = []
        for label_idx in range(num_classes):
            imgs = all_images[label_idx]
            if not imgs:
                print(
                    f"[identity-embedding] WARNING: no images for "
                    f"{identity_names[label_idx]}",
                    file=sys.stderr,
                )
                continue
            if len(imgs) > p.max_images_per_identity:
                rng = np.random.default_rng(42)
                indices = rng.choice(
                    len(imgs), p.max_images_per_identity, replace=False
                )
                imgs = [imgs[i] for i in indices]
            print(
                f"[identity-embedding]   {identity_names[label_idx]}: "
                f"{len(imgs)} images",
                file=sys.stderr,
            )
            images_list.extend(imgs)
            labels_list.extend([label_idx] * len(imgs))

        if not images_list:
            msg = (
                f"[identity-embedding] No images collected from "
                f"crop_root={p.crop_root!r}. {CROP_IMAGES_CAUSES}"
            )
            raise RuntimeError(msg)

        # Crops go to the network at their stored size. The network resizes once,
        # to whatever the backbone declares -- resizing here as well would
        # resample twice, and with ``image_size`` free to follow the backbone
        # this layer no longer knows the target.
        images_arr = np.stack(images_list, axis=0)
        labels_arr = np.array(labels_list, dtype=np.int64)

        # Hold out a small validation slice for top-1 reporting
        val_images: np.ndarray | None = None
        val_labels: np.ndarray | None = None
        if len(images_arr) > 10 * num_classes:
            rng = np.random.default_rng(42)
            n = len(images_arr)
            n_val = max(num_classes, int(n * 0.1))
            perm = rng.permutation(n)
            val_idx = perm[:n_val]
            train_idx = perm[n_val:]
            val_images = images_arr[val_idx]
            val_labels = labels_arr[val_idx]
            images_arr = images_arr[train_idx]
            labels_arr = labels_arr[train_idx]

        self._network = EmbeddingIdentityNetwork(
            model_name=p.model_name,
            image_size=p.image_size,
        )
        self._history = self._network.fit(
            images_arr,
            labels_arr,
            val_images=val_images,
            val_labels=val_labels,
            num_classes=num_classes,
            batch_size=p.batch_size,
        )
        # Stash identity names on the network for checkpoint export.
        self._network._identity_names = identity_names  # pyright: ignore[reportPrivateUsage]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Passthrough -- the fitted model is the output, and nothing applies it yet."""
        return df

    def save_state(self, run_root: Path) -> None:
        from mosaic.behavior.model_library.identity_embedding import (
            EmbeddingIdentityNetwork,
        )

        if self._network is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)

        weights_name = f"{self.params.weights_name}.pth"
        if isinstance(self._network, EmbeddingIdentityNetwork):
            # The sidecar a later run references as ``model``. Written here so
            # this run's output is loadable as the next run's pre-fitted model.
            bundle: EmbeddingIdentityBundle = {
                "weights": weights_name,
                "identity_names": list(self._identity_names or ()),
                "version": self.version,
            }
            write_bundle(run_root / _BUNDLE_NAME, bundle)

        if self._history is not None:
            write_bundle(run_root / "training_history.joblib", self._history)

        if self._identity_names is not None:
            write_bundle(run_root / "identity_names.joblib", self._identity_names)

        # The checkpoint goes last: its presence is what ``load_state`` tests for.
        if isinstance(self._network, EmbeddingIdentityNetwork):
            self._network.export_checkpoint(run_root / weights_name)
