"""Pipeline visualization — text tree and minimal slide-friendly diagram.

Two entry points, both also surfaced as ``Pipeline.show_text()`` and
``Pipeline.show()`` methods:

- :func:`show_pipeline_tree` — ASCII indented tree (notebook-friendly).
- :func:`show_pipeline_diagram` — colored hierarchical-text matplotlib
  figure (slide-friendly; saves to PNG/PDF via ``save_path=``).

Categories control color coding in the diagram. Resolution order:

1. ``category_map={step_name: 'category'}`` passed to the call (highest priority)
2. ``feature_cls.category`` class attribute (preferred; declared by the feature)
3. Built-in registry :data:`_DEFAULT_CLASS_TO_CATEGORY` — safety net for any
   feature that doesn't declare ``category`` directly
4. ``'other'`` fallback

Built-in category names: ``per-frame``, ``summary``, ``tag``, ``global``,
``media``, ``callback``, ``other``. New categories may be introduced ad-hoc by
passing ``category_colors={'my_cat': '#hex'}``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .pipeline import CallbackStep, FeatureStep

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from .graph import Recipe
    from .pipeline import Pipeline


# ---------------------------------------------------------------------------
# Category palette and registry
# ---------------------------------------------------------------------------

_CAT_COLORS = {
    "per-frame": "#0d6efd",  # blue   — time-resolved features
    "summary": "#6f42c1",  # purple — per-id collapses
    "tag": "#fd7e14",  # orange — id label columns
    "global": "#20c997",  # teal   — fit-then-apply / templates / models
    "media": "#e83e8c",  # pink   — crops and clips other features read
    "callback": "#adb5bd",  # light  — orchestration
    "op": "#6c757d",  # gray   — an op of a recipe, named by its kind
    "other": "#495057",
}

# Fallback registry for built-in feature classes that don't declare a
# `category` attribute. The class attribute is the source of truth; this
# table is a safety net for classes that haven't opted in yet.
_DEFAULT_CLASS_TO_CATEGORY = {
    "TrajectorySmooth": "per-frame",
    "FFGroups": "per-frame",
    "NearestNeighbor": "per-frame",
    "SpeedAngvel": "per-frame",
    "NearestNeighborDelta": "per-frame",
    "PairEgocentricFeatures": "per-frame",
    "PairWavelet": "per-frame",
    "ApproachAvoidance": "per-frame",
    "TemporalStackingFeature": "per-frame",
    "FFGroupsMetrics": "summary",
    "NearestNeighborDeltaBins": "summary",
    "IdTagColumns": "tag",
    "ExtractTemplates": "global",
    "ExtractLabeledTemplates": "global",
    "GlobalScaler": "global",
    "GlobalTSNE": "global",
    "GlobalKMeansClustering": "global",
    "GlobalWardClustering": "global",
    "ArHmmFeature": "global",
    "KpmsFeature": "global",
    "XgboostFeature": "global",
    "GlobalIdentityModel": "global",
    "LightningActionFeature": "global",
}


def _category_of_class(cls: type) -> str:
    """A feature class's category: its declared attribute, the registry, 'other'."""
    declared = getattr(cls, "category", None)
    if isinstance(declared, str) and declared:
        return declared
    return _DEFAULT_CLASS_TO_CATEGORY.get(cls.__name__, "other")


def _resolve_category(step, category_map: dict[str, str] | None) -> str:
    """Resolve a step's category via override → class attr → registry → 'other'."""
    if isinstance(step, CallbackStep):
        return "callback"
    if category_map and step.name in category_map:
        return category_map[step.name]
    return _category_of_class(step.feature_cls)


# ---------------------------------------------------------------------------
# Shared traversal
# ---------------------------------------------------------------------------

_ROOT = object()
"""The implicit parent of every top-level step. No step name can equal it."""


@dataclass(frozen=True)
class _Node:
    """One drawn step: its name, the steps it reads and how it is colored."""

    name: str
    parents: list[str]
    is_callback: bool
    category: str
    detail: str | None
    """What the step runs, a feature class name or a feature slug or an op kind."""


def _tree_rows(nodes: list[_Node]) -> list[dict[str, Any]]:
    """Flatten *nodes* into ordered row dicts (depth, level, category, parents, ...).

    A node's first parent is its tree parent and a node with none hangs from the
    implicit root. Each row carries everything both renderers need; pure data so
    it's cheap to call and easy to test.
    """
    nodes_by_name = {node.name: node for node in nodes}
    primary = {n.name: n.parents[0] if n.parents else _ROOT for n in nodes}
    children = defaultdict(list)
    for node in nodes:
        children[primary[node.name]].append(node.name)

    levels: dict[str, int] = {}

    def _lv(n, stk=None):
        if n in levels:
            return levels[n]
        stk = stk or set()
        if n in stk:
            return 0
        stk.add(n)
        levels[n] = max((_lv(p, stk) for p in nodes_by_name[n].parents), default=-1) + 1
        return levels[n]

    for node in nodes:
        _lv(node.name)

    rows: list[dict] = []

    def _walk(parent, depth):
        for kid in children.get(parent, []):
            node = nodes_by_name[kid]
            rows.append(
                {
                    "name": kid,
                    "depth": depth,
                    "level": levels[kid],
                    "parents": node.parents,
                    "extras": node.parents[1:],
                    "is_callback": node.is_callback,
                    "category": node.category,
                    "detail": node.detail,
                }
            )
            _walk(kid, depth + 1)

    _walk(_ROOT, 0)
    return rows


def _pipeline_rows(
    pipe: "Pipeline",
    *,
    stop_at: str | None = None,
    include_stop: bool = True,
    category_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Walk pipe → ordered row dicts (see :func:`_tree_rows`)."""
    all_names = [s.name for s in pipe.steps]
    keep = set(all_names)
    if stop_at is not None:
        if stop_at not in keep:
            msg = f"stop_at={stop_at!r} not in pipeline. Available: {all_names}"
            raise ValueError(msg)
        keep = pipe._upstream_of(stop_at)  # noqa: SLF001
        if not include_stop:
            keep -= {stop_at}

    nodes = []
    for step in pipe.steps:
        if step.name not in keep:
            continue
        refs = step.input_names if isinstance(step, FeatureStep) else step.depends_on
        nodes.append(
            _Node(
                name=step.name,
                parents=[p for p in refs if p in keep],
                is_callback=isinstance(step, CallbackStep),
                category=_resolve_category(step, category_map),
                detail=(
                    step.feature_cls.__name__ if isinstance(step, FeatureStep) else None
                ),
            )
        )
    return _tree_rows(nodes)


# ---------------------------------------------------------------------------
# Text tree (ASCII)
# ---------------------------------------------------------------------------


def show_pipeline_tree(
    pipe: "Pipeline",
    *,
    highlight: str | list[str] | None = None,
    stop_at: str | None = None,
    include_stop: bool = True,
    show_extras: bool = True,
    show_feature_class: bool = False,
    root_label: str = "tracks",
    return_string: bool = False,
) -> str | None:
    """Print a Pipeline as an ASCII tree.

    The DAG is flattened by giving each node its first parent as the
    tree parent; any additional parents are noted inline with
    "← name1, name2". Callback steps are shown in [brackets].

    Args:
        pipe: The pipeline to print.
        highlight: Step name(s) to mark with ★.
        stop_at: Show only this focal step and its transitive ancestors. Sibling
            branches and downstream steps are hidden.
        include_stop: If False, also drop the focal step itself (show ancestors only).
        show_extras: Show additional parents inline as "← p1, p2".
        show_feature_class: Append "(FeatureClass)" after the step name.
        root_label: Text of the first line, standing for the implicit root above
            all top-level steps. A step may carry the same name.
        return_string: Return the rendered text instead of printing it.
    """
    highlights = set(
        [highlight]
        if isinstance(highlight, str)
        else list(highlight)
        if highlight
        else []
    )

    all_names = [s.name for s in pipe.steps]
    keep = set(all_names)
    if stop_at is not None:
        if stop_at not in keep:
            msg = f"stop_at={stop_at!r} not in pipeline. Available: {all_names}"
            raise ValueError(msg)
        keep = pipe._upstream_of(stop_at)  # noqa: SLF001
        if not include_stop:
            keep -= {stop_at}

    steps_by_name = {s.name: s for s in pipe.steps}

    def _parents(step):
        refs = step.input_names if isinstance(step, FeatureStep) else step.depends_on
        return [p for p in refs if p in keep]

    primary, extras = {}, {}
    for step in pipe.steps:
        if step.name not in keep:
            continue
        ps = _parents(step)
        primary[step.name] = ps[0] if ps else _ROOT
        extras[step.name] = ps[1:]

    children = defaultdict(list)
    for step in pipe.steps:
        if step.name in keep:
            children[primary[step.name]].append(step.name)

    def _format(name):
        step = steps_by_name[name]
        text = f"[{name}]" if isinstance(step, CallbackStep) else name
        if show_feature_class and isinstance(step, FeatureStep):
            text += f" ({step.feature_cls.__name__})"
        if name in highlights:
            text = f"★ {text} ★"
        if show_extras and extras.get(name):
            text += f"  ← {', '.join(extras[name])}"
        return text

    lines = [root_label]

    def _walk(parent, prefix):
        kids = children.get(parent, [])
        for i, kid in enumerate(kids):
            last = i == len(kids) - 1
            lines.append(f"{prefix}{'└─ ' if last else '├─ '}{_format(kid)}")
            _walk(kid, prefix + ("   " if last else "│  "))

    _walk(_ROOT, "")

    text = "\n".join(lines)
    if return_string:
        return text
    print(text)
    return None


# ---------------------------------------------------------------------------
# Image diagram (Option A — colored hierarchical text)
# ---------------------------------------------------------------------------


def _check_show_inputs(show_inputs: str) -> None:
    if show_inputs not in ("off", "extras", "all"):
        msg = f"show_inputs must be 'off', 'extras', or 'all'; got {show_inputs!r}"
        raise ValueError(msg)


def _auto_figsize(
    row_count: int, width: float, row_height: float
) -> tuple[float, float]:
    """The figure size, in inches, that fits *row_count* rows."""
    return (width, max(2.5, row_height * (row_count + 3)))


def _draw_rows(
    ax: "Axes",
    rows: list[dict[str, Any]],
    *,
    highlight: str | list[str] | None,
    category_colors: dict[str, str] | None,
    title: str | None,
    width: float,
    indent_unit: float,
    show_feature_class: bool,
    show_inputs: str,
    root_label: str,
) -> None:
    """Draw *rows* on *ax* as colored indented text with a category legend."""
    cat_colors = {**_CAT_COLORS, **(category_colors or {})}
    hi = set(
        [highlight]
        if isinstance(highlight, str)
        else list(highlight)
        if highlight
        else []
    )

    n = len(rows)
    ax.set_xlim(0, width)
    ax.set_ylim(-n - 2, 1.2)
    ax.axis("off")

    ax.text(
        0.1, 0.5, root_label, fontsize=10, color="#888", style="italic", va="center"
    )

    # 1 data unit ≈ 1 inch (xlim=(0,width); figsize width = width)
    def _tw(s, fs):
        return len(s) * 0.55 * fs / 72

    for i, r in enumerate(rows):
        y = -(i + 0.5)
        color = cat_colors.get(r["category"], cat_colors["other"])
        x = 0.3 + r["depth"] * indent_unit
        text = f"[{r['name']}]" if r["is_callback"] else r["name"]
        is_h = r["name"] in hi
        name_fs = 12 if is_h else 11
        ax.text(
            x,
            y,
            text,
            fontsize=name_fs,
            fontweight="bold" if is_h else "normal",
            color=color,
            va="center",
            bbox=(
                dict(boxstyle="round,pad=0.2", facecolor="#fff3cd", edgecolor="none")
                if is_h
                else None
            ),
        )
        cursor = x + _tw(text, name_fs) + 0.18

        if show_feature_class and r["detail"]:
            cls_str = f"({r['detail']})"
            ax.text(
                cursor,
                y,
                cls_str,
                fontsize=9,
                color="#888",
                style="italic",
                va="center",
            )
            cursor += _tw(cls_str, 9) + 0.22

        if show_inputs != "off":
            ps = r["parents"] if show_inputs == "all" else r["extras"]
            if ps:
                in_str = "← " + ", ".join(ps)
                ax.text(cursor, y, in_str, fontsize=8, color="#aaa", va="center")

    # Inline category legend at bottom
    used = list(dict.fromkeys(r["category"] for r in rows))
    legend_y = -(n + 1.2)
    x_cursor = 0.3
    for c in used:
        col = cat_colors.get(c, cat_colors["other"])
        ax.text(x_cursor, legend_y, "■", fontsize=10, color=col, va="center")
        ax.text(x_cursor + 0.18, legend_y, c, fontsize=8, color="#444", va="center")
        x_cursor += len(c) * 0.11 + 0.5

    if title:
        ax.set_title(title, fontsize=12, loc="left", pad=8)


def show_pipeline_diagram(
    pipe: "Pipeline",
    *,
    highlight: str | list[str] | None = None,
    stop_at: str | None = None,
    include_stop: bool = True,
    category_map: dict[str, str] | None = None,
    category_colors: dict[str, str] | None = None,
    title: str | None = None,
    save_path: str | None = None,
    figsize: tuple[float, float] | None = None,
    row_height: float = 0.32,
    indent_unit: float = 0.45,
    width: float = 6,
    show_feature_class: bool = False,
    show_inputs: str = "off",
    root_label: str = "tracks",
    return_fig: bool = False,
) -> tuple[Figure, Axes] | None:
    """Render a Pipeline as a slide-friendly colored hierarchical-text figure.

    Each step is one row; step names are colored by category, indented by
    tree depth. The result saves cleanly to vector PDF for embedding in
    Keynote / PowerPoint.

    Args:
        pipe: The pipeline to draw.
        highlight: Step name(s) to emphasize (bold + soft yellow background).
        stop_at: Show only this focal step and its transitive ancestors. Sibling
            branches and downstream steps are hidden.
        include_stop: If False, also drop the focal step itself (show ancestors only).
        category_map: ``{step_name: category}`` overrides class-based detection.
        category_colors: ``{category: '#hex'}`` extends or overrides the default
            palette.
        title: Figure title (left-aligned).
        save_path: Save the figure to this path. ``.pdf`` for vector graphics
            suitable for slides; ``.png`` also works.
        figsize: ``(width, height)`` in inches. Auto-sized if omitted.
        row_height, indent_unit, width: Layout knobs. Bump ``width`` if step names +
            class + inputs overflow.
        show_feature_class: Append ``(FeatureClass)`` in muted small italic after each
            name.
        show_inputs: One of ``"off"``, ``"extras"`` and ``"all"``. Append
            ``← p1, p2`` in muted small text after each name.

            - ``"off"``    : no inputs shown (default)
            - ``"extras"`` : parents beyond the first (primary parent is
              implicit from indentation; matches :func:`show_pipeline_tree`)
            - ``"all"``    : every parent
        root_label: Text of the implicit root above all top-level steps. A step
            may carry the same name.
        return_fig: Return ``(fig, ax)`` instead of calling ``plt.show()``.
    """
    import matplotlib.pyplot as plt

    _check_show_inputs(show_inputs)
    rows = _pipeline_rows(
        pipe, stop_at=stop_at, include_stop=include_stop, category_map=category_map
    )
    if figsize is None:
        figsize = _auto_figsize(len(rows), width, row_height)
    fig, ax = plt.subplots(figsize=figsize)
    _draw_rows(
        ax,
        rows,
        highlight=highlight,
        category_colors=category_colors,
        title=title,
        width=width,
        indent_unit=indent_unit,
        show_feature_class=show_feature_class,
        show_inputs=show_inputs,
        root_label=root_label,
    )

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=200)

    if return_fig:
        return fig, ax
    plt.show()
    return None


def _recipe_nodes(recipe: "Recipe") -> list[_Node]:
    """The steps of *recipe* in dependency order, each with the steps it reads.

    A feature step is colored by its registered class's category and named by its
    feature slug. An op step is named by its kind. A slug that names no
    registered class, such as a ``def:`` definition, is colored ``other``: the
    drawing imports no feature definition. A pin after ``@`` is dropped before the
    lookup and kept in the name.
    """
    from .definitions.store import is_definition_slug
    from .graph import parents_of, topological_order
    from .graph.resolve import feature_class_for_slug

    nodes = []
    for step in topological_order(recipe):
        parents = list(parents_of(recipe, step.id))
        if step.type == "op":
            nodes.append(_Node(step.id, parents, False, "op", step.kind))
            continue
        cls = (
            None
            if is_definition_slug(step.feature)
            else feature_class_for_slug(step.feature.partition("@")[0])
        )
        category = "other" if cls is None else _category_of_class(cls)
        nodes.append(_Node(step.id, parents, False, category, step.feature))
    return nodes


def show_recipe_diagram(
    recipe: "Recipe",
    *,
    save_path: Path | str | None = None,
    title: str | None = None,
    width: float = 7,
    row_height: float = 0.32,
    indent_unit: float = 0.45,
) -> Figure:
    """Draw a parsed recipe as a colored indented tree and return the figure.

    Same layout as :func:`show_pipeline_diagram`, from a recipe instead of a live
    pipeline. Each step is a row named by its id with its feature slug or op kind
    beside it, below the first step it reads. A step that reads others lists the
    rest after an arrow. The root is labeled ``dataset tracks``, which no
    step's place in the tree depends on. Draws with matplotlib's non-interactive
    figure class, so nothing opens a window and no dataset is touched.

    Args:
        recipe: The parsed recipe to draw.
        save_path: Save the figure here. The suffix picks the format, ``.png``
            for an image and ``.pdf`` for vector graphics.
        title: Figure title (left-aligned).
        width: Figure width in inches. Bump it if names overflow.
        row_height: Height of one row in inches.
        indent_unit: Indent per tree level in inches.

    Raises:
        RecipeCycle: The recipe has a cycle.
    """
    from matplotlib.figure import Figure as MatplotlibFigure

    rows = _tree_rows(_recipe_nodes(recipe))
    fig = MatplotlibFigure(figsize=_auto_figsize(len(rows), width, row_height))
    _draw_rows(
        fig.subplots(),
        rows,
        highlight=None,
        category_colors=None,
        title=title,
        width=width,
        indent_unit=indent_unit,
        show_feature_class=True,
        show_inputs="extras",
        root_label="dataset tracks",
    )
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
    return fig
