"""Export a :class:`FamilyTreeView` scene to PNG, JPG or SVG.

The whole scene is rendered (not just the viewport), every pending photo is
loaded first, the interactive selection and focus (root) highlights are
removed, and collapse badges are shown only when asked for (``family-tree-image-export`` spec).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter

log = logging.getLogger(__name__)

FORMATS = ("png", "jpg", "svg")


def export_scene(
    view,
    path: str | Path,
    fmt: Optional[str] = None,
    *,
    scale: float = 1.0,
    quality: int = 90,
    show_markers: bool = False,
    progress: Optional[Callable[[int, int], None]] = None,
    legend: bool = False,
    include_health: bool = False,
    include_birth_events: bool = False,
) -> Path:
    """Render *view*'s whole scene to *path*; returns the written path.

    ``fmt`` defaults to the file suffix. ``scale`` multiplies the pixel size of
    PNG/JPG output (SVG is vector, but its photos are embedded at box size).
    ``legend`` adds the legend box below the chart. Health markings are only
    exported with ``include_health`` (off by default), independent of the
    screen: when the two differ the chart is redrawn for the export and
    restored afterwards (add-genogram-health-markings).
    """
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in FORMATS:
        raise ValueError(f"unsupported export format: {fmt!r}")

    selected = view._selected_id
    focus = view._focus_id
    markers = view._show_markers
    screen_opts = view.render_options()
    graph = getattr(view, "_source_graph", None) or view._graph
    export_opts = replace(screen_opts, show_health=bool(include_health),
                          show_birth_events=bool(include_birth_events))
    redraw = graph is not None and export_opts != screen_opts
    scroll = (view.horizontalScrollBar().value(), view.verticalScrollBar().value())
    if redraw:
        if include_health and not getattr(graph, "conditions", None):
            _load_health(graph)
        if include_birth_events and not getattr(graph, "events", None):
            _load_events(graph)
        view.set_graph(graph, focus_id=focus, selected_id=None, options=export_opts)

    _load_all_photos(view, progress)

    legend_items: list = []
    try:
        view._focus_id = None
        view.set_selected(None)  # re-pens every box without highlights
        view.set_markers_visible(show_markers)
        scene = view.scene()
        rect = scene.sceneRect()
        if legend:
            from app.ui.widgets.family_tree.legend import add_legend_box, collect_legend

            legend_items = add_legend_box(
                scene, collect_legend(view), rect.left() + 40, rect.bottom() + 10,
                max(rect.width() - 80, 480),
            )
            if legend_items:
                rect = rect.united(legend_items[0].sceneBoundingRect().adjusted(-20, -10, 20, 20))
        if fmt == "svg":
            _render_svg(scene, rect, path)
        else:
            _render_raster(scene, rect, path, fmt, scale, quality)
    finally:
        for item in legend_items:
            view.scene().removeItem(item)
        view.set_markers_visible(markers)
        view._focus_id = focus
        view.set_selected(selected)
        if redraw:
            view.set_graph(graph, focus_id=focus, selected_id=selected, options=screen_opts)
            view.horizontalScrollBar().setValue(scroll[0])
            view.verticalScrollBar().setValue(scroll[1])
    log.info("Family tree exported to %s (%s, scale %.1f)", path, fmt, scale)
    return path


def _load_health(graph) -> None:
    from app.db.database import session_scope
    from app.services.family_tree_service import FamilyTreeService

    try:
        with session_scope() as session:
            FamilyTreeService(session).attach_health(graph)
    except Exception:  # noqa: BLE001
        log.exception("export: could not load health conditions")


def _load_events(graph) -> None:
    from app.db.database import session_scope
    from app.services.family_tree_service import FamilyTreeService

    try:
        with session_scope() as session:
            FamilyTreeService(session).attach_family_context(graph, events=True)
    except Exception:  # noqa: BLE001
        log.exception("export: could not load birth events")


def _load_all_photos(view, progress) -> None:
    total = len(view._pending_photos)
    done = 0
    while view._pending_photos:
        before = len(view._pending_photos)
        view._load_visible_photos(budget=50, everything=True)
        done += before - len(view._pending_photos)
        if progress is not None:
            progress(done, total)
        if len(view._pending_photos) >= before:  # defensive: no progress
            break
    view._photo_timer.stop()


def _render_raster(scene, rect: QRectF, path: Path, fmt: str, scale: float, quality: int) -> None:
    size = QSize(max(1, round(rect.width() * scale)), max(1, round(rect.height() * scale)))
    image = QImage(size, QImage.Format_ARGB32)
    image.fill(QColor("#ffffff") if fmt == "jpg" else Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    scene.render(painter, QRectF(0, 0, size.width(), size.height()), rect)
    painter.end()
    if fmt == "jpg":
        image = image.convertToFormat(QImage.Format_RGB32)
        ok = image.save(str(path), "JPG", int(quality))
    else:
        ok = image.save(str(path), "PNG")
    if not ok:
        raise OSError(f"could not write {path}")


def _render_svg(scene, rect: QRectF, path: Path) -> None:
    from PySide6.QtSvg import QSvgGenerator

    gen = QSvgGenerator()
    gen.setFileName(str(path))
    gen.setSize(QSize(round(rect.width()), round(rect.height())))
    gen.setViewBox(QRectF(0, 0, rect.width(), rect.height()))
    gen.setTitle("Family tree")
    painter = QPainter(gen)
    scene.render(painter, QRectF(0, 0, rect.width(), rect.height()), rect)
    painter.end()
