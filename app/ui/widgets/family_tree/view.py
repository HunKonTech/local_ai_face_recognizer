"""Graphical family-tree view (the ``FamilyTreeView`` class).

Renders a :class:`FamilyTreeGraph` as a classic genealogy chart: persons are
boxes laid out in horizontal generation bands, coloured by sex (blue = male,
orange = female), connected by spouse lines and parent→child elbows. The
focused / selected person is outlined in red. This replaces the old collapsible
tree-list with the picture-style layout.

Each generation is a row; horizontal placement comes from
:mod:`app.services.family_tree_layout` (children centred under their parents,
couples side by side, separate branches side by side). Sibling buses that
would overlap in the same gap between rows are spread onto separate tracks.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QGraphicsItemGroup,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from app.services.family_tree_layout import compute_layout, place_floating
from app.services.family_tree_service import FamilyTreeGraph
from app.ui.widgets.family_tree.connectors import _ConnectorsMixin
from app.ui.widgets.family_tree.family_context import _FamilyContextMixin
from app.ui.widgets.family_tree.geometry import _marriage_label, lineage_sets
from app.ui.widgets.family_tree.interaction import _InteractionMixin
from app.ui.widgets.family_tree.node_box import _NodeBoxMixin
from app.ui.widgets.family_tree.node_symbol import _NodeSymbolMixin
from app.ui.widgets.family_tree.pets import _PetsMixin
from app.ui.widgets.family_tree.photos import _PhotosMixin
from app.ui.widgets.family_tree.render_options import TreeRenderOptions
from app.ui.widgets.family_tree.style import _BAND_A, _BAND_B, _GEN_NUMBER, _LINE


class FamilyTreeView(
    _ConnectorsMixin, _NodeBoxMixin, _FamilyContextMixin, _NodeSymbolMixin, _PetsMixin,
    _PhotosMixin,
    _InteractionMixin, QGraphicsView,
):
    """Scrollable, zoomable graphical family tree."""

    person_selected = Signal(int)
    person_activated = Signal(int)
    # Right-click on a person box: (person id, global screen position).
    person_context_menu = Signal(int, QPoint)
    # "+/-" badge under a person with children was clicked.
    collapse_toggled = Signal(int)
    # "+/-" badge above a person's box (fold their ancestors) was clicked.
    ancestors_toggled = Signal(int)
    # A person was dropped (MIME PERSON_MIME): (person id, target pid | None,
    # scene position).
    person_dropped = Signal(int, object, QPointF)
    # Drag from one person to another (source, target, global position).
    link_requested = Signal(int, int, QPoint)

    BOX_W = 168
    BOX_H = 86
    PHOTO = 56
    H_GAP = 26
    V_GAP = 64
    GUTTER = 44  # left column showing the generation number

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(QBrush(_BAND_A))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        # Large-tree friendliness: index for fast viewport queries, partial
        # repaints, cached background bands.
        self._scene.setItemIndexMethod(QGraphicsScene.BspTreeIndex)
        self.setViewportUpdateMode(QGraphicsView.BoundingRectViewportUpdate)
        self.setOptimizationFlag(QGraphicsView.DontSavePainterState, True)
        self.setCacheMode(QGraphicsView.CacheBackground)

        self._node_items: dict[int, QGraphicsItemGroup] = {}
        self._rect_items: dict[int, QGraphicsRectItem] = {}
        self._node_borders: dict[int, QColor] = {}
        self._graph: Optional[FamilyTreeGraph] = None
        self._focus_id: Optional[int] = None
        self._selected_id: Optional[int] = None
        self._ancestors: set[int] = set()
        self._descendants: set[int] = set()
        self._spouses: set[int] = set()
        self._connector_items: list = []
        self._connector_groups: list = []

        # Box contents and per-generation row heights (Tree Studio). The
        # default provider reproduces the classic name / years / code lines.
        self._line_provider = None
        self._box_h: dict[int, float] = {}
        self._row_y: list[float] = []
        self._row_h: list[float] = []
        # Collapse badges: persons that get one, and which are collapsed.
        self._collapsible: set[int] = set()
        self._collapsed: set[int] = set()
        self._badge_items: dict[int, object] = {}
        # Ancestor badges (on top of the box): who gets one, which are folded.
        self._up_collapsible: set[int] = set()
        self._up_collapsed: set[int] = set()
        self._up_badge_items: dict[int, object] = {}
        self._pointer_cursor = False
        self._friend_items: list = []
        self._show_markers = True
        self.setAcceptDrops(True)
        # Genogram / display options (add-genogram-style).
        self._options = TreeRenderOptions()
        self._index_id: Optional[int] = None
        self._link_src: Optional[int] = None
        self._link_origin = None
        self._link_target: Optional[int] = None
        self._rubber = None
        self._index_item = None
        self._decor_items: list = []      # line-style marks (slashes, X, tags)
        self._emotional_items: list = []  # emotional overlay lines
        # What the last set_graph drew (for the legend).
        self._legend_overlay = None
        self._twin_groups: list = []
        self._twin_bus_y: dict = {}
        self._twin_items: list = []
        self._event_items: list = []
        self._event_info: dict = {}
        self._household_items: list = []
        self._drawn_backgrounds: set[int] = set()
        self._half_size: set[int] = set()
        self._drawn_emotional: set[str] = set()
        self._drawn_kinds: set[str] = set()
        self._drawn_health: set[str] = set()
        self._marker_items: list = []     # deceased crosses in boxes style
        self._pet_items: list = []
        self._hosts: dict[int, list] = {}  # pet host owner -> pets
        # Full height of a person's column in its row (symbol + labels + pet
        # strip); connectors drop from here. Equals the box height in boxes style.
        self._stack_h: dict[int, float] = {}
        self._col_pad = 0.0

        # Photos are loaded lazily for boxes that scroll into view, so a tree
        # with thousands of people opens instantly. pid -> (group, pos, path).
        self._pending_photos: dict[int, tuple] = {}
        self._photo_timer = QTimer(self)
        self._photo_timer.setSingleShot(True)
        self._photo_timer.setInterval(80)
        self._photo_timer.timeout.connect(self._load_visible_photos)
        self.horizontalScrollBar().valueChanged.connect(self._schedule_photo_load)
        self.verticalScrollBar().valueChanged.connect(self._schedule_photo_load)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    # --- on-screen legend (add-genogram-health-markings) ----------------

    def _update_legend_overlay(self) -> None:
        if not self._options.show_legend:
            if self._legend_overlay is not None:
                self._legend_overlay.hide()
            return
        from app.ui.widgets.family_tree.legend import collect_legend
        from app.ui.widgets.family_tree.legend_overlay import LegendOverlay

        if self._legend_overlay is None:
            self._legend_overlay = LegendOverlay(self.viewport())
        self._legend_overlay.set_entries(collect_legend(self))
        self._legend_overlay.show()
        self._legend_overlay.reposition()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._legend_overlay is not None and self._legend_overlay.isVisible():
            self._legend_overlay.reposition()

    def set_render_options(self, options: Optional[TreeRenderOptions]) -> None:
        """Style / index person / gender identity / pets; applied on next set_graph."""
        self._options = options or TreeRenderOptions()

    def render_options(self) -> TreeRenderOptions:
        return self._options

    def set_graph(
        self,
        graph: FamilyTreeGraph,
        *,
        focus_id: Optional[int] = None,
        selected_id: Optional[int] = None,
        options: Optional[TreeRenderOptions] = None,
    ) -> None:
        if options is not None:
            self._options = options
        self._rubber = None
        self._link_src = None
        self._link_target = None
        self._scene.clear()
        self._node_items = {}
        self._rect_items = {}
        self._node_borders = {}
        self._pending_photos = {}
        self._reset_photo_requests()
        self._connector_items = []
        self._connector_groups = []
        self._box_h = {}
        self._badge_items = {}
        self._up_badge_items = {}
        self._friend_items = []
        self._emotional_items = []
        self._twin_groups = []
        self._twin_bus_y = {}
        self._twin_items = []
        self._event_items = []
        self._household_items = []
        self._drawn_backgrounds = set()
        self._drawn_kinds = set()
        self._drawn_health = set()
        self._decor_items = []
        self._marker_items = []
        self._pet_items = []
        self._hosts = {}
        self._stack_h = {}
        self._index_item = None
        self._index_id = None
        self._apply_style_geometry()
        self._source_graph = graph  # as given (exports redraw from it)
        graph = self._with_event_nodes(graph)
        self._graph = graph
        self._focus_id = focus_id
        self._selected_id = selected_id
        if not graph.nodes:
            self._scene.setSceneRect(0, 0, 1, 1)
            return

        # Highlight the selected person's direct line in distinct colours.
        self._ancestors, self._descendants, self._spouses = self._lineage_sets(graph, selected_id)

        h_gap = self._min_spouse_gap(graph)
        positions, total_w, gens = self._layout(graph, h_gap=h_gap)

        # Generation bands (alternating background stripes) with a left gutter
        # carrying an increasing generation number (1 at the top).
        ordered_gens = sorted(gens)
        band_left = -h_gap - self.GUTTER
        band_width = total_w + 2 * h_gap + self.GUTTER
        for band_index, gen in enumerate(ordered_gens):
            y = self._row_y[band_index] - self.V_GAP / 2
            col_h = self._row_h[band_index] + self.V_GAP
            band = self._scene.addRect(
                band_left, y, band_width, col_h,
                QPen(Qt.NoPen),
                QBrush(_BAND_A if band_index % 2 == 0 else _BAND_B),
            )
            band.setZValue(-10)

            number = QGraphicsSimpleTextItem(str(band_index + 1))
            font = number.font()
            font.setPointSize(16)
            font.setBold(True)
            number.setFont(font)
            number.setBrush(QBrush(_GEN_NUMBER))
            num_rect = number.boundingRect()
            number.setPos(
                band_left + (self.GUTTER - num_rect.width()) / 2,
                y + (col_h - num_rect.height()) / 2,
            )
            number.setZValue(-9)
            self._scene.addItem(number)

        # Connector lines first (under the boxes).
        self._draw_connectors(graph, positions, focus_id)
        self._update_line_colors()
        self._draw_friend_lines(graph, positions)
        self._draw_emotional_lines(graph, positions)

        # Boxes or genogram symbols.
        genogram = self._options.is_genogram
        for pid, (x, y) in positions.items():
            node = graph.node(pid)
            if node is None:
                continue
            if pid < 0:
                self._add_event_mark(pid, x, y)
                continue
            if genogram:
                self._add_symbol(node, x, y)
                if pid in self._half_size:
                    self._apply_half_size(pid)
            else:
                self._add_box(node, x, y)
                if getattr(node, "is_deceased", False):
                    self._add_box_deceased_cross(pid, x, y)
        root = focus_id if focus_id is not None else getattr(graph, "root_id", None)
        self._index_id = self._options.index_for(set(positions), root)
        if self._index_id is not None:
            self._add_index_marker(self._index_id, positions)
        self._draw_pets(positions)
        self._draw_households(positions)

        margin = 40
        rect = QRectF(
            band_left - margin,
            -self.V_GAP,
            band_width + 2 * margin,
            (self._row_y[-1] + self._row_h[-1] + self.V_GAP if self._row_y else 0)
            + margin,
        )
        # Floating friends may sit outside the bands.
        items_rect = self._scene.itemsBoundingRect().adjusted(-margin, -margin, margin, margin)
        self._scene.setSceneRect(rect.united(items_rect))

        self._update_legend_overlay()

        # Bring the focus/selected person into view, else start at the top.
        anchor = selected_id if selected_id in graph.nodes else focus_id
        if anchor in self._node_items:
            self.centerOn(self._node_items[anchor])
        else:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().minimum())
            self.verticalScrollBar().setValue(self.verticalScrollBar().minimum())
        self._schedule_photo_load()

    # ------------------------------------------------------------------
    # Zoom + selection
    # ------------------------------------------------------------------

    def set_line_provider(self, provider) -> None:
        """``provider(node) -> [(text, role)]``; ``None`` restores the default.

        ``role`` is ``"name"`` (bold, larger) or ``"line"``. Takes effect on the
        next :meth:`set_graph`.
        """
        self._line_provider = provider

    def set_collapse_state(self, collapsible, collapsed, up_collapsible=(), up_collapsed=()) -> None:
        """Persons that get a +/- badge and which of them are collapsed.

        ``up_*``: the same for the ancestor badge on top of the box.
        """
        self._collapsible = set(collapsible or ())
        self._collapsed = set(collapsed or ())
        self._up_collapsible = set(up_collapsible or ())
        self._up_collapsed = set(up_collapsed or ())

    def set_markers_visible(self, visible: bool) -> None:
        self._show_markers = bool(visible)
        for item in (*self._badge_items.values(), *self._up_badge_items.values()):
            item.setVisible(self._show_markers)

    def box_height(self, pid: int) -> float:
        return self._box_h.get(pid, self.BOX_H)

    def zoom_in(self) -> None:
        self._zoom(1.2)

    def zoom_out(self) -> None:
        self._zoom(1 / 1.2)

    def reset_zoom(self) -> None:
        self.resetTransform()
        self._schedule_photo_load()

    def _zoom(self, factor: float) -> None:
        scale = self.transform().m11() * factor
        if scale < 0.05 or scale > 4.0:
            return
        self.scale(factor, factor)
        self._schedule_photo_load()

    def set_selected(self, selected_id: Optional[int]) -> None:
        """Re-colour borders and lines to mark the selection's relatives.

        Cheap update of existing boxes — no full re-layout.
        """
        if self._graph is None:
            return
        self._selected_id = selected_id
        self._ancestors, self._descendants, self._spouses = self._lineage_sets(
            self._graph, selected_id
        )
        for pid, rect in self._rect_items.items():
            rect.setPen(self._pen_for(pid, self._node_borders.get(pid, _LINE)))
        self._update_line_colors()

    @staticmethod
    def _lineage_sets(graph, selected_id) -> tuple[set[int], set[int], set[int]]:
        """Transitive ancestors, descendants, and direct spouses of selected person."""
        return lineage_sets(graph, selected_id)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _min_spouse_gap(self, graph: FamilyTreeGraph) -> int:
        """Minimum horizontal gap so the widest marriage label fits between boxes."""
        from PySide6.QtGui import QFont, QFontMetrics
        f = QFont()
        f.setPointSize(8)
        fm = QFontMetrics(f)
        seen: set[tuple[int, int]] = set()
        max_label_w = 0
        for pid, node in graph.nodes.items():
            for spouse in node.spouse_ids:
                key = tuple(sorted((pid, spouse)))
                if key in seen:
                    continue
                seen.add(key)
                label = _marriage_label(*graph.marriage(pid, spouse))
                if label:
                    max_label_w = max(max_label_w, fm.horizontalAdvance(label) + 20)
        return max(self.H_GAP, max_label_w)

    def _apply_style_geometry(self) -> None:
        """Instance box size per style: genogram draws a symbol in a wider column."""
        cls = type(self)
        if self._options.is_genogram:
            self.BOX_W = self.SYMBOL
            self.BOX_H = self.SYMBOL
            self._col_pad = (self.COL_W - self.SYMBOL) / 2
        else:
            self.BOX_W = cls.BOX_W
            self.BOX_H = cls.BOX_H
            self._col_pad = 0.0

    def _layout(self, graph: FamilyTreeGraph, h_gap: Optional[int] = None):
        """Return (positions{pid:(x,y)}, total_width, gens{gen:[nodes]}).

        Horizontal placement comes from :func:`compute_layout` (children under
        their parents, couples side by side, branches never interleaved).
        """
        if h_gap is None:
            h_gap = self.H_GAP
        satellites = getattr(graph, "satellites", None) or {}
        family = [n for pid, n in graph.nodes.items() if pid not in satellites]
        col_w = self.BOX_W + 2 * self._col_pad
        placed = compute_layout(
            family, box_w=col_w, gap=h_gap,
            spouse_order=getattr(graph, "spouse_order", None),
            key_override=self._sibling_keys(graph),
        )
        genogram = self._options.is_genogram
        self._hosts = self._pet_hosts(graph, set(placed))
        # Per-generation row heights: every box in a band is as tall as the
        # band's tallest content; the next band starts below it (no overlap).
        # Genogram: the symbol is fixed, the label block below sets the height.
        n_bands = max((band for _, band in placed.values()), default=-1) + 1
        row_h = [float(self.BOX_H)] * n_bands
        for pid, (_x, band) in placed.items():
            node = graph.node(pid)
            if node is not None and pid > 0:  # birth events never raise a row
                need = self._symbol_stack_height(node) if genogram else self._content_height(node)
                row_h[band] = max(row_h[band], need)
        body_h = list(row_h)
        for band in {placed[h][1] for h in self._hosts if h in placed}:
            row_h[band] += self.PET_STRIP
        row_y: list[float] = []
        y = 0.0
        for h in row_h:
            row_y.append(y)
            y += h + self.V_GAP
        self._row_h, self._row_y = row_h, row_y
        self._box_h = {
            pid: (float(self.SYMBOL) if genogram else body_h[band])
            for pid, (_x, band) in placed.items()
        }
        self._stack_h = {pid: row_h[band] for pid, (_x, band) in placed.items()}
        positions: dict[int, tuple[float, float]] = {
            pid: (x + self._col_pad, row_y[band]) for pid, (x, band) in placed.items()
        }
        if satellites:
            positions.update(self._place_friends(graph, satellites, positions, col_w))
        gens: dict[int, list] = defaultdict(list)
        for node in graph.nodes.values():
            gens[node.generation].append(node)
        for nodes in gens.values():
            nodes.sort(key=lambda n: positions[n.person_id][0])
        total_w = max((x for x, _ in positions.values()), default=0) + self.BOX_W + self._col_pad
        return positions, total_w, gens

    def _place_friends(self, graph, satellites, positions, col_w) -> dict:
        """Friends off the family layout: free spots around their anchor (D11)."""
        genogram = self._options.is_genogram

        def anchor_of(pid):
            seen = set()
            while pid in satellites and pid not in seen:
                seen.add(pid)
                pid = satellites[pid]
            return pid

        def width_of(pid) -> float:
            # Labels may be wider than the column (genogram): use their real width.
            node = graph.node(pid)
            return max(col_w, self._label_width(node)) if (genogram and node) else col_w

        def rect(pid, x, y):
            w = width_of(pid)
            left = x + self.BOX_W / 2 - w / 2
            return (left, y, w, self._stack_h.get(pid, self.BOX_H))

        occupied = [rect(pid, x, y) for pid, (x, y) in positions.items()]
        anchors = {pid: rect(pid, x, y) for pid, (x, y) in positions.items()}
        items = []
        widths = {}
        for friend in satellites:
            node = graph.node(friend)
            if node is None:
                continue
            h = self._symbol_stack_height(node) if genogram else max(
                float(self.BOX_H), self._content_height(node)
            )
            self._box_h[friend] = float(self.SYMBOL) if genogram else h
            self._stack_h[friend] = h
            widths[friend] = width_of(friend)
            items.append((friend, anchor_of(friend), widths[friend], h))
        placed = place_floating(items, anchors, occupied)
        # place_floating returns the rectangle's left; the symbol sits centred.
        return {
            pid: (x + widths[pid] / 2 - self.BOX_W / 2, y) for pid, (x, y) in placed.items()
        }
