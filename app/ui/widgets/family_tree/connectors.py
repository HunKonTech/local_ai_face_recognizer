"""Spouse and parent-child connector drawing for :class:`FamilyTreeView`."""

from __future__ import annotations

from collections import defaultdict

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsRectItem, QGraphicsSimpleTextItem

from app.ui.widgets.family_tree.geometry import _bus_tracks, _marriage_label
from app.ui.widgets.family_tree.line_styles import (
    DEFAULT,
    add_decorations,
    couple_spec,
    make_pen,
    parent_spec,
)
from app.ui.widgets.family_tree.style import (
    _ANCESTOR_BORDER,
    _DESCENDANT_BORDER,
    _FRIEND_LINE,
    _LINE,
    _SPOUSE_BORDER,
    _TEXT,
)


class _ConnectorsMixin:
    """Draws and recolours connector lines; state lives on the view."""

    def _center(self, x: float, y: float, h: float | None = None) -> tuple[float, float]:
        return x + self.BOX_W / 2, y + (self.BOX_H if h is None else h) / 2

    def _center_of(self, pid: int, positions) -> tuple[float, float]:
        return self._center(*positions[pid], self._box_h.get(pid, self.BOX_H))

    def _draw_connectors(self, graph, positions, focus_id) -> None:
        # _connector_items: list of dicts describing each drawn line + enough
        # metadata to recolour it for any selection (see _update_line_colors).
        # _connector_groups: per parent→children group context (parents, the
        # junction x where the drop meets the bus, and each child's column x).
        self._connector_items = []
        self._connector_groups = []

        # --- Spouse links (horizontal) ---
        drawn_spouse: set[tuple[int, int]] = set()
        for pid, node in graph.nodes.items():
            if pid not in positions:
                continue
            x, y = positions[pid]
            for spouse in node.spouse_ids:
                if spouse not in positions:
                    continue
                key = tuple(sorted((pid, spouse)))
                if key in drawn_spouse:
                    continue
                drawn_spouse.add(key)
                sx, sy = positions[spouse]
                if x <= sx:
                    lx, ly, rx, ry = x, y, sx, sy
                else:
                    lx, ly, rx, ry = sx, sy, x, y
                half = self._box_h.get(pid, self.BOX_H) / 2
                p0, p1 = (lx + self.BOX_W, ly + half), (rx, ry + half)
                spec = couple_spec((getattr(graph, "couple_status", None) or {}).get(key))
                item = self._add_line_path([p0, p1])
                item.setPen(make_pen(spec, _LINE))
                self._connector_items.append(
                    {"item": item, "kind": "spouse", "pair": frozenset([pid, spouse]),
                     "spec": spec}
                )
                if spec.has_middle_marks or spec.companion is not None:
                    self._decor_items.extend(add_decorations(self._scene, spec, p0, p1, _LINE))

                # Marriage date label centred ON the horizontal spouse line
                # (above it when the line carries slashes / marks).
                label = _marriage_label(*graph.marriage(pid, spouse))
                if label:
                    mid_x = (lx + self.BOX_W + rx) / 2
                    line_y = (ly + ry) / 2 + half
                    if spec.has_middle_marks:
                        line_y -= 14
                    self._add_edge_label(mid_x, line_y, label)

        # --- Parent → children: group siblings by their canonical couple so they
        #     all share one horizontal bus instead of each getting its own line.
        #
        # Problem: some children may only have ONE parent listed in the DB (e.g.
        # only linked to Anya, not to Apa), giving a different frozenset key than
        # siblings who have both parents. Fix: expand each child's parent set to
        # include their parents' spouses who are also parents in this graph.
        all_parents: set[int] = set()
        for _node in graph.nodes.values():
            for p in _node.parent_ids:
                if p in positions:
                    all_parents.add(p)

        children_by_parents: dict[frozenset, list[int]] = defaultdict(list)
        for pid, node in graph.nodes.items():
            if pid not in positions:
                continue
            parents_in_graph = frozenset(p for p in node.parent_ids if p in positions)
            if not parents_in_graph:
                continue
            # Expand a lone listed parent with their spouse if that spouse is
            # also a parent somewhere in the graph, so partial-link siblings
            # share a bus. Children with both parents listed keep exactly that
            # pair, so remarriages get one bus per marriage.
            couple_key: set[int] = set(parents_in_graph)
            if len(parents_in_graph) == 1:
                pnode = graph.node(next(iter(parents_in_graph)))
                if pnode:
                    for spouse in pnode.spouse_ids:
                        if spouse in all_parents:
                            couple_key.add(spouse)
            children_by_parents[frozenset(couple_key)].append(pid)

        families = []
        for parent_ids_fs, children in children_by_parents.items():
            parents_in_pos = sorted(p for p in parent_ids_fs if p in positions)
            if not parents_in_pos:
                continue
            parent_centers = [self._center_of(p, positions) for p in parents_in_pos]
            # Horizontal midpoint between the parents (or single parent).
            drop_x = sum(c[0] for c in parent_centers) / len(parent_centers)
            # Bottom edge of the parents' row.
            py = max(
                positions[p][1] + self._stack_h.get(p, self._box_h.get(p, self.BOX_H))
                for p in parents_in_pos
            )
            children_sorted = sorted(children, key=lambda c: positions[c][0])
            child_x = {
                c: positions[c][0] + self.BOX_W / 2 for c in children_sorted
            }
            families.append(
                (parents_in_pos, parent_centers, drop_x, py, children_sorted, child_x)
            )
        bus_ys = _bus_tracks(
            [(py, [drop_x, *child_x.values()]) for _, _, drop_x, py, _, child_x in families],
            self.V_GAP,
        )

        for (parents_in_pos, parent_centers, drop_x, py, children_sorted, child_x), bus_y in zip(
            families, bus_ys
        ):

            gidx = len(self._connector_groups)
            self._connector_groups.append({
                "parents": frozenset(parents_in_pos),
                "children": frozenset(children_sorted),
                "drop_x": drop_x,
                "child_x": child_x,
            })

            # A married couple already has its spouse line connecting the boxes,
            # so the children hang straight from that line's midpoint — no extra
            # bridge. A non-couple pair (rare: two parents not married to each
            # other) keeps a bottom-edge bridge so the drop has something to meet.
            is_couple = False
            if len(parents_in_pos) == 2:
                first, second = parents_in_pos
                first_node = graph.node(first)
                is_couple = first_node is not None and second in first_node.spouse_ids

            if is_couple:
                # Spouse line sits at the boxes' mid-height; drop from there.
                junction_top = min(c[1] for c in parent_centers)
            else:
                if len(parent_centers) == 2:
                    left_cx = min(c[0] for c in parent_centers)
                    right_cx = max(c[0] for c in parent_centers)
                    item = self._add_line_path([(left_cx, py), (right_cx, py)])
                    self._connector_items.append(
                        {"item": item, "kind": "group", "group": gidx, "role": "bridge"}
                    )
                junction_top = py

            # Vertical drop from the parents down to the bus level.
            item = self._add_line_path([(drop_x, junction_top), (drop_x, bus_y)])
            self._connector_items.append(
                {"item": item, "kind": "group", "group": gidx, "role": "junction"}
            )

            # Horizontal bus split into per-gap segments between the connection
            # points (each child's column + the junction). Segmenting lets a
            # selection highlight only the stretch from one child to the junction.
            # Twins hang from one apex point on the bus (add-genogram-family-context).
            apex_of = self._twin_apexes(graph, children_sorted, child_x)
            bus_xs = {apex_of[c][0] if c in apex_of else x for c, x in child_x.items()}
            points = sorted(bus_xs | {drop_x})
            for a, b in zip(points, points[1:]):
                item = self._add_line_path([(a, bus_y), (b, bus_y)])
                self._connector_items.append(
                    {"item": item, "kind": "group", "group": gidx,
                     "role": "bus", "a": a, "b": b}
                )

            # Individual vertical drops from the bus to each child box.
            kinds_of = getattr(graph, "parent_kind", None) or {}
            for child_id in children_sorted:
                cx = child_x[child_id]
                cy = positions[child_id][1]
                kinds = [kinds_of.get((p, child_id)) for p in parents_in_pos]
                # One drop per parent kind: equal kinds share the line, differing
                # kinds get side-by-side lines (left parent's kind on the left).
                lanes = [kinds[0]] if len(set(kinds)) <= 1 else kinds
                for lane, kind in enumerate(lanes):
                    shift = (lane - (len(lanes) - 1) / 2) * 5.0
                    p0, p1 = (cx + shift, bus_y), (cx + shift, cy)
                    if child_id in apex_of:
                        p0 = (apex_of[child_id][0] + shift, bus_y)
                    spec = parent_spec(kind)
                    item = self._add_line_path([p0, p1])
                    item.setPen(make_pen(spec, _LINE))
                    self._connector_items.append(
                        {"item": item, "kind": "group", "group": gidx,
                         "role": "childdrop", "child": child_id, "spec": spec}
                    )
                    if child_id in apex_of:
                        self._twin_bus_y[child_id] = bus_y
                    if spec.has_middle_marks or spec.companion is not None:
                        self._decor_items.extend(
                            add_decorations(self._scene, spec, p0, p1, _LINE)
                        )

        self._draw_twin_marks(positions)

    # --- twins (add-genogram-family-context) ----------------------------

    def _twin_apexes(self, graph, children, child_x) -> dict:
        """``child -> (apex_x, set_id, kind)`` for visible twin sets of one family."""
        if not self._options.show_twins:
            return {}
        twins = getattr(graph, "twins", None) or {}
        sets: dict[int, list[int]] = defaultdict(list)
        for c in children:
            if c in twins:
                sets[twins[c][0]].append(c)
        out = {}
        for set_id, members in sets.items():
            if len(members) < 2:
                continue
            apex = sum(child_x[m] for m in members) / len(members)
            kind = twins[members[0]][1]
            for m in members:
                out[m] = (apex, set_id, kind)
            self._twin_groups.append((apex, kind, sorted(members, key=lambda m: child_x[m])))
        return out

    def _draw_twin_marks(self, positions) -> None:
        """Identical: bar between the twin lines; unknown: "?" at the apex."""
        for apex, kind, members in self._twin_groups:
            if kind == "fraternal" or len(members) < 2:
                continue
            first, last = members[0], members[-1]
            fx, fy = positions[first][0] + self.BOX_W / 2, positions[first][1]
            lx, ly = positions[last][0] + self.BOX_W / 2, positions[last][1]
            bus_y = self._twin_bus_y.get(first)
            if bus_y is None:
                continue
            t = 0.45
            ax = apex
            p_left = (ax + (fx - ax) * t, bus_y + (fy - bus_y) * t)
            p_right = (ax + (lx - ax) * t, bus_y + (ly - bus_y) * t)
            if kind == "identical":
                item = self._add_line_path([p_left, p_right])
                self._twin_items.append(item)
            else:
                label = QGraphicsSimpleTextItem("?")
                font = label.font()
                font.setPointSize(9)
                font.setBold(True)
                label.setFont(font)
                r = label.boundingRect()
                label.setPos(ax - r.width() / 2, bus_y + 2)
                label.setZValue(3)
                self._scene.addItem(label)
                self._twin_items.append(label)

    # --- emotional overlay (add-genogram-emotional-lines) ---------------

    def _rect_of(self, pid: int, positions) -> tuple[float, float, float, float]:
        x, y = positions[pid]
        return x, y, self.BOX_W, self._box_h.get(pid, self.BOX_H)

    @staticmethod
    def _clip_to_rect(cx, cy, tx, ty, rect) -> tuple[float, float]:
        """Point where the ray centre -> target leaves *rect*."""
        x, y, w, h = rect
        dx, dy = tx - cx, ty - cy
        if dx == 0 and dy == 0:
            return cx, cy
        scale = min(
            (w / 2) / abs(dx) if dx else float("inf"),
            (h / 2) / abs(dy) if dy else float("inf"),
        )
        return cx + dx * scale, cy + dy * scale

    def _draw_emotional_lines(self, graph, positions) -> None:
        from app.services.tree_view_service import emotional_edges
        from app.ui.widgets.family_tree.emotional_styles import EMOTIONAL_LINES, emotional_items

        self._emotional_items = []
        self._drawn_emotional = set()
        o = self._options
        edges = emotional_edges(
            graph, o.emotional_mode, o.emotional_filter, o.at_year, set(positions)
        )
        by_pair: dict[frozenset, list] = defaultdict(list)
        for e in edges:
            by_pair[frozenset((e.person_a_id, e.person_b_id))].append(e)
        for pair_edges in by_pair.values():
            n = len(pair_edges)
            for k, e in enumerate(pair_edges):
                spec = EMOTIONAL_LINES.get(e.subtype)
                if spec is None:
                    continue
                ra, rb = self._rect_of(e.person_a_id, positions), self._rect_of(e.person_b_id, positions)
                ca = (ra[0] + ra[2] / 2, ra[1] + ra[3] / 2)
                cb = (rb[0] + rb[2] / 2, rb[1] + rb[3] / 2)
                p0 = self._clip_to_rect(*ca, *cb, ra)
                p1 = self._clip_to_rect(*cb, *ca, rb)
                bend = (k - (n - 1) / 2) * 14.0
                if e.person_a_id > e.person_b_id:  # same side for both directions
                    bend = -bend
                self._drawn_emotional.add(e.subtype)
                for item in emotional_items(spec, p0, p1, bend=bend):

                    self._scene.addItem(item)
                    self._emotional_items.append(item)

    def _acquaintance_tooltip(self, graph, a: int, b: int) -> str:
        from app.ui.i18n import current_language, t

        entries = (getattr(graph, "acquaintances", None) or {}).get(tuple(sorted((a, b))), [])
        names = getattr(graph, "context_names", None) or {}
        lang = current_language()
        lines = []
        for code, start, end in entries:
            label = names.get(code, (code, code))[1 if lang == "hu" else 0] if code else t(
                "acq_tooltip_none")
            line = f"{label} ({start or ''}–{end or ''})" if (start or end) else label
            if line not in lines:
                lines.append(line)
        return chr(10).join(lines)

    def _draw_friend_lines(self, graph, positions) -> None:
        """Dashed friend -> anchor links (excluded from lineage recolouring).

        Same row: a horizontal segment at 1/3 box height (clear of the spouse
        line at 1/2). Different rows: an elbow from the friend's top/bottom.
        """
        self._friend_items = []
        for friend, anchor in getattr(graph, "friend_edges", None) or ():
            if friend not in positions or anchor not in positions:
                continue
            fx, fy = positions[friend]
            ax, ay = positions[anchor]
            fh = self._box_h.get(friend, self.BOX_H)
            ah = self._box_h.get(anchor, self.BOX_H)
            if abs(fy - ay) < 0.5:
                y = fy + fh / 3
                if fx < ax:
                    pts = [(fx + self.BOX_W, y), (ax, y)]
                else:
                    pts = [(fx, y), (ax + self.BOX_W, y)]
            else:
                fcx, acx = fx + self.BOX_W / 2, ax + self.BOX_W / 2
                if fy < ay:
                    start, end = (fcx, fy + fh), (acx, ay)
                else:
                    start, end = (fcx, fy), (acx, ay + ah)
                mid = (start[1] + end[1]) / 2
                pts = [start, (start[0], mid), (end[0], mid), end]
            item = self._add_line_path(pts)
            pen = QPen(_FRIEND_LINE)
            pen.setWidth(2)
            pen.setStyle(Qt.DashLine)
            item.setPen(pen)
            item.setZValue(-4)
            tip = self._acquaintance_tooltip(graph, friend, anchor)
            if tip:
                item.setToolTip(tip)
            self._friend_items.append(item)

    def _add_edge_label(self, cx: float, cy: float, text: str) -> None:
        """Draw a small white-backed text tag centred on (cx, cy).

        Used for the marriage-date label placed on the spouse connecting line.
        The white background keeps the label legible over any line that crosses it.
        """
        label = QGraphicsSimpleTextItem(text)
        font = label.font()
        font.setPointSize(8)
        label.setFont(font)
        label.setBrush(QBrush(_TEXT))
        rect = label.boundingRect()
        pad = 2.5
        top = cy - rect.height() / 2 - pad
        bg = QGraphicsRectItem(
            cx - rect.width() / 2 - pad, top,
            rect.width() + 2 * pad, rect.height() + 2 * pad,
        )
        bg.setBrush(QBrush(QColor("#ffffff")))
        bg.setPen(QPen(_LINE, 0))
        bg.setZValue(2)
        self._scene.addItem(bg)
        label.setPos(cx - rect.width() / 2, cy - rect.height() / 2)
        label.setZValue(3)
        self._scene.addItem(label)

    def _add_line_path(self, points: list[tuple[float, float]]) -> QGraphicsPathItem:
        path = QPainterPath()
        path.moveTo(*points[0])
        for pt in points[1:]:
            path.lineTo(*pt)
        item = QGraphicsPathItem(path)
        pen = QPen(_LINE)
        pen.setWidth(2)
        item.setPen(pen)
        item.setZValue(-5)
        self._scene.addItem(item)
        return item

    def _update_line_colors(self) -> None:
        """Recolour connectors to trace the selected person's direct lineage.

        For the selected person S we light up exactly the path that leads from S
        up to its ancestors (blue) and down to its descendants (green); spouse
        links of S go red. Sibling branches that merely share a bus with S stay
        grey, so the highlight reaches only where it should.
        """
        sel = self._selected_id
        anc = self._ancestors
        desc = self._descendants
        up_or_self = (anc | {sel}) if sel is not None else set()
        down_or_self = (desc | {sel}) if sel is not None else set()

        # Per-group relevance: is this group on S's ancestor line (and through
        # which child), or on S's descendant line (whole group lights up)?
        group_state = []
        for g in self._connector_groups:
            parents = g["parents"]
            up_child = None
            if sel is not None and parents and parents <= anc:
                for c in g["children"]:
                    if c in up_or_self:
                        up_child = c
                        break
            down = sel is not None and bool(parents & down_or_self)
            group_state.append((up_child, down))

        for it in self._connector_items:
            color = _LINE
            if it["kind"] == "spouse":
                if sel is not None and sel in it["pair"]:
                    color = _SPOUSE_BORDER
            else:
                g = it["group"]
                up_child, down = group_state[g]
                if down:
                    color = _DESCENDANT_BORDER
                elif up_child is not None:
                    color = self._up_color_for(it, g, up_child)
            it["item"].setPen(
                make_pen(it.get("spec", DEFAULT), color, highlight=color is not _LINE)
            )

    def _up_color_for(self, it: dict, g: int, up_child: int) -> QColor:
        """Colour for a group connector when the group is on S's ancestor line.

        Only the single stretch from ``up_child`` to the parents' junction is
        lit; the other siblings' drops and bus segments stay grey.
        """
        role = it["role"]
        if role in ("bridge", "junction"):
            return _ANCESTOR_BORDER
        if role == "childdrop":
            return _ANCESTOR_BORDER if it["child"] == up_child else _LINE
        if role == "bus":
            grp = self._connector_groups[g]
            cx = grp["child_x"].get(up_child)
            if cx is None:
                return _LINE
            lo, hi = min(cx, grp["drop_x"]), max(cx, grp["drop_x"])
            # Segment [a, b] is on the up_child→junction stretch.
            if it["a"] >= lo - 0.5 and it["b"] <= hi + 0.5:
                return _ANCESTOR_BORDER
        return _LINE
