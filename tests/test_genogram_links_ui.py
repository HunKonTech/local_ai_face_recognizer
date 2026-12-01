"""Links dialogs, tree menus, drop-as-acquaintance and drag to connect."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QGraphicsView, QInputDialog, QMessageBox

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.acquaintance_service import AcquaintanceService
from app.services.emotional_link_service import EmotionalLinkService
from app.services.family_service import FamilyService
from app.ui.dialogs import person_links_dialog as pld
from app.ui.i18n import t


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "lui.db")


def _p(name, **kw):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False, **kw)
        s.add(p)
        s.flush()
        return p.id


def test_emotional_dialog_add_edit_delete(db, qtbot):
    a, b = _p("A"), _p("B")
    dlg = pld.EmotionalLinkDialog(a, b, subtype="controlling")
    qtbot.addWidget(dlg)
    dlg._direction.setCurrentIndex(1)  # B -> A
    dlg._start.setText("1990")
    dlg.accept()
    with session_scope() as s:
        (link,) = EmotionalLinkService(s).for_person(a)
    assert (link.person_a_id, link.person_b_id, link.subtype) == (b, a, "controlling")
    edit = pld.EmotionalLinkDialog(a, link=link)
    qtbot.addWidget(edit)
    edit._type.setCurrentIndex(edit._type.findData("close"))
    edit.accept()
    links = pld.PersonLinksDialog(a)
    qtbot.addWidget(links)
    assert links._emo_list.count() == 1 and t("et_close") in links._emo_list.item(0).text()
    links._emo_list.setCurrentRow(0)
    links._delete_emotional()
    assert links._emo_list.count() == 0 and links.changed


def test_acquaintance_dialog_with_code(db, qtbot):
    anchor, f = _p("A", family_code="C81"), _p("F")
    dlg = pld.AcquaintanceDialog(anchor, f)
    qtbot.addWidget(dlg)
    assert not dlg.code_check.isHidden() and "C81B" in dlg.code_check.text()
    dlg._context.setCurrentIndex(dlg._context.findData("colleague"))
    dlg.code_check.setChecked(True)
    dlg.accept()
    with session_scope() as s:
        (link,) = AcquaintanceService(s).for_person(anchor)
        assert link.context_code == "colleague"
        assert s.get(Person, f).family_code == "C81B"
    plain = pld.AcquaintanceDialog(_p("H"), _p("I"))
    qtbot.addWidget(plain)
    assert plain.code_check.isHidden()


def test_contexts_dialog_add_and_in_use(db, qtbot, monkeypatch):
    a, b = _p("A"), _p("B")
    monkeypatch.setattr(QInputDialog, "getText", lambda *a_, **k: ("Csapattárs", True))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a_, **k: warnings.append(a_[2]))
    dlg = pld.ContextsDialog()
    qtbot.addWidget(dlg)
    dlg._add()
    with session_scope() as s:
        code = [c.code for c in AcquaintanceService(s).contexts() if c.name_hu == "Csapattárs"][0]
        AcquaintanceService(s).add(a, b, code)
    dlg._reload()
    row = next(i for i in range(dlg._list.count()) if dlg._list.item(i).data(0x0100) == code)
    dlg._list.setCurrentRow(row)
    dlg._delete()
    assert warnings and "1" in warnings[0]


def _seed_family():
    with session_scope() as s:
        ids = {}
        for name, ext in (("Root", "#K#"), ("Wife", None), ("Son", None), ("Out", None)):
            p = Person(name=name, is_auto_named=False, external_family_code=ext)
            s.add(p)
            s.flush()
            ids[name] = p.id
        fam = FamilyService(s)
        fam.add_spouse(ids["Root"], ids["Wife"])
        fam.add_parent_child(ids["Root"], ids["Son"])
        fam.add_parent_child(ids["Wife"], ids["Son"])
        s.get(Person, ids["Root"]).family_code = "C81"
        return ids


@pytest.fixture()
def win(db, qtbot):
    from app.tree_studio.window import TreeStudioWindow

    w = TreeStudioWindow()
    qtbot.addWidget(w)
    return w


def test_studio_menu_and_drop_as_acquaintance(win, monkeypatch):
    ids = _seed_family()
    win.reload_persons()
    win.new_view("#K#")
    texts = [a.text() for a in win.build_box_menu(ids["Son"]).actions()]
    assert t("pl_menu") in texts and t("ft_add_acquaintance") in texts

    def fake_exec(self):
        self._context.setCurrentIndex(self._context.findData("friend"))
        self.code_check.setChecked(True)
        self.accept()
        return QDialog.Accepted

    monkeypatch.setattr(pld.AcquaintanceDialog, "exec", fake_exec)
    assert win.handle_drop(ids["Out"], ids["Root"], relation="acquaintance") == "acquaintance"
    with session_scope() as s:
        assert s.get(Person, ids["Out"]).family_code == "C81B"
    assert ids["Out"] in win.visible
    assert win.state.friend_mode == "selected" and ids["Root"] in win.state.friend_anchors


def _center(view, pid):
    group = view._node_items[pid]
    scene_pt = group.pos() + QPoint(int(view.BOX_W // 2), int(view.box_height(pid) // 2))
    return view.mapFromScene(scene_pt)


def test_drag_to_connect_and_menu(win, qtbot, monkeypatch):
    from app.ui.widgets.family_tree import link_menu

    ids = _seed_family()
    # The window's own handler would open a modal menu; record instead.
    monkeypatch.setattr(link_menu, "run_link_menu", lambda *a, **k: False)
    win.new_view("#K#")
    win.show()
    view = win.tree
    got = []
    view.link_requested.connect(lambda a, b, _p: got.append((a, b)))
    vp = view.viewport()
    start, end = _center(view, ids["Son"]), _center(view, ids["Wife"])
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, start)
    QTest.mouseMove(vp, start + QPoint(30, 0))
    QTest.mouseMove(vp, end)
    assert view._rubber is not None
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, end)
    assert got[-1] == (ids["Son"], ids["Wife"])
    assert view._rubber is None and view.dragMode() == QGraphicsView.ScrollHandDrag

    # Plain click: selection, no link.
    n = len(got)
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, start)
    assert len(got) == n and win._selected == ids["Son"]

    # Release over empty space cancels.
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, start)
    QTest.mouseMove(vp, start + QPoint(40, 0))
    QTest.mouseMove(vp, QPoint(2, 2))
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, QPoint(2, 2))
    assert len(got) == n and view._rubber is None

    # Menu choice "spouse" writes through the shared helper.
    assert link_menu.apply_link_choice(win, ids["Son"], ids["Out"], "spouse")
    with session_scope() as s:
        assert FamilyService(s).are_spouses(ids["Son"], ids["Out"])
    menu, choices = link_menu.build_link_menu(win, ids["Out"], ids["Son"])
    assert "sibling" in choices.values() and "emotional" in choices.values()

    monkeypatch.setattr(pld.EmotionalLinkDialog, "exec", lambda self: (
        self._type.setCurrentIndex(self._type.findData("conflict")), self.accept(),
        QDialog.Accepted)[-1])
    assert link_menu.apply_link_choice(win, ids["Son"], ids["Wife"], "emotional")
    with session_scope() as s:
        assert [x.subtype for x in EmotionalLinkService(s).for_person(ids["Son"])] == ["conflict"]
