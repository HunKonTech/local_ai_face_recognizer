"""Persons reload is coalesced, runs off the UI thread and drops stale results
(openspec improve-app-performance, task 5.2)."""

from __future__ import annotations

import threading

from PySide6.QtWidgets import QWidget

from app.ui.main_window.persons import PersonsMixin


class _Sidebar:
    def __init__(self):
        self.populated = []

    def populate(self, persons):
        self.populated.append(list(persons))


class _Win(PersonsMixin, QWidget):
    def __init__(self):
        super().__init__()
        self._sidebar = _Sidebar()
        self.loads = 0
        self.load_threads = set()

    def _load_sidebar_persons(self):
        self.loads += 1
        self.load_threads.add(threading.get_ident())
        return [f"p{self.loads}"]

    def _refresh_amerge_btn(self):
        pass


def test_rapid_refreshes_collapse_into_one_background_load(qtbot):
    win = _Win()
    qtbot.addWidget(win)
    for _ in range(5):
        win._refresh_persons()
    qtbot.waitUntil(lambda: bool(win._sidebar.populated), timeout=3000)
    qtbot.wait(300)
    assert win.loads == 1
    assert win._sidebar.populated == [["p1"]]
    assert threading.get_ident() not in win.load_threads  # not on the UI thread


def test_stale_generation_is_dropped(qtbot):
    win = _Win()
    qtbot.addWidget(win)
    win._persons_generation = 7
    win._apply_sidebar_persons(6, ["old"])
    assert win._sidebar.populated == []
    win._apply_sidebar_persons(7, ["new"])
    assert win._sidebar.populated == [["new"]]
