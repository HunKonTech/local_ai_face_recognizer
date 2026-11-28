"""Benchmark Face-Local's everyday operations against the responsiveness budgets.

Usage::

    python scripts/bench_app.py --db PATH [--keep] [--profile OUT.txt]

The database is copied first with SQLite's backup API (read-only on the
original), so the original file is never modified. The copy is opened by an
offscreen MainWindow (crop repair and the update check are disabled so no real
files or the network are touched) and the script prints each measured time
next to its budget from the ``app-responsiveness`` spec
(openspec change improve-app-performance).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

T0 = time.perf_counter()  # process start (≈ interpreter start for this script)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BUDGETS = {
    "startup_s": 6.0,
    "tab_first_show_s": 0.5,
    "refresh_persons_s": 0.2,
    "delete_400_persons_s": 0.5,
}


def copy_database(src: str, dst_dir: Path) -> Path:
    dst = dst_dir / "bench.db"
    source = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    return dst


def measure_delete(db: Path, n: int = 400) -> float:
    """Delete *n* unprotected persons in a transaction, then roll back."""
    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys=ON")
    ids = [r[0] for r in con.execute(
        "SELECT id FROM persons WHERE is_protected = 0 ORDER BY id DESC LIMIT ?", (n,))]
    con.execute("BEGIN")
    start = time.perf_counter()
    con.execute(f"DELETE FROM persons WHERE id IN ({','.join(map(str, ids))})")
    elapsed = time.perf_counter() - start
    con.execute("ROLLBACK")
    con.close()
    return elapsed


def measure_refresh(app, win, timeout: float = 15.0) -> float:  # noqa: ANN001
    """UI-thread time of one persons reload (it runs asynchronously).

    Sums the time spent inside the event loop (i.e. UI work) from the call
    until the result has been applied; idle waiting is not counted.
    """
    applied = {"n": 0}
    original = win._apply_sidebar_persons if hasattr(win, "_apply_sidebar_persons") else None
    if original is None:  # older code: synchronous refresh
        t = time.perf_counter()
        win._refresh_persons()
        pump(app)
        return time.perf_counter() - t

    def wrapped(*args, **kwargs):  # noqa: ANN002, ANN003
        original(*args, **kwargs)
        applied["n"] += 1

    win._apply_sidebar_persons = wrapped
    busy = 0.0
    t = time.perf_counter()
    win._refresh_persons()
    busy += time.perf_counter() - t
    deadline = time.perf_counter() + timeout
    while not applied["n"] and time.perf_counter() < deadline:
        t = time.perf_counter()
        app.processEvents()
        busy += time.perf_counter() - t
        time.sleep(0.002)
    for _ in range(5):  # callbacks that follow the apply (thumbnails)
        t = time.perf_counter()
        app.processEvents()
        busy += time.perf_counter() - t
    win._apply_sidebar_persons = original
    return busy


def run_jobs(db: Path) -> list:
    """Data-heavy job paths (task 2.3): rescan, profile build, incumbents."""
    from app.config import load_config
    from app.db.database import session_scope
    from app.services.scan_service import ScanService

    out = []
    cfg = load_config(None)
    con = sqlite3.connect(db)
    sample = con.execute("SELECT file_path FROM images ORDER BY id LIMIT 1").fetchone()
    con.close()
    if sample:
        root = Path(sample[0]).parent
        while root.parent != root and len(root.parts) > 3:
            root = root.parent
        if root.exists():
            t = time.perf_counter()
            with session_scope() as s:
                # Writes go to the temporary copy only; the photos are read.
                ScanService(s, cfg.scan).scan(str(root))
            out.append((f"job: rescan {root.name[:20]}", time.perf_counter() - t, None))
    from app.services.vector_scoring import FaceVectorScorer

    with session_scope() as s:
        rec = FaceVectorScorer(s, getattr(cfg, "recognition", None))
        t = time.perf_counter()
        rec._build_profiles_uncached()
        out.append(("job: recognition profiles", time.perf_counter() - t, None))
    from app.services.deep_recognition_service import DeepRecognitionService

    with session_scope() as s:
        svc = DeepRecognitionService.__new__(DeepRecognitionService)
        svc._session = s
        t = time.perf_counter()
        svc._load_incumbents_by_image()
        out.append(("job: recognition incumbents", time.perf_counter() - t, None))
    return out


def pump(app, rounds: int = 10) -> None:
    for _ in range(rounds):
        app.processEvents()


def run(db_path: str, profile_out: str | None, keep: bool, jobs: bool = False) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    tmp = Path(tempfile.mkdtemp(prefix="facelocal-bench-"))
    t = time.perf_counter()
    db = copy_database(db_path, tmp)
    copy_s = time.perf_counter() - t

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])

    profiler = None
    if profile_out:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()

    startup_start = time.perf_counter()
    from app.config import load_config
    from app.ui.main_window import MainWindow

    MainWindow._start_crop_repair_task = lambda self: None  # no writes to crops
    MainWindow._start_update_check = lambda self: None      # no network
    cfg = load_config(None)
    cfg.storage.db_path = str(db)
    win = MainWindow(config=cfg)
    win.show()
    pump(app, 20)
    startup_s = time.perf_counter() - startup_start

    results: list[tuple[str, float, float]] = [("startup", startup_s, BUDGETS["startup_s"])]

    # Background work started by start-up (async sidebar fill, first image,
    # thumbnails) runs right after the window appears. Let it settle and
    # report it separately, including the longest single UI stall, so it is
    # not attributed to whichever tab happens to be measured next.
    settle_busy, longest = 0.0, 0.0
    deadline = time.perf_counter() + 4.0
    while time.perf_counter() < deadline:
        t = time.perf_counter()
        app.processEvents()
        el = time.perf_counter() - t
        settle_busy += el
        longest = max(longest, el)
        time.sleep(0.005)
    results.append(("post-startup UI work (4 s)", settle_busy, 4.0))
    results.append(("longest single UI stall", longest, BUDGETS["tab_first_show_s"]))

    for idx in range(win._tabs.count()):
        t = time.perf_counter()
        win._tabs.setCurrentIndex(idx)
        pump(app)
        results.append((f"tab: {win._tabs.tabText(idx)}", time.perf_counter() - t,
                        BUDGETS["tab_first_show_s"]))
    win._tabs.setCurrentIndex(0)
    pump(app)

    results.append(("refresh_persons (UI time)", measure_refresh(app, win),
                    BUDGETS["refresh_persons_s"]))

    if profiler is not None:
        import io
        import pstats

        profiler.disable()
        buf = io.StringIO()
        pstats.Stats(profiler, stream=buf).sort_stats("cumulative").print_stats(60)
        Path(profile_out).write_text(buf.getvalue(), encoding="utf-8")

    results.append(("delete 400 persons", measure_delete(db), BUDGETS["delete_400_persons_s"]))

    if jobs:
        # Wall time incl. row fetching (app.perf's SLOW SQL hook only times
        # statement execution, so it does not see these loads in a quiet run).
        results.extend(run_jobs(db))

    try:
        from app.perf import report

        perf_report = report()
    except Exception:  # noqa: BLE001
        perf_report = ""

    print(f"\nDB copy: {copy_s:.1f} s  ({db_path} -> {db})")
    print(f"{'operation':<34}{'measured':>10}{'budget':>9}  ok")
    failed = 0
    for name, value, budget in results:
        if budget is None:
            print(f"{name:<34}{value:>9.2f}s{'':>8}   -")
            continue
        ok = value <= budget
        failed += 0 if ok else 1
        print(f"{name:<34}{value:>9.2f}s{budget:>8.1f}s  {'yes' if ok else 'NO'}")
    if perf_report:
        print("\n" + perf_report)
    win.hide()
    if not keep:
        try:
            from app.db import database

            if database._engine is not None:
                database._engine.dispose()
            shutil.rmtree(tmp, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True, help="database to benchmark (copied first)")
    parser.add_argument("--profile", default=None, help="write a cProfile report here")
    parser.add_argument("--keep", action="store_true", help="keep the temporary copy")
    parser.add_argument(
        "--jobs", action="store_true",
        help="also time data-heavy job paths: rescan (reads, never writes, the photo "
        "folders), recognition profiles and incumbents",
    )
    args = parser.parse_args()
    code = run(args.db, args.profile, args.keep, args.jobs)
    sys.stdout.flush()
    os._exit(code)  # skip Qt teardown of background workers


if __name__ == "__main__":
    main()
