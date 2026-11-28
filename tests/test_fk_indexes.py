"""Every foreign-key column must have an index whose first column is it.

Without one, SQLite scans the whole child table for every deleted parent row
(ON DELETE SET NULL / CASCADE checks). Deleting 400 persons took ~35 s instead
of ~50 ms because of two unindexed auto_assignments columns
(openspec change improve-app-performance).
"""

from __future__ import annotations

import sqlite3

from app.db.database import init_db


def unindexed_foreign_keys(con: sqlite3.Connection) -> list[str]:
    """``["table.column -> parent", ...]`` for FK columns without a leading index."""
    out = []
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for table in tables:
        leading = set()
        for idx in con.execute(f'PRAGMA index_list("{table}")').fetchall():
            cols = con.execute(f'PRAGMA index_info("{idx[1]}")').fetchall()
            if cols:
                leading.add(cols[0][2])
        pk = [r for r in con.execute(f'PRAGMA table_info("{table}")') if r[5] == 1]
        if pk:  # first primary-key column is indexed by the PK itself
            leading.add(min(pk, key=lambda r: r[5])[1])
        for fk in con.execute(f'PRAGMA foreign_key_list("{table}")').fetchall():
            if fk[3] not in leading:
                out.append(f"{table}.{fk[3]} -> {fk[2]}")
    return sorted(out)


def test_fresh_database_has_index_for_every_foreign_key(tmp_path):
    path = tmp_path / "fk.db"
    init_db(path)
    con = sqlite3.connect(path)
    assert unindexed_foreign_keys(con) == []


def test_guard_names_a_missing_index(tmp_path):
    path = tmp_path / "fk.db"
    init_db(path)
    con = sqlite3.connect(path)
    con.execute("DROP INDEX ix_auto_assignments_previous_person_id")
    assert unindexed_foreign_keys(con) == ["auto_assignments.previous_person_id -> persons"]


def test_old_database_gets_missing_fk_indexes(tmp_path):
    path = tmp_path / "old.db"
    init_db(path)
    con = sqlite3.connect(path)
    for name in ("ix_auto_assignments_previous_person_id",
                 "ix_auto_assignments_corrected_person_id", "ix_images_place_id"):
        con.execute(f"DROP INDEX {name}")
    con.commit()
    con.close()
    init_db(path)
    assert unindexed_foreign_keys(sqlite3.connect(path)) == []
