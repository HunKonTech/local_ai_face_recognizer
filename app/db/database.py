"""Database engine and session management.

All application code should obtain sessions via :func:`get_session` or
the :func:`session_scope` context manager.  The engine is created once
at startup via :func:`init_db`.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Base

log = logging.getLogger(__name__)

_engine: Engine | None = None
_SessionFactory: sessionmaker | None = None


def init_db(db_path: Path | str) -> Engine:
    """Create (or open) the SQLite database and run schema migrations.

    Call once at application startup.

    Args:
        db_path: Absolute or relative path to the SQLite file.
                 The parent directory is created if it does not exist.

    Returns:
        The SQLAlchemy :class:`Engine` instance.
    """
    global _engine, _SessionFactory

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    url = f"sqlite:///{db_path}"
    log.info("Opening database: %s", url)

    engine = create_engine(
        url,
        connect_args={"check_same_thread": False},
        echo=False,  # Set True to debug SQL
    )

    # Enable WAL mode for better concurrency (readers don't block writers)
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_conn, connection_record):  # noqa: ANN001
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA synchronous=NORMAL")
        # Wait up to 5s for a competing writer instead of failing immediately
        # with "database is locked" — background match jobs write concurrently
        # with foreground manual edits under WAL (single-writer).
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()
        # Cross-process change log: TEMP triggers tagged with this process's
        # origin (skipped until the tables exist; see pool recycle below).
        try:
            from app.services.change_watch_service import install_change_triggers

            install_change_triggers(dbapi_conn)
        except Exception:  # noqa: BLE001 - optional feature
            log.exception("Could not install change-log triggers")

    # Per-statement timing + slow-query warnings (negligible overhead).
    from app.perf import attach_sql_timing
    attach_sql_timing(engine)

    # Create all tables that don't exist yet (idempotent)
    Base.metadata.create_all(engine)

    # Add columns introduced in later versions to existing databases
    _migrate_add_columns(engine)
    _seed_genogram_catalogs(engine)
    _install_genogram_triggers(engine)

    # Connections opened before the schema existed lack the change-log
    # triggers; recycle the pool so every later connection installs them.
    engine.dispose()
    from app.services.change_watch_service import init_change_watch
    init_change_watch(engine)

    _engine = engine
    _SessionFactory = sessionmaker(bind=engine, expire_on_commit=False)

    # Initialise the image library service for this database path
    from app.services.image_library_service import init_image_library
    init_image_library(db_path)

    # The pairing index is keyed to the rows of one database
    from app.services.deoldified_pairing_service import invalidate_deoldified_index
    invalidate_deoldified_index()

    log.info("Database ready: %s tables", len(Base.metadata.tables))
    return engine


def _install_genogram_triggers(engine: Engine) -> None:
    """Permanent clean-up triggers for genogram tables (every delete path).

    * a birth event left without mother and father (FK SET NULL) is deleted;
    * a twin set left with fewer than two members is deleted.
    """
    statements = [
        """
        CREATE TRIGGER IF NOT EXISTS trg_pregnancy_orphan
        AFTER UPDATE OF mother_id, father_id ON pregnancies
        WHEN NEW.mother_id IS NULL AND NEW.father_id IS NULL
        BEGIN DELETE FROM pregnancies WHERE id = NEW.id; END
        """,
        """
        CREATE TRIGGER IF NOT EXISTS trg_twin_prune
        AFTER DELETE ON twin_members
        WHEN (SELECT COUNT(*) FROM twin_members WHERE twin_set_id = OLD.twin_set_id) < 2
        BEGIN DELETE FROM twin_sets WHERE id = OLD.twin_set_id; END
        """,
    ]
    with engine.connect() as conn:
        for sql in statements:
            conn.execute(text(sql))
        conn.commit()


def _seed_genogram_catalogs(engine: Engine) -> None:
    """Built-in genogram catalog rows (acquaintance contexts, ...); idempotent."""
    from sqlalchemy.orm import Session

    from app.db.genogram_models import seed_genogram_catalogs

    with Session(engine) as session:
        seed_genogram_catalogs(session)
        session.commit()


def _migrate_add_columns(engine: Engine) -> None:
    """Add columns that didn't exist in older schema versions (idempotent)."""
    new_columns = {
        "persons": [
            ("gender",               "VARCHAR(16)"),
            ("family_code",          "VARCHAR(64)"),
            ("external_family_code", "VARCHAR(128)"),
            ("name_prefix",          "VARCHAR(255)"),
            ("last_name",            "VARCHAR(255)"),
            ("first_name",           "VARCHAR(255)"),
            ("second_name",          "VARCHAR(255)"),
            ("nickname",             "VARCHAR(255)"),
            ("married_name",         "VARCHAR(255)"),
            ("birth_place",          "VARCHAR(512)"),
            ("birth_date",           "VARCHAR(64)"),
            ("death_place",          "VARCHAR(512)"),
            ("death_date",           "VARCHAR(64)"),
            ("notes",                "TEXT"),
            ("is_protected",         "BOOLEAN NOT NULL DEFAULT 0"),
            ("thumbnail_is_manual",  "BOOLEAN NOT NULL DEFAULT 0"),
            ("is_family_tree_member", "BOOLEAN NOT NULL DEFAULT 1"),
            ("is_deceased",          "BOOLEAN NOT NULL DEFAULT 0"),
            ("gender_identity",      "VARCHAR(16)"),
        ],
        "places": [
            ("thumbnail_is_manual",     "BOOLEAN NOT NULL DEFAULT 0"),
            ("place_type",              "VARCHAR(16) NOT NULL DEFAULT 'area'"),
            ("accuracy_radius_meters",  "FLOAT"),
            ("parent_id",               "INTEGER REFERENCES places(id) ON DELETE SET NULL"),
            ("settlement_name",         "VARCHAR(255)"),
            ("street_name",             "VARCHAR(255)"),
            ("house_number",            "VARCHAR(32)"),
            ("display_name",            "VARCHAR(512)"),
            ("coordinate_source",       "VARCHAR(32)"),
            ("is_exact_coordinate",     "BOOLEAN NOT NULL DEFAULT 0"),
        ],
        "images": [
            ("photo_date", "VARCHAR(128)"),
            ("estimated_date", "VARCHAR(128)"),
            ("relative_path", "VARCHAR(1024)"),
            ("place_id", "INTEGER REFERENCES places(id) ON DELETE SET NULL"),
            ("exif_latitude", "FLOAT"),
            ("exif_longitude", "FLOAT"),
            ("image_latitude", "FLOAT"),
            ("image_longitude", "FLOAT"),
            ("note", "TEXT"),
        ],
        "relationships": [
            ("start_date", "VARCHAR(64)"),
            ("end_date", "VARCHAR(64)"),
            ("marriage_place", "VARCHAR(512)"),
            ("couple_status", "VARCHAR(24)"),
            ("parent_kind", "VARCHAR(16)"),
            ("order_a", "INTEGER"),
            ("order_b", "INTEGER"),
        ],
        "faces": [
            ("assignment_source", "VARCHAR(32)"),
            ("assignment_confidence", "FLOAT"),
            ("assigned_at", "DATETIME"),
            ("quality_score", "FLOAT"),
            ("quality_reasons", "VARCHAR(256)"),
            ("is_low_quality", "BOOLEAN"),
            # NOTE: "landmarks" intentionally NOT here any more — blobs moved
            # to the face_blobs side table (_migrate_face_blobs).
            ("is_merge_excluded", "BOOLEAN NOT NULL DEFAULT 0"),
            ("auto_merged_from_unknown", "BOOLEAN NOT NULL DEFAULT 0"),
            ("auto_merge_review_status", "VARCHAR(16)"),
            ("auto_merge_source_person_id", "INTEGER"),
            ("auto_merge_confirmed_at", "DATETIME"),
            ("auto_merge_confirmed_by_user", "BOOLEAN NOT NULL DEFAULT 0"),
            ("auto_merge_decision_json", "TEXT"),
            ("is_uncertain_identification", "BOOLEAN NOT NULL DEFAULT 0"),
            ("identification_note", "TEXT"),
            ("label_review_status", "VARCHAR(16)"),
            ("embedding_consistency", "FLOAT"),
        ],
        "ignored_faces": [
            ("kind", "VARCHAR(16) NOT NULL DEFAULT 'person'"),
        ],
        # create_all() has already created training_runs (also on old DBs).
        "training_runs": [
            ("metrics_json", "TEXT"),
            ("measured_precision", "FLOAT"),
            ("n_reviewed", "INTEGER"),
        ],
    }
    with engine.connect() as conn:
        for table, cols in new_columns.items():
            existing = {
                row[1]
                for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
            }
            for col_name, col_type in cols:
                if col_name not in existing:
                    conn.execute(
                        text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}")
                    )
                    log.info("Migration: added column %s.%s", table, col_name)
        conn.commit()
    _migrate_face_blobs(engine)
    _migrate_add_indexes(engine)
    _migrate_person_groups(engine)
    _migrate_person_fields(engine)
    _migrate_change_log(engine)
    _migrate_tree_views(engine)
    _migrate_collage_locations_to_places(engine)
    _migrate_place_types(engine)
    _migrate_geocoding_tables(engine)
    _migrate_place_display_name(engine)
    _migrate_object_tagging(engine)
    _migrate_object_matching(engine)
    _migrate_deep_recognition_tables(engine)
    _refresh_query_planner_stats(engine)


def _refresh_query_planner_stats(engine: Engine) -> None:
    """Update SQLite's query-planner statistics so existing indexes are used.

    Without ``sqlite_stat1`` data the planner guesses index selectivity and can
    ignore a perfectly good index, so a large database's queries stay slow even
    though the indexes exist.  ``PRAGMA optimize`` (bounded by ``analysis_limit``
    so it stays cheap even on huge tables) refreshes those statistics for tables
    that changed meaningfully since last time.  Best-effort: a failure here never
    blocks startup.
    """
    try:
        with engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as conn:
            # Cap per-index sampling so this stays fast on large tables.
            conn.execute(text("PRAGMA analysis_limit=400"))
            conn.execute(text("PRAGMA optimize"))
        log.debug("Query-planner statistics refreshed (PRAGMA optimize)")
    except Exception as exc:  # noqa: BLE001 — statistics are an optimisation only
        log.warning("PRAGMA optimize failed (non-fatal): %s", exc)


def _migrate_face_blobs(engine: Engine) -> None:
    """Move embedding/landmark blobs from ``faces`` into ``face_blobs``.

    One-time migration: the inline blobs made every full scan of ``faces``
    read the whole table (~2 KB/row), which is why person counts, crop
    lookups and exports took seconds at scale.  Copies the bytes into the
    1:1 side table, then drops the old columns (SQLite ≥ 3.35; when DROP
    COLUMN is unavailable the stale columns are left in place — harmless,
    just not reclaimed).  Idempotent: a no-op once the columns are gone.
    """
    import time as _time

    with engine.begin() as conn:
        cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(faces)")).fetchall()
        }
        movable = [c for c in ("embedding", "landmarks") if c in cols]
        if not movable:
            return

        t0 = _time.perf_counter()
        # create_all normally creates face_blobs already; be defensive.
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS face_blobs (
                    face_id   INTEGER PRIMARY KEY
                        REFERENCES faces(id) ON DELETE CASCADE,
                    embedding BLOB,
                    landmarks BLOB
                )
                """
            )
        )
        select_cols = ", ".join(movable)
        not_null = " OR ".join(f"{c} IS NOT NULL" for c in movable)
        copied = conn.execute(
            text(
                f"INSERT OR IGNORE INTO face_blobs (face_id, {select_cols}) "
                f"SELECT id, {select_cols} FROM faces WHERE {not_null}"
            )
        ).rowcount

        # Drop each column INDEPENDENTLY (no early break): on a SQLite build
        # where DROP COLUMN fails for one, the other must still be attempted,
        # otherwise a half-dropped table would re-enter this migration on every
        # startup and keep retrying the same column.  The blob data is already
        # safely in face_blobs, so a column that cannot be dropped just stays
        # unused.
        n_dropped = 0
        for col in movable:
            try:
                conn.execute(text(f"ALTER TABLE faces DROP COLUMN {col}"))
                n_dropped += 1
            except Exception as exc:  # noqa: BLE001 — pre-3.35 SQLite
                log.warning(
                    "Migration: could not drop faces.%s (%s) — data already "
                    "copied to face_blobs, the stale column stays unused.",
                    col,
                    exc,
                )
        dropped = n_dropped == len(movable)

        log.info(
            "Migration: moved %d face blob row(s) to face_blobs in %.1fs "
            "(%d/%d old columns dropped)",
            copied,
            _time.perf_counter() - t0,
            n_dropped,
            len(movable),
        )

    if dropped and copied:
        # The copy briefly doubled the blob payload in the file; reclaim it.
        # One-time cost alongside the one-time migration.  VACUUM must run
        # outside a transaction.
        t1 = _time.perf_counter()
        with engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as conn:
            conn.execute(text("VACUUM"))
        log.info(
            "Migration: VACUUM after blob move took %.1fs",
            _time.perf_counter() - t1,
        )


def _migrate_deep_recognition_tables(engine: Engine) -> None:
    """Create the deep-recognition tables if missing (idempotent).

    training_runs records each training + recognition run of the deep engine;
    auto_assignments is the per-face review log behind the "automatic
    groupings" tab (confirm / correct / revert decisions feed back into
    training).
    """
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS training_runs (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode                VARCHAR(16) NOT NULL DEFAULT 'rescan',
                    started_at          DATETIME DEFAULT CURRENT_TIMESTAMP,
                    finished_at         DATETIME,
                    n_persons           INTEGER NOT NULL DEFAULT 0,
                    n_examples          INTEGER NOT NULL DEFAULT 0,
                    n_augmented         INTEGER NOT NULL DEFAULT 0,
                    validation_accuracy FLOAT,
                    data_fingerprint    VARCHAR(64),
                    model_path          TEXT,
                    notes               TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS auto_assignments (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    training_run_id     INTEGER NOT NULL
                        REFERENCES training_runs(id) ON DELETE CASCADE,
                    face_id             INTEGER NOT NULL
                        REFERENCES faces(id) ON DELETE CASCADE,
                    person_id           INTEGER NOT NULL
                        REFERENCES persons(id) ON DELETE CASCADE,
                    previous_person_id  INTEGER
                        REFERENCES persons(id) ON DELETE SET NULL,
                    previous_person_name VARCHAR(255),
                    corrected_person_id INTEGER
                        REFERENCES persons(id) ON DELETE SET NULL,
                    score               FLOAT NOT NULL DEFAULT 0.0,
                    status              VARCHAR(16) NOT NULL DEFAULT 'auto',
                    decision_json       TEXT,
                    created_at          DATETIME DEFAULT CURRENT_TIMESTAMP,
                    decided_at          DATETIME
                )
                """
            )
        )
        # Add decision_json to auto_assignments tables created before it existed.
        existing_aa = {
            row[1]
            for row in conn.execute(
                text("PRAGMA table_info(auto_assignments)")
            ).fetchall()
        }
        if "decision_json" not in existing_aa:
            conn.execute(
                text("ALTER TABLE auto_assignments ADD COLUMN decision_json TEXT")
            )
            log.info("Migration: added column auto_assignments.decision_json")
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_auto_assignments_training_run_id "
                "ON auto_assignments(training_run_id)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_auto_assignments_face_id "
                "ON auto_assignments(face_id)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_auto_assignments_person_id "
                "ON auto_assignments(person_id)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_auto_assignments_status "
                "ON auto_assignments(status)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_auto_assign_run_status "
                "ON auto_assignments(training_run_id, status)"
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS merge_decisions (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    suggestion_id       INTEGER,
                    candidate_person_id INTEGER,
                    target_person_id    INTEGER,
                    candidate_name      VARCHAR(255) NOT NULL,
                    target_name         VARCHAR(255) NOT NULL,
                    candidate_crop_path TEXT,
                    target_crop_path    TEXT,
                    confidence          FLOAT NOT NULL DEFAULT 0.0,
                    decision            VARCHAR(16) NOT NULL,
                    source              VARCHAR(16) NOT NULL DEFAULT 'manual',
                    decided_at          DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_merge_decisions_decision "
                "ON merge_decisions(decision)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_merge_decisions_decided_at "
                "ON merge_decisions(decided_at)"
            )
        )
    log.debug("Migration: deep recognition tables ensured")
    _migrate_face_vetoes(engine)


def _migrate_face_vetoes(engine: Engine) -> None:
    """Create face_vetoes and back-fill it once from legacy judgements.

    Before this table existed a "not this person" decision was stored only as a
    FaceCorrection pair against some *other* face of the person — the veto was
    lost as soon as that face moved.  The one-shot back-fill snapshots what
    those pairs mean *now* (face ↔ current person of the partner face) plus
    every reverted / corrected automatic assignment.  Idempotent: a flag row
    in ``schema_flags`` prevents re-deriving vetoes from later-moved faces.
    """
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS face_vetoes (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    face_id     INTEGER NOT NULL
                        REFERENCES faces(id) ON DELETE CASCADE,
                    person_id   INTEGER NOT NULL
                        REFERENCES persons(id) ON DELETE CASCADE,
                    source      VARCHAR(16),
                    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT ux_face_veto UNIQUE (face_id, person_id)
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_face_vetoes_face_id "
                "ON face_vetoes(face_id)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_face_vetoes_person_id "
                "ON face_vetoes(person_id)"
            )
        )
        conn.execute(
            text("CREATE TABLE IF NOT EXISTS schema_flags (name TEXT PRIMARY KEY)")
        )
        done = conn.execute(
            text("SELECT 1 FROM schema_flags WHERE name = 'face_vetoes_backfill'")
        ).first()
        if done is not None:
            return
        # Pair a → current person of b (and vice versa), never the face's own person.
        # created_at is explicit: the ORM-created table has no DB default, and
        # OR IGNORE would silently drop rows violating its NOT NULL.
        for this_col, other_col in (("face_id_a", "face_id_b"), ("face_id_b", "face_id_a")):
            conn.execute(
                text(
                    f"""
                    INSERT OR IGNORE INTO face_vetoes (face_id, person_id, source, created_at)
                    SELECT fc.{this_col}, other.person_id, 'migrated', CURRENT_TIMESTAMP
                    FROM face_corrections fc
                    JOIN faces other ON other.id = fc.{other_col}
                    JOIN faces this ON this.id = fc.{this_col}
                    WHERE fc.same_person = 0
                      AND other.person_id IS NOT NULL
                      AND (this.person_id IS NULL OR this.person_id != other.person_id)
                    """
                )
            )
        conn.execute(
            text(
                """
                INSERT OR IGNORE INTO face_vetoes (face_id, person_id, source, created_at)
                SELECT aa.face_id, aa.person_id, 'migrated', CURRENT_TIMESTAMP
                FROM auto_assignments aa
                JOIN faces f ON f.id = aa.face_id
                WHERE aa.status IN ('reverted', 'corrected')
                  AND (f.person_id IS NULL OR f.person_id != aa.person_id)
                """
            )
        )
        conn.execute(
            text("INSERT INTO schema_flags (name) VALUES ('face_vetoes_backfill')")
        )
    log.info("Migration: face_vetoes back-filled from legacy judgements")


def _migrate_object_tagging(engine: Engine) -> None:
    """Create the object-tagging tables if missing (idempotent).

    Objects are a domain entirely separate from face recognition: tagged_objects
    (the object identity), object_occurrences (one point per appearance in an
    image, future-proofed for bbox/polygon/AI), object_person_links (people
    related to the object) and object_aliases (merge provenance).
    """
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS tagged_objects (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    name                VARCHAR(255) NOT NULL,
                    description         TEXT,
                    notes               TEXT,
                    thumbnail_path      TEXT,
                    thumbnail_is_manual BOOLEAN NOT NULL DEFAULT 0,
                    created_at          DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at          DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_tagged_objects_name "
                "ON tagged_objects(name)"
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS object_occurrences (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    object_id        INTEGER NOT NULL
                        REFERENCES tagged_objects(id) ON DELETE CASCADE,
                    image_id         INTEGER NOT NULL
                        REFERENCES images(id) ON DELETE CASCADE,
                    point_x          INTEGER,
                    point_y          INTEGER,
                    bbox_x           INTEGER,
                    bbox_y           INTEGER,
                    bbox_w           INTEGER,
                    bbox_h           INTEGER,
                    polygon_json     TEXT,
                    geometry_type    VARCHAR(16) NOT NULL DEFAULT 'point',
                    detection_source VARCHAR(32) NOT NULL DEFAULT 'manual',
                    confidence       FLOAT,
                    note             TEXT,
                    created_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at       DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_object_occurrence "
                "ON object_occurrences(object_id, image_id, point_x, point_y)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_object_occ_image "
                "ON object_occurrences(image_id)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_object_occ_object "
                "ON object_occurrences(object_id)"
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS object_person_links (
                    object_id  INTEGER NOT NULL
                        REFERENCES tagged_objects(id) ON DELETE CASCADE,
                    person_id  INTEGER NOT NULL
                        REFERENCES persons(id) ON DELETE CASCADE,
                    role       VARCHAR(64) NOT NULL DEFAULT 'other',
                    note       VARCHAR(255),
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (object_id, person_id, role)
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_opl_person "
                "ON object_person_links(person_id)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_opl_object "
                "ON object_person_links(object_id)"
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS object_aliases (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    object_id        INTEGER NOT NULL
                        REFERENCES tagged_objects(id) ON DELETE CASCADE,
                    source_object_id INTEGER,
                    name             VARCHAR(255),
                    description      TEXT,
                    created_at       DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_object_aliases_object "
                "ON object_aliases(object_id)"
            )
        )
        # Pet data per object (add-genogram-style).
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS pets (
                    object_id  INTEGER PRIMARY KEY
                        REFERENCES tagged_objects(id) ON DELETE CASCADE,
                    species    VARCHAR(64),
                    sex        VARCHAR(8),
                    birth_date VARCHAR(64),
                    death_date VARCHAR(64),
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
    log.debug("Migration: object tagging tables ensured")


def _migrate_object_matching(engine: Engine) -> None:
    """Create the object-matching tables if missing (idempotent).

    Feature caches (image_features, object_patch_features) plus the review
    queue (object_match_suggestions) behind "recognise the same image region
    in other photos".  The descriptor blobs live in side tables so no existing
    query on images/object_occurrences gets slower.
    """
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS image_features (
                    image_id    INTEGER PRIMARY KEY
                        REFERENCES images(id) ON DELETE CASCADE,
                    descriptors BLOB,
                    keypoints   BLOB,
                    n_features  INTEGER NOT NULL DEFAULT 0,
                    img_w       INTEGER NOT NULL DEFAULT 0,
                    img_h       INTEGER NOT NULL DEFAULT 0,
                    work_scale  FLOAT NOT NULL DEFAULT 1.0,
                    params_hash VARCHAR(32) NOT NULL DEFAULT '',
                    computed_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS object_patch_features (
                    occurrence_id INTEGER PRIMARY KEY
                        REFERENCES object_occurrences(id) ON DELETE CASCADE,
                    object_id     INTEGER NOT NULL
                        REFERENCES tagged_objects(id) ON DELETE CASCADE,
                    descriptors   BLOB,
                    keypoints     BLOB,
                    n_features    INTEGER NOT NULL DEFAULT 0,
                    patch_w       INTEGER NOT NULL DEFAULT 0,
                    patch_h       INTEGER NOT NULL DEFAULT 0,
                    work_scale    FLOAT NOT NULL DEFAULT 1.0,
                    params_hash   VARCHAR(32) NOT NULL DEFAULT '',
                    computed_at   DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_opf_object "
                "ON object_patch_features(object_id)"
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS object_match_suggestions (
                    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                    object_id             INTEGER NOT NULL
                        REFERENCES tagged_objects(id) ON DELETE CASCADE,
                    image_id              INTEGER NOT NULL
                        REFERENCES images(id) ON DELETE CASCADE,
                    bbox_x                INTEGER NOT NULL,
                    bbox_y                INTEGER NOT NULL,
                    bbox_w                INTEGER NOT NULL,
                    bbox_h                INTEGER NOT NULL,
                    score                 FLOAT NOT NULL DEFAULT 0.0,
                    inliers               INTEGER NOT NULL DEFAULT 0,
                    scale                 FLOAT NOT NULL DEFAULT 1.0,
                    source_occurrence_id  INTEGER
                        REFERENCES object_occurrences(id) ON DELETE SET NULL,
                    created_occurrence_id INTEGER
                        REFERENCES object_occurrences(id) ON DELETE SET NULL,
                    status                VARCHAR(16) NOT NULL DEFAULT 'pending',
                    run_id                VARCHAR(64) NOT NULL DEFAULT '',
                    created_at            DATETIME DEFAULT CURRENT_TIMESTAMP,
                    reviewed_at           DATETIME
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_object_match "
                "ON object_match_suggestions(object_id, image_id, bbox_x, bbox_y)"
            )
        )
        for name, col in (
            ("ix_objmatch_object", "object_id"),
            ("ix_objmatch_image", "image_id"),
            ("ix_objmatch_status", "status"),
            ("ix_objmatch_run", "run_id"),
        ):
            conn.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS {name} "
                    f"ON object_match_suggestions({col})"
                )
            )
    log.debug("Migration: object matching tables ensured")


def _migrate_geocoding_tables(engine: Engine) -> None:
    """Create geocoding_cache and place_address_suggestions if missing."""
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS geocoding_cache (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_type      VARCHAR(32) NOT NULL,
                    query_text      VARCHAR(512) NOT NULL,
                    settlement_name VARCHAR(255),
                    street_name     VARCHAR(255),
                    house_number    VARCHAR(32),
                    result_json     TEXT NOT NULL,
                    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_geocoding_query "
                "ON geocoding_cache(query_type, query_text)"
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS place_address_suggestions (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    settlement_name VARCHAR(255) NOT NULL,
                    street_name     VARCHAR(255),
                    source          VARCHAR(32) NOT NULL DEFAULT 'user',
                    last_used_at    DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_address_suggestion "
                "ON place_address_suggestions(settlement_name, street_name)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_address_suggestion_settlement "
                "ON place_address_suggestions(settlement_name)"
            )
        )
    log.debug("Migration: geocoding tables ensured")


def _migrate_place_display_name(engine: Engine) -> None:
    """Backfill display_name/coordinate_source for legacy place rows (idempotent).

    Preserves existing free-text names: display_name defaults to name, and the
    coordinate source is tagged 'imported' so legacy coordinates are not mistaken
    for precise geocoded addresses.
    """
    with engine.begin() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            ).fetchall()
        }
        if "places" not in tables:
            return
        columns = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(places)")).fetchall()
        }
        if "display_name" in columns:
            conn.execute(
                text(
                    "UPDATE places SET display_name = name "
                    "WHERE display_name IS NULL OR display_name = ''"
                )
            )
        if "coordinate_source" in columns:
            # EXIF-sourced rows keep an 'exif' tag; everything else legacy → 'imported'.
            if "source" in columns:
                conn.execute(
                    text(
                        "UPDATE places SET coordinate_source = 'exif' "
                        "WHERE coordinate_source IS NULL AND source = 'exif'"
                    )
                )
            conn.execute(
                text(
                    "UPDATE places SET coordinate_source = 'imported' "
                    "WHERE coordinate_source IS NULL"
                )
            )
    log.debug("Migration: place display_name/coordinate_source backfilled")


def _migrate_place_types(engine: Engine) -> None:
    """Backfill place_type/accuracy_radius for legacy rows (idempotent).

    Existing places become "area" (the column default already handles new
    columns, but this also covers any NULL left by older partial migrations)
    and receive the area-sized accuracy radius when none was set.
    """
    default_radius = {"exact": 50.0, "area": 5000.0, "region": 50000.0}
    with engine.begin() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            ).fetchall()
        }
        if "places" not in tables:
            return
        columns = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(places)")).fetchall()
        }
        if "place_type" not in columns:
            return
        conn.execute(
            text("UPDATE places SET place_type = 'area' WHERE place_type IS NULL")
        )
        if "accuracy_radius_meters" in columns:
            for place_type, radius in default_radius.items():
                conn.execute(
                    text(
                        "UPDATE places SET accuracy_radius_meters = :r "
                        "WHERE accuracy_radius_meters IS NULL AND place_type = :t"
                    ),
                    {"r": radius, "t": place_type},
                )
    log.debug("Migration: place_type/accuracy_radius backfilled")


def _migrate_add_indexes(engine: Engine) -> None:
    """Create indexes used by person/image and family queries."""
    statements = [
        "CREATE INDEX IF NOT EXISTS ix_persons_gender ON persons(gender)",
        # Genogram link tables (add-genogram-emotional-lines).
        "CREATE INDEX IF NOT EXISTS ix_acq_context ON acquaintance_links(context_code)",
        # Family code validation/uniqueness is soft since the user-editable
        # scheme feature: the editor dialog warns about format problems and
        # duplicate identity codes (FamilyService.ensure_unique_family_code),
        # but the user may explicitly save anyway, so the DB must not enforce
        # uniqueness. Older databases had an unconditional unique index on
        # family_code (from the column-level unique=True) or a partial ux_
        # index; drop them all and keep plain lookup indexes only.
        "DROP INDEX IF EXISTS ix_persons_family_code",
        "DROP INDEX IF EXISTS ux_persons_family_code",
        "CREATE INDEX IF NOT EXISTS ix_persons_family_code ON persons(family_code)",
        "DROP INDEX IF EXISTS ux_persons_external_family_code",
        "CREATE INDEX IF NOT EXISTS ix_persons_external_family_code ON persons(external_family_code)",
        "CREATE INDEX IF NOT EXISTS ix_faces_person_image ON faces(person_id, image_id)",
        "CREATE INDEX IF NOT EXISTS ix_faces_image_person ON faces(image_id, person_id)",
        # Covering index for person-list/sidebar aggregates.  The faces table
        # rows embed ~2 KB embedding blobs, so ANY full scan reads the whole
        # table (hundreds of MB at scale); counting faces or picking the
        # best-confidence crop per person took many seconds.  This index
        # answers those queries without touching the table: 7–13 s → 10–60 ms
        # at 100k faces.
        (
            "CREATE INDEX IF NOT EXISTS ix_faces_person_listing "
            "ON faces(person_id, is_excluded, confidence DESC, crop_path, image_id)"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_faces_auto_merge_review "
            "ON faces(auto_merge_review_status)"
        ),
        # The UniqueConstraint(face_id_a, face_id_b) only indexes lookups by
        # face_id_a (the leftmost prefix); re-recognition and clustering also
        # filter/join on face_id_b, which was otherwise a full table scan.
        (
            "CREATE INDEX IF NOT EXISTS ix_face_corrections_b "
            "ON face_corrections(face_id_b)"
        ),
        "CREATE INDEX IF NOT EXISTS ix_places_type ON places(place_type)",
        "CREATE INDEX IF NOT EXISTS ix_places_parent ON places(parent_id)",
        (
            "CREATE INDEX IF NOT EXISTS ix_relationship_type_a "
            "ON relationships(relationship_type, person_a_id)"
        ),
        (
            "CREATE INDEX IF NOT EXISTS ix_relationship_type_b "
            "ON relationships(relationship_type, person_b_id)"
        ),
        # Foreign keys with ON DELETE SET NULL need an index on the child
        # column, or SQLite scans the child table for every deleted parent:
        # deleting 400 persons took ~35 s instead of ~50 ms because of the
        # two auto_assignments columns (improve-app-performance, task 2.1).
        # Names match SQLAlchemy's index=True naming, so fresh DBs agree.
        "CREATE INDEX IF NOT EXISTS ix_auto_assignments_previous_person_id "
        "ON auto_assignments(previous_person_id)",
        "CREATE INDEX IF NOT EXISTS ix_auto_assignments_corrected_person_id "
        "ON auto_assignments(corrected_person_id)",
        "CREATE INDEX IF NOT EXISTS ix_recognition_merge_log_matched_person_id "
        "ON recognition_merge_log(matched_person_id)",
        "CREATE INDEX IF NOT EXISTS ix_family_tree_settings_default_root_person_id "
        "ON family_tree_settings(default_root_person_id)",
        "CREATE INDEX IF NOT EXISTS ix_images_place_id ON images(place_id)",
        # Scan lookups: relative-path re-attach and moved-file re-link by hash
        # did a full images scan per new file without these (perf task 2.3).
        "CREATE INDEX IF NOT EXISTS ix_images_relative_path ON images(relative_path)",
        "CREATE INDEX IF NOT EXISTS ix_images_file_hash ON images(file_hash)",
        "CREATE INDEX IF NOT EXISTS ix_object_match_suggestions_source_occurrence_id "
        "ON object_match_suggestions(source_occurrence_id)",
        "CREATE INDEX IF NOT EXISTS ix_object_match_suggestions_created_occurrence_id "
        "ON object_match_suggestions(created_occurrence_id)",
    ]
    with engine.begin() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            ).fetchall()
        }
        columns: dict[str, set[str]] = {}
        for stmt in statements:
            if "relationships" in stmt and "relationships" not in tables:
                continue
            m = re.search(r" ON (\w+)\((\w+)", stmt)
            if m and stmt.startswith("CREATE"):
                table, column = m.group(1), m.group(2)
                if table not in tables:
                    continue
                if table not in columns:
                    columns[table] = {
                        r[1] for r in conn.execute(text(f'PRAGMA table_info("{table}")'))
                    }
                if column not in columns[table]:
                    continue
            conn.execute(text(stmt))


def _migrate_person_groups(engine: Engine) -> None:
    """Create person_groups and person_group_memberships tables if missing (idempotent)."""
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS person_groups (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    name      VARCHAR(255) NOT NULL,
                    description TEXT,
                    color     VARCHAR(32),
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_person_groups_name "
                "ON person_groups(name)"
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS person_group_memberships (
                    person_id INTEGER NOT NULL
                        REFERENCES persons(id) ON DELETE CASCADE,
                    group_id  INTEGER NOT NULL
                        REFERENCES person_groups(id) ON DELETE CASCADE,
                    PRIMARY KEY (person_id, group_id)
                )
                """
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_pgm_group_id "
                "ON person_group_memberships(group_id)"
            )
        )
    log.debug("Migration: person_groups tables ensured")


def _migrate_person_fields(engine: Engine) -> None:
    """Ensure custom person field tables + indexes exist (idempotent).

    ``create_all`` normally creates both tables; this is the defensive
    fallback and adds the NOCASE unique label index if it is missing.
    """
    with engine.begin() as conn:
        conn.execute(text(
            """
            CREATE TABLE IF NOT EXISTS person_field_definitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label VARCHAR(255) COLLATE NOCASE NOT NULL,
                field_type VARCHAR(16) NOT NULL DEFAULT 'text',
                sort_order INTEGER NOT NULL DEFAULT 0,
                created_at DATETIME,
                updated_at DATETIME
            )
            """
        ))
        conn.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS ux_person_field_definitions_label "
            "ON person_field_definitions(label)"
        ))
        conn.execute(text(
            """
            CREATE TABLE IF NOT EXISTS person_field_values (
                person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
                field_id INTEGER NOT NULL
                    REFERENCES person_field_definitions(id) ON DELETE CASCADE,
                value TEXT NOT NULL,
                updated_at DATETIME,
                PRIMARY KEY (person_id, field_id)
            )
            """
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_person_field_values_field_id "
            "ON person_field_values(field_id)"
        ))
    log.debug("Migration: person field tables ensured")


def _migrate_change_log(engine: Engine) -> None:
    """Ensure the cross-process ``change_log`` table exists (idempotent)."""
    with engine.begin() as conn:
        conn.execute(text(
            """
            CREATE TABLE IF NOT EXISTS change_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                table_name VARCHAR(64) NOT NULL,
                row_id INTEGER,
                op VARCHAR(1) NOT NULL,
                origin VARCHAR(32) NOT NULL,
                changed_at FLOAT NOT NULL
            )
            """
        ))
    log.debug("Migration: change_log ensured")


def _migrate_tree_views(engine: Engine) -> None:
    """Ensure Tree Studio's ``family_tree_views`` table exists (idempotent)."""
    with engine.begin() as conn:
        conn.execute(text(
            """
            CREATE TABLE IF NOT EXISTS family_tree_views (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(255) COLLATE NOCASE NOT NULL,
                state_json TEXT NOT NULL,
                created_at DATETIME,
                updated_at DATETIME
            )
            """
        ))
        conn.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS ux_family_tree_views_name "
            "ON family_tree_views(name)"
        ))
    log.debug("Migration: family_tree_views ensured")


def _migrate_collage_locations_to_places(engine: Engine) -> None:
    """Promote legacy collage node location text to reusable Place records."""
    with engine.begin() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            ).fetchall()
        }
        if not {"places", "images", "collage_nodes"}.issubset(tables):
            return

        rows = conn.execute(
            text(
                """
                SELECT DISTINCT TRIM(location) AS name
                FROM collage_nodes
                WHERE image_id IS NOT NULL
                  AND location IS NOT NULL
                  AND TRIM(location) != ''
                """
            )
        ).fetchall()

        created = 0
        for row in rows:
            name = row[0]
            existing = conn.execute(
                text("SELECT id FROM places WHERE lower(name) = lower(:name) LIMIT 1"),
                {"name": name},
            ).fetchone()
            if existing is None:
                conn.execute(
                    text(
                        """
                        INSERT INTO places
                            (name, is_anonymous, source, created_at, updated_at)
                        VALUES
                            (:name, 0, 'legacy_collage', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                        """
                    ),
                    {"name": name},
                )
                created += 1

        updated = conn.execute(
            text(
                """
                UPDATE images
                SET place_id = (
                    SELECT p.id
                    FROM collage_nodes cn
                    JOIN places p ON lower(p.name) = lower(TRIM(cn.location))
                    WHERE cn.image_id = images.id
                      AND cn.location IS NOT NULL
                      AND TRIM(cn.location) != ''
                    ORDER BY cn.id
                    LIMIT 1
                )
                WHERE place_id IS NULL
                  AND EXISTS (
                    SELECT 1
                    FROM collage_nodes cn
                    WHERE cn.image_id = images.id
                      AND cn.location IS NOT NULL
                      AND TRIM(cn.location) != ''
                  )
                """
            )
        ).rowcount

    if created or updated:
        log.info(
            "Migration: promoted collage locations to places (created=%d, linked=%d)",
            created,
            updated,
        )


UNKNOWN_PERSON_NAME = "Ismeretlen"


def ensure_unknown_person() -> None:
    """Create the protected 'Ismeretlen' person if it does not yet exist."""
    from app.db.models import Person

    with session_scope() as session:
        existing = (
            session.query(Person)
            .filter(Person.is_protected == True)  # noqa: E712
            .first()
        )
        if existing is None:
            session.add(
                Person(
                    name=UNKNOWN_PERSON_NAME,
                    is_auto_named=False,
                    is_protected=True,
                )
            )
            log.info("Created protected person: '%s'", UNKNOWN_PERSON_NAME)


def checkpoint_wal() -> None:
    """Fold the WAL back into the DB after a long write job (non-blocking).

    PASSIVE never waits for readers or writers; it just keeps the WAL from
    growing so later commits and readers stay fast (perf task 2.3).
    """
    if _engine is None:
        return
    try:
        with _engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA wal_checkpoint(PASSIVE)")
    except Exception:  # noqa: BLE001 - housekeeping only
        log.debug("WAL checkpoint skipped", exc_info=True)


def get_engine() -> Engine:
    """Return the application-level engine (must call :func:`init_db` first)."""
    if _engine is None:
        raise RuntimeError("Database not initialised — call init_db() first.")
    return _engine


def get_session() -> Session:
    """Create and return a new :class:`Session`.

    The caller is responsible for closing it.  Prefer :func:`session_scope`
    for automatic commit/rollback handling.
    """
    if _SessionFactory is None:
        raise RuntimeError("Database not initialised — call init_db() first.")
    return _SessionFactory()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Provide a transactional session scope.

    Commits on clean exit, rolls back on any exception, always closes.

    Usage::

        with session_scope() as session:
            session.add(some_object)
    """
    session = get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
