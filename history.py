"""Saves every prediction run in a small SQLite file, history.db."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DATABASE_PATH = Path(__file__).resolve().parent / "history.db"


def connect():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def create_tables():
    with closing(connect()) as connection, connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                name       TEXT NOT NULL,
                source     TEXT NOT NULL CHECK (source IN ('dataset', 'upload')),
                model      TEXT NOT NULL,
                created_at TEXT NOT NULL,
                total      INTEGER NOT NULL,
                high       INTEGER NOT NULL,
                medium     INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                run_id    INTEGER NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
                position  INTEGER NOT NULL,      -- 1 = riskiest
                component TEXT NOT NULL,
                score     REAL NOT NULL,
                risk      TEXT NOT NULL CHECK (risk IN ('High', 'Medium', 'Low')),
                defective INTEGER,               -- the real label, NULL if unknown
                features  TEXT NOT NULL,         -- JSON
                PRIMARY KEY (run_id, position)
            );
        """)


def save_run(name, source, model_name, scored, features):
    """`scored` is the output of score_components: riskiest first."""
    counts = scored["risk"].value_counts()
    labels = scored["defective"] if "defective" in scored else [None] * len(scored)

    with closing(connect()) as connection, connection:
        run_id = connection.execute("""
            INSERT INTO runs (name, source, model, created_at, total, high, medium)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (name, source, model_name,
              datetime.now(timezone.utc).isoformat(timespec="seconds"), len(scored),
              int(counts.get("High", 0)), int(counts.get("Medium", 0)))).lastrowid

        connection.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?)", [
            (run_id, position, component, float(score), risk,
             None if label is None else int(label), json.dumps(values))
            for position, (component, score, risk, label, values) in enumerate(zip(
                scored["component"], scored["score"], scored["risk"], labels,
                scored[features].to_dict("records"),
            ), start=1)
        ])
    return run_id


def get_runs():
    with closing(connect()) as connection:
        return connection.execute("SELECT * FROM runs ORDER BY run_id DESC").fetchall()


def get_run(run_id):
    with closing(connect()) as connection:
        return connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()


def delete_run(run_id):
    with closing(connect()) as connection, connection:
        connection.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))


def get_predictions(run_id, risk="", search="", limit=50, offset=0):
    """One page of the ranking, plus how many rows match in total."""
    where = """
        FROM predictions
        WHERE run_id = :run AND (:risk = '' OR risk = :risk)
          AND (:search = '' OR instr(lower(component), lower(:search)) > 0)
    """
    values = {"run": run_id, "risk": risk, "search": search, "limit": limit, "offset": offset}
    with closing(connect()) as connection:
        total = connection.execute("SELECT COUNT(*) " + where, values).fetchone()[0]
        rows = connection.execute(
            "SELECT * " + where + " ORDER BY position LIMIT :limit OFFSET :offset", values
        ).fetchall()
    return [read_row(row) for row in rows], total


def get_prediction(run_id, position):
    with closing(connect()) as connection:
        row = connection.execute(
            "SELECT * FROM predictions WHERE run_id = ? AND position = ?", (run_id, position)
        ).fetchone()
    return read_row(row) if row else None


def get_review_result(run_id, share=0.20):
    """For runs with known labels: defects inside the riskiest `share` of the list."""
    with closing(connect()) as connection:
        return connection.execute("""
            SELECT COUNT(defective) AS labelled,
                   SUM(defective) AS defects,
                   SUM(CASE WHEN position <= ROUND(:share * (
                           SELECT COUNT(*) FROM predictions WHERE run_id = :run
                       )) THEN defective ELSE 0 END) AS found
            FROM predictions WHERE run_id = :run
        """, {"run": run_id, "share": share}).fetchone()


def read_row(row):
    return {**dict(row), "features": json.loads(row["features"])}
