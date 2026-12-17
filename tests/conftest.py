import pytest

import history


@pytest.fixture(autouse=True)
def temporary_history(monkeypatch, tmp_path):
    monkeypatch.setattr(history, "DATABASE_PATH", tmp_path / "test.db")
    history.create_tables()
