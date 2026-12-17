import io

import pytest

import app as web
import history
from ml.train import MODEL_PATH
from tests.test_ml import make_zip

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run python -m ml.train first")


@pytest.fixture
def client():
    web.median_features.cache_clear()
    return web.app.test_client()


@pytest.fixture
def run_id(client):
    client.post("/runs/dataset", data={"project": "groovy"})
    return history.get_runs()[0]["run_id"]


def test_every_page_opens(client, run_id):
    for path in ("/", "/runs", "/dataset", "/evaluation", f"/runs/{run_id}",
                 f"/runs/{run_id}/components/1"):
        assert client.get(path).status_code == 200, path


def test_run_is_saved_in_history(client, run_id):
    run = history.get_run(run_id)
    assert run["name"] == "groovy 1_6_BETA_2"
    assert run["total"] == 884
    assert b"groovy 1_6_BETA_2" in client.get("/runs").data


def test_filters_and_search(client, run_id):
    high, total = history.get_predictions(run_id, risk="High", limit=10)
    assert total == history.get_run(run_id)["high"]
    assert all(row["risk"] == "High" for row in high)

    name = high[0]["component"].split("/")[-1]
    assert name.encode() in client.get(f"/runs/{run_id}?search={name}").data
    assert b"No files match" in client.get(f"/runs/{run_id}?search=nothing-like-this").data


def test_real_labels_are_hidden_until_asked(client, run_id):
    assert b"Really had a bug" not in client.get(f"/runs/{run_id}").data
    assert b"Really had a bug" in client.get(f"/runs/{run_id}?labels=1").data


def test_upload(client):
    response = client.post("/runs/upload", data={
        "name": "My shop",
        "current": (io.BytesIO(make_zip({"src/A.java": "class A {\nint x;\n}"})), "new.zip"),
        "previous": (io.BytesIO(make_zip({"src/A.java": "class A {\n}"})), "old.zip"),
    }, follow_redirects=True)
    assert b"My shop" in response.data and b"A.java" in response.data


def test_bad_upload_explains_the_problem(client):
    response = client.post("/runs/upload", data={
        "current": (io.BytesIO(b"nonsense"), "new.zip"),
        "previous": (io.BytesIO(b"nonsense"), "old.zip"),
    }, follow_redirects=True)
    assert b"not a valid .zip" in response.data
    assert history.get_runs() == []


def test_delete_run(client, run_id):
    client.post(f"/runs/{run_id}/delete")
    assert client.get(f"/runs/{run_id}").status_code == 404


@pytest.mark.parametrize("query", [
    "project=hive&release=0.12.0", "label=1&feature=lines_added", "min_lines=999999999",
    "project=unknown", "feature=defective", "feature=is_new", "min_lines=abc",
])
def test_dataset_filters_never_crash(client, query):
    assert client.get(f"/dataset?{query}").status_code == 200


def test_unknown_things(client, run_id):
    assert client.get("/runs/999").status_code == 404
    assert client.get(f"/runs/{run_id}/components/99999").status_code == 404
    assert client.post("/runs/dataset", data={"project": "nope"}).status_code == 400
