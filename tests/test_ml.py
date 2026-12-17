import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from ml.data import load_dataset, split_by_release
from ml.features import FEATURES
from ml.predict import InputError, explain, measure_project, read_java_files, score_components
from ml.train import best_threshold, defects_found_in_top, evaluate, make_candidates


@pytest.fixture(scope="module")
def data():
    return load_dataset()


@pytest.fixture(scope="module")
def bundle(data):
    sample = data[data["project"] == "hive"]
    model, features = make_candidates()["Logistic regression"]
    model.fit(sample[features], sample["defective"])
    return {"model": model, "features": features, "high": 0.7, "medium": 0.4, "name": "test"}


def make_zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


# ------------------------------------------------------------- no data leakage

def test_the_split_never_trains_on_the_future(data):
    train, validation, test = split_by_release(data)

    assert len(train) + len(validation) + len(test) == len(data)
    for project in data["project"].unique():
        def orders(part):
            return part.loc[part["project"] == project, "release_order"]

        assert orders(test).nunique() == 1
        assert orders(validation).max() < orders(test).min()
        if len(orders(train)):
            assert orders(train).max() < orders(validation).min()


def test_the_answer_is_not_a_feature(data):
    assert "defective" not in FEATURES
    assert data[FEATURES].corrwith(data["defective"]).abs().max() < 0.5


def test_dataset_is_complete(data):
    assert not data.isna().any().any()
    assert not data.duplicated(["project", "release", "component"]).any()
    assert (data[FEATURES] >= 0).all().all()


# ------------------------------------------------------------- the measurements

def test_evaluate_counts():
    rows = pd.DataFrame({"project": "p", "release": "1", "defective": [1, 1, 0, 0, 0]})
    result = evaluate(rows, np.array([0.9, 0.2, 0.8, 0.1, 0.1]), threshold=0.5)

    assert (result["true_positives"], result["false_negatives"]) == (1, 1)
    assert (result["false_positives"], result["true_negatives"]) == (1, 2)
    assert result["precision"] == result["recall"] == result["f1"] == 0.5


def test_best_threshold_separates_perfect_scores():
    threshold = best_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.7, 0.9]))
    assert threshold == 0.7


def test_top_share_is_taken_from_each_release():
    rows = pd.DataFrame({
        "project": "p", "release": ["1"] * 5 + ["2"] * 5, "defective": [1, 0, 0, 0, 0] * 2,
    })
    scores = np.array([.9, .1, .1, .1, .1, .3, .2, .1, .1, .1])
    assert defects_found_in_top(rows, scores, share=0.2) == 1


# ------------------------------------------------------------------ prediction

def test_scores_are_ranked_and_labelled(data, bundle):
    scored = score_components(bundle, data.head(200))

    assert scored["score"].is_monotonic_decreasing
    assert scored["score"].between(0, 1).all()
    assert (scored.loc[scored["score"] >= 0.7, "risk"] == "High").all()
    assert (scored.loc[scored["score"] < 0.4, "risk"] == "Low").all()


def test_explanation_adds_up_to_the_score(data, bundle):
    row = data[FEATURES].iloc[0].to_dict()
    total = sum(value for _, value in explain(bundle, row)) + bundle["model"][-1].intercept_[0]
    expected = bundle["model"].predict_proba(data[FEATURES].head(1))[0, 1]

    assert 1 / (1 + np.exp(-total)) == pytest.approx(expected, abs=0.01)


def test_uploaded_versions_are_compared():
    # The top folder has the version in its name, as in a GitHub download
    old = read_java_files(make_zip({"app-1.0/src/A.java": "class A {\n}", "app-1.0/src/B.java": "class B {\n}"}))
    new = read_java_files(make_zip({
        "app-1.1/src/A.java": "class A {\nint x;\n}",
        "app-1.1/src/B.java": "class B {\n}",
        "app-1.1/src/C.java": "class C {\n}",
        "app-1.1/readme.md": "ignored",
    }))
    rows = measure_project(new, old).set_index("component")

    assert list(rows.index) == ["src/A.java", "src/B.java", "src/C.java"]
    assert rows["lines_added"].tolist() == [1, 0, 2]
    assert rows["is_new"].tolist() == [0, 0, 1]
    assert rows["releases_changed"].tolist() == [1, 0, 0]


@pytest.mark.parametrize("upload", [b"not a zip", make_zip({"a.txt": "hello"})])
def test_bad_uploads_have_a_clear_message(upload):
    with pytest.raises(InputError):
        read_java_files(upload)
