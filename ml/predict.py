"""Scores components with the trained model and explains each score."""

import io
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ml.features import FEATURES, measure_release
from ml.train import MODEL_PATH

MAX_FILE_BYTES = 2_000_000
MAX_TOTAL_BYTES = 200_000_000


class InputError(Exception):
    """A problem with the user's input. The message is shown to the user."""


def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def score_components(bundle, data):
    """Adds score and risk, and puts the riskiest component first."""
    scores = bundle["model"].predict_proba(data[bundle["features"]])[:, 1]
    risk = np.select(
        [scores >= bundle["high"], scores >= bundle["medium"]], ["High", "Medium"], "Low"
    )
    return data.assign(score=scores, risk=risk).sort_values(
        ["score", "component"], ascending=[False, True]
    )


def explain(bundle, features):
    """How much each feature pushed the score up (+) or down (-).

    Only possible for logistic regression, whose score is a simple sum of
    weight x standardised value. Returns [] for other models.
    """
    model = bundle["model"]
    if not hasattr(model, "steps") or not isinstance(model[-1], LogisticRegression):
        return []
    row = pd.DataFrame([features])[bundle["features"]]
    parts = model[:-1].transform(row)
    parts = np.asarray(parts)[0] * model[-1].coef_[0]
    return sorted(zip(bundle["features"], parts.round(3).tolist()), key=lambda p: -abs(p[1]))


# ---------------------------------------------------- the user's own Java code

def read_java_files(upload):
    """Reads .java files from a zip in memory. Nothing is written to disk."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(upload))
    except zipfile.BadZipFile:
        raise InputError("That file is not a valid .zip archive.")

    files, total = {}, 0
    for item in archive.infolist():
        if not item.filename.endswith(".java") or item.file_size > MAX_FILE_BYTES:
            continue
        total += item.file_size
        if total > MAX_TOTAL_BYTES:   # stops a tiny zip that unpacks to a huge size
            raise InputError("The archive is too large once unpacked (limit 200 MB).")
        files[item.filename] = archive.read(item).decode("utf-8", errors="replace")

    if not files:
        raise InputError("No .java files were found in the archive.")
    return remove_top_folder(files)


def remove_top_folder(files):
    """GitHub puts everything in "project-1.2/". Without this, no file name would
    match between two versions and every file would look new."""
    tops = {name.split("/", 1)[0] for name in files}
    if len(tops) == 1 and all("/" in name for name in files):
        return {name.split("/", 1)[1]: source for name, source in files.items()}
    return files


def measure_project(current, previous):
    measured = measure_release(current, measure_release(previous))
    rows = [{"component": path, **item["features"]} for path, item in measured.items()]
    return pd.DataFrame(rows)[["component", *FEATURES]]
