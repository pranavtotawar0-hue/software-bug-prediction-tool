import json
from datetime import datetime
from functools import lru_cache

import pandas as pd
from flask import Flask, abort, flash, redirect, render_template, request, url_for

import history
from ml.data import load_dataset, split_by_release
from ml.features import CHANGE_HISTORY, FEATURES, SIZE_AND_COMPLEXITY
from ml.predict import (
    InputError, explain, load_model, measure_project, read_java_files, score_components,
)
from ml.train import METRICS_PATH

PAGE_SIZE = 50

FEATURE_NAMES = {
    "code_lines": "Lines of code", "comment_ratio": "Comment share", "methods": "Methods",
    "imports": "Imports", "complexity": "Complexity (decisions)",
    "complexity_per_method": "Complexity per method", "max_nesting": "Deepest nesting",
    "lines_added": "Lines added", "lines_deleted": "Lines deleted",
    "change_ratio": "Change compared with size", "is_new": "New file",
    "releases_seen": "Earlier releases", "releases_changed": "Releases with changes",
}

app = Flask(__name__)
app.secret_key = "only-used-for-flash-messages"
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024   # uploads up to 50 MB
app.jinja_env.globals["FEATURE_NAMES"] = FEATURE_NAMES
history.create_tables()


@lru_cache(maxsize=1)
def dataset():
    return load_dataset()


@lru_cache(maxsize=1)
def model():
    return load_model()


@app.template_filter("when")
def when(value):
    return datetime.fromisoformat(value).astimezone().strftime("%d %b %Y, %H:%M")


@app.template_filter("percent")
def percent(value, digits=1):
    return f"{value * 100:.{digits}f}%"


@app.template_filter("number")
def number(value):
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


@app.before_request
def need_model():
    if request.endpoint != "static" and model() is None:
        model.cache_clear()   # look again next time, in case it has been trained
        return render_template("not_trained.html"), 503


# ------------------------------------------------------------------ new run

@app.get("/")
def index():
    _, _, newest = split_by_release(dataset())
    releases = (
        newest.groupby(["project", "release"]).size().reset_index(name="components")
        .to_dict("records")
    )
    return render_template("index.html", releases=releases, runs=history.get_runs()[:5])


@app.post("/runs/dataset")
def run_dataset():
    _, _, newest = split_by_release(dataset())
    project = request.form.get("project", "")
    rows = newest[newest["project"] == project]
    if rows.empty:
        abort(400, "Unknown project")
    return save_and_show(f"{project} {rows['release'].iloc[0]}", "dataset", rows)


@app.post("/runs/upload")
def run_upload():
    current, previous = request.files.get("current"), request.files.get("previous")
    if not current or not previous:
        flash("Choose both zip files: the version to check and the version before it.")
        return redirect(url_for("index"))
    try:
        rows = measure_project(read_java_files(current.read()), read_java_files(previous.read()))
    except InputError as error:
        flash(str(error))
        return redirect(url_for("index"))
    name = request.form.get("name", "").strip()[:100] or current.filename
    return save_and_show(name, "upload", rows)


def save_and_show(name, source, rows):
    scored = score_components(model(), rows)
    run_id = history.save_run(name, source, model()["name"], scored, FEATURES)
    return redirect(url_for("show_run", run_id=run_id))


@app.errorhandler(413)
def too_large(error):
    flash("The upload is too large. The limit is 50 MB in total.")
    return redirect(url_for("index"))


# ------------------------------------------------------------------ results

@app.get("/runs")
def list_runs():
    return render_template("runs.html", runs=history.get_runs())


def get_run_or_404(run_id):
    return history.get_run(run_id) or abort(404)


@app.get("/runs/<int:run_id>")
def show_run(run_id):
    run = get_run_or_404(run_id)
    risk = request.args.get("risk", "")
    search = request.args.get("search", "").strip()
    page = max(request.args.get("page", 1, type=int), 1)
    rows, total = history.get_predictions(
        run_id, risk, search, PAGE_SIZE, (page - 1) * PAGE_SIZE
    )
    return render_template(
        "run.html", run=run, rows=rows, total=total, risk=risk, search=search, page=page,
        pages=max((total + PAGE_SIZE - 1) // PAGE_SIZE, 1),
        review=history.get_review_result(run_id),
        show_labels=request.args.get("labels") == "1",
    )


@app.get("/runs/<int:run_id>/components/<int:position>")
def show_component(run_id, position):
    run = get_run_or_404(run_id)
    row = history.get_prediction(run_id, position) or abort(404)
    # "Normal" is the median file of the same run
    medians = median_features(run_id)
    parts = explain(model(), row["features"])
    return render_template(
        "component.html", run=run, row=row, medians=medians, parts=parts,
        largest=max((abs(value) for _, value in parts), default=1) or 1,
        groups=[("Size and complexity", SIZE_AND_COMPLEXITY), ("Change history", CHANGE_HISTORY)],
    )


@lru_cache(maxsize=32)
def median_features(run_id):
    rows, _ = history.get_predictions(run_id, limit=-1)
    return pd.DataFrame([row["features"] for row in rows]).median().to_dict()


@app.post("/runs/<int:run_id>/delete")
def delete_run(run_id):
    get_run_or_404(run_id)
    history.delete_run(run_id)
    flash("Run deleted.")
    return redirect(url_for("list_runs"))


# ------------------------------------------------------- dataset and evaluation

@app.get("/dataset")
def explore():
    data = dataset()
    project = request.args.get("project", "")
    release = request.args.get("release", "")
    label = request.args.get("label", "")
    min_lines = max(request.args.get("min_lines", 0, type=int), 0)
    feature = request.args.get("feature", "code_lines")
    if feature not in FEATURES:
        feature = "code_lines"

    projects = sorted(data["project"].unique())
    if project:
        data = data[data["project"] == project]
    releases = list(data["release"].unique()) if project else []
    if release in releases:
        data = data[data["release"] == release]
    data = data[data["code_lines"] >= min_lines]

    # The comparison needs both labels, so the label filter is applied after it
    medians = data.groupby("defective")[FEATURES].median()
    rates = defect_rate_by_group(data, feature)
    if label in ("0", "1"):
        data = data[data["defective"] == int(label)]

    return render_template(
        "dataset.html", projects=projects, releases=releases, total=len(data),
        defective=int(data["defective"].sum()), features=FEATURES,
        medians={f: (medians[f].get(0), medians[f].get(1)) for f in FEATURES},
        rates=rates, rows=data.nlargest(PAGE_SIZE, feature).to_dict("records"),
        chosen={"project": project, "release": release, "label": label,
                "min_lines": min_lines, "feature": feature},
    )


def defect_rate_by_group(data, feature, groups=5):
    """Sorts files by one feature, cuts them into 5 equal groups, and gives the
    defect rate of each. Shows whether the feature is linked to defects."""
    if data.empty:
        return []
    # Many files share the same value (0 changes, for example), so some cut points
    # coincide and are dropped. That is why there can be fewer than 5 groups.
    group = pd.qcut(data[feature], groups, duplicates="drop")
    table = data.groupby(group, observed=True).agg(
        low=(feature, "min"), high=(feature, "max"),
        rate=("defective", "mean"), size=("defective", "size"),
    )
    return table.to_dict("records")


@app.get("/evaluation")
def evaluation():
    return render_template("evaluation.html", m=json.loads(METRICS_PATH.read_text()))


if __name__ == "__main__":
    app.run(port=5000)
