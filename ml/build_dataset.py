"""Builds data/components.csv from the public defect dataset with source code.

You do NOT need to run this: the finished CSV is already in the repository.
It is here so that anyone can see, and repeat, how the data was made.

    git clone --depth 1 https://github.com/awsm-research/line-level-defect-prediction
    python -m ml.build_dataset path/to/line-level-defect-prediction/Dataset/File-level
"""

import sys
from pathlib import Path

import pandas as pd

from ml.features import FEATURES, measure_release

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "components.csv"

# Oldest release first. The order matters: history may only look backwards.
RELEASES = {
    "activemq": ["5.0.0", "5.1.0", "5.2.0", "5.3.0", "5.8.0"],
    "camel": ["1.4.0", "2.9.0", "2.10.0", "2.11.0"],
    "derby": ["10.2.1.6", "10.3.1.4", "10.5.1.1"],
    "groovy": ["1_5_7", "1_6_BETA_1", "1_6_BETA_2"],
    "hbase": ["0.94.0", "0.95.0", "0.95.2"],
    "hive": ["0.9.0", "0.10.0", "0.12.0"],
    "jruby": ["1.1", "1.4.0", "1.5.0", "1.7.0.preview1"],
    "lucene": ["2.3.0", "2.9.0", "3.0.0", "3.1"],
    "wicket": ["1.3.0-incubating-beta-1", "1.3.0-beta2", "1.5.3"],
}


def build_project(project, releases, folder):
    rows, previous = [], None

    for order, release in enumerate(releases):
        data = pd.read_csv(
            folder / f"{project}-{release}_ground-truth-files_dataset.csv", encoding="latin"
        )
        # Keep the first row when a file name is repeated
        data = data.drop_duplicates("File")
        measured = measure_release(dict(zip(data["File"], data["SRC"].fillna(""))), previous)

        # The first release has nothing before it, so its history is unknown.
        # It is only the starting point and adds no rows.
        if order > 0:
            for file, defective in zip(data["File"], data["Bug"]):
                rows.append({
                    "project": project, "release": release, "release_order": order,
                    "component": file, **measured[file]["features"],
                    "defective": int(defective),
                })
        previous = measured

    return rows


def main(folder):
    rows = []
    for project, releases in RELEASES.items():
        project_rows = build_project(project, releases, Path(folder))
        print(f"{project}: {len(project_rows)} components")
        rows += project_rows

    columns = ["project", "release", "release_order", "component", *FEATURES, "defective"]
    pd.DataFrame(rows)[columns].to_csv(OUTPUT, index=False)
    print(f"Saved {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main(sys.argv[1])
