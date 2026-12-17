"""Loads the dataset and splits it by time."""

from pathlib import Path

import pandas as pd

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "components.csv"


def load_dataset():
    return pd.read_csv(DATASET_PATH)


def split_by_release(data):
    """Train on the past, test on the future.

    For every project: the newest release is the test set, the one before it is
    the validation set, and everything older is the training set.

    A random split would put release 1.0 of a file in training and the almost
    identical release 1.1 in testing. The model would be tested on files it has
    practically seen before, and the scores would look better than they are.
    """
    newest = data.groupby("project")["release_order"].transform("max")
    steps_back = newest - data["release_order"]
    return data[steps_back >= 2], data[steps_back == 1], data[steps_back == 0]
