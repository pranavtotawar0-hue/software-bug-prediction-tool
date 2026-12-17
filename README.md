# Software Bug Prediction Tool

Ranks the files of a Java project by how likely they are to contain a bug, so that limited
testing and review time goes to the right places first.

![Ranking](docs/ranking.png)

## Features

- Risk score, risk group and ranked list for every file, with filters and search
- The reasons behind each score, feature by feature
- Works on nine open-source projects from the dataset, or on your own Java code (two zip files)
- Dataset page with filters, defect rates and clean-versus-defective comparisons
- Model quality page: precision, recall, F1, PR AUC, missed defects and false alarms
- History of every prediction run

## Built with

Python, scikit-learn, pandas, NumPy, Flask, SQLite, Pytest

## Results

Measured on the newest release of each project: 27,349 files, of which 3.7% are defective.

| Model | Precision | Recall | F1 | PR AUC | Defects found in the riskiest 20% of files |
|---|---|---|---|---|---|
| File size only (baseline) | 0.173 | 0.432 | 0.247 | 0.175 | 58.5% |
| **Logistic regression (in use)** | **0.234** | **0.360** | **0.283** | **0.226** | **61.6%** |
| Random forest | 0.184 | 0.439 | 0.259 | 0.223 | 59.5% |

These are modest numbers, and they are honest ones. Precision is about six times better than
picking files at random, but the gain over "review the biggest files first" is small. With a
random split the same model would report F1 0.336, because nearly identical versions of a file
would be in both the training and the test data.

## How it works

1. `ml/features.py` measures size and complexity from the source code, and change history by
   comparing each release with the one before it.
2. `ml/data.py` splits by time. The newest release of each project is the test set, the one
   before it is for validation, and older ones are for training.
3. `ml/train.py` trains three candidates, picks the winner and its threshold on the validation
   set, retrains it, and then evaluates on the test set.
4. `app.py` scores files with the saved model, and `history.py` stores each run in SQLite.

## Run it

You need Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. On macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m ml.train                # about 10 seconds to a minute, needed once
python app.py
```

Open http://localhost:5000. Run the 36 tests with `pytest`.

## Data

`data/components.csv` has 61,593 rows. The features were calculated by this project from the
source code in the dataset of Wattanakriengkrai et al., *Predicting Defective Lines Using a
Model-Agnostic Technique* ([repository](https://github.com/awsm-research/line-level-defect-prediction),
CC0). `ml/build_dataset.py` repeats the process.

## Limitations

- At the "High" threshold about 3 in 4 marked files are false alarms, and 64% of defective
  files are missed. It is a guide for where to look first.
- Moved files are matched by Java package and file name. A file that was really renamed, or
  moved to another package, still looks new and loses its history.
- Results differ a lot between projects, from 40% (Lucene) to 81% (Groovy) of defects found in
  the riskiest 20% of files.
- Code is measured with text patterns, not a full Java parser.
- Labels come from bug reports. A "clean" file may have bugs that nobody reported, and labels of
  older releases include bugs found later, so real use would have less information.
- The previous defects of a file are deliberately not a feature. In this dataset one bug can be
  attached to several releases, so that feature would leak the answer.
- It runs locally without a login.
