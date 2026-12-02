# KKBOX repeat-listen prediction

Given a listener's first observed play of a song, estimate the chance that the same listener plays that song again within one month. The output is one score per supplied listener–song pair.

On the same 1,106,613 later interactions, the notebook CatBoost model scored **0.65284 ROC AUC** and the competition pipeline scored **0.71548**. On the final fifth of the training file the pipeline scored **0.71909**. These are local ranking measurements.

## Where to start

| Location | Purpose |
| --- | --- |
| [Architecture overview](ARCHITECTURE.md) | Follow one example from raw data to a prediction. Includes missing values, the two teams' ideas, experiments and how to read ROC AUC. |
| [Decision log](DECISIONS.md) | Reasons, alternatives and evidence behind project decisions. |
| [Research notebooks](notebooks/) | 01 explores the data, 02 investigates missing gender, 03 compares sampled baselines, and 04 fits the full CatBoost baseline. |
| [Prediction script](src/contest.py) | The runnable competition pipeline. The notebooks are independent of this entry point. |
| [Feature checks](tests/test_features.py) | Hand-calculated examples for row gaps, historical replay rates and missing values. |
| AGENTS.md | Instructions for collaborators to explain and record decisions. |

## Run from the repository root

Use Python 3.13 (tested with 3.13.5). Download the competition CSVs and extract them under data/raw/. Validation needs train.csv and songs.csv. Submission also needs test.csv and sample_submission.csv. The research notebooks additionally use member or extra song metadata. [Competition data](https://www.kaggle.com/competitions/kkbox-music-recommendation-challenge/data)

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/contest.py --rows 50000      # Quick run on early records
python src/contest.py --baseline-split # Match the CatBoost evaluation period
python src/contest.py                  # Final-fifth evaluation
python src/contest.py --submit         # Write submission.csv in the repository root
```

Add --audit to either full validation command to retrain the feature-removal comparisons. Set OMP_NUM_THREADS=4 to match the audit runs. The .venv folder holds installed software, data/raw holds downloaded inputs, and data/processed holds notebook-generated models, temporary training tables, logs and earlier predictions. These local directories and the generated submission are excluded from Git. All submission rows can be regenerated from the raw CSVs.

## Scope of the result

This is an offline competition predictor. Counts, gaps and listening profiles use the supplied batch of interactions, including future row identities. Historical replay rates use only labels in the designated history. A live first-play service would require a separate past-only evaluation. The original winners' leaderboard scores and our local AUC use different evaluation populations.

For the controlled learner comparison, run `python src/contest.py --baseline-split --compare-estimator`. With the new features and windows, CatBoost reached 0.71062 AUC and histogram boosting reached 0.71548. The much larger difference from the original CatBoost notebook also involves changes in features, training rows and settings.
