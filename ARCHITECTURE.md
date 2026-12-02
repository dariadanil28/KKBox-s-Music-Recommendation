# From a first listen to a replay prediction

## What does one prediction mean?

Imagine Maya opens a playlist on KKBOX and plays a song called *Blue Sky*. Our question is **“Will Maya play Blue Sky again within one month of her first observed listen to it?”** Maya is a listener. The song already exists. Releasing a song means publishing it, while replaying it means listening again. This project predicts replaying.

One row describes a listener, a song and the context in which the first listen was observed. In the training file, KKBOX supplies an answer called the **target**. A 1 means KKBOX observed at least one repeat by that listener of that song within the month. A 0 means it observed none within that window. One replay and ten replays both earn a 1. If Maya returns only after two months, the answer for the original window is 0. Another person's replay belongs to their own listener–song pair. “First observed” refers to the available records. We cannot know everything Maya heard before those records began.

For a new row we produce a number between 0 and 1, for example 0.72. This is the model's estimate of the chance of a repeat. Whether rows scored around 0.72 actually repeat about 72% of the time is a separate question called **calibration**. The project evaluates how well the scores rank pairs. KKBOX supplies the pairs to score, so generating a playlist or choosing candidates from the entire catalog would be an additional task. [Competition data description](https://www.kaggle.com/competitions/kkbox-music-recommendation-challenge/data)

## Where the four notebooks fit

The notebooks record the investigation. The final script can run directly from the raw CSVs. Understanding that distinction matters because a cleaning experiment in a notebook only affects predictions if the prediction code actually uses it.

| Notebook | Question and outcome |
| --- | --- |
| [01 Data overview](notebooks/01_data_overview.ipynb) | What do the files contain, and which values are unreliable? About 50.35% of training rows have a replay. The notebook inspects ages, missing gender, dates and song metadata. |
| [02 Gender imputation](notebooks/02_gender_imputation.ipynb) | Can listening habits recover missing gender? It compares people with similar listening profiles using nearest neighbors. One experiment using 100 selected song and artist indicators scored 58.18% accuracy on known genders. The guessed values were left out of the replay models. This accuracy measures a different task from replay prediction. |
| [03 Model baseline](notebooks/03_model_baseline.ipynb) | How well can simpler methods perform on samples? It starts with a constant score, then tries logistic regression, boosted trees, count features and personalized models. Sampled logistic regression reached 0.6232 validation AUC. |
| [04 Full-data CatBoost](notebooks/04_full_data_catboost.ipynb) | How well does the personalized tree model work at scale? It uses member and song attributes, IDs and a combined listener–artist category. It scored 0.65284 on rows from 70% to 85% of the training file. This is our reference for a like-for-like evaluation. |

## What happened to missing values?

| Field or situation | Research and baseline notebooks | Current contest script |
| --- | --- | --- |
| Age | Notebook 01 removes member records with ages below 0 or above 100 and fills zero or missing ages with the rounded mean of known ages. Notebook 03 leaves zero age missing until training, fits mean imputation for logistic regression on training listening records, and adds an age-missing flag. Notebook 04 gives CatBoost the missing numeric value and the flag. Removing a bad member record still allows its listening events to survive a left join. | The script never loads the members table. Age, city and gender cannot affect its scores directly. |
| Gender | 57.85% of members lacked a value. Member IDs were unique, so looking up another member row could not recover it. The baselines keep an explicit unknown category. | No value is inferred or used. |
| Song language and credits | Notebook 01 assigns code 31 to the inspected missing-language row, moves its composer text to lyricist and clears composer in its working table. Notebooks 03 and 04 apply the language correction when joining songs. | The script reads the raw language value and leaves a missing value for the tree to handle. Composer and lyricist are unused. |
| Missing song metadata or source category | The baseline notebooks add flags for unmatched member and song records and encode unknown categories. | A left join keeps the listening row even if song details are absent. Text categories receive integer codes starting at 1, with 0 for missing. Missing song length and language stay missing. A category code identifies a value and carries no inherent musical order. |
| No matching history or neighbor | This arises when constructing the newer features. | A first occurrence has no previous gap, a last occurrence has no next gap, and an unseen history group has no observed repeat rate. These values stay missing. The tree learner determines how to route missing numeric inputs. |

## What the winning teams saw

**First place.** Knowing that Maya encountered Blue Sky already tells us something. If we lay out listeners as rows and songs as columns, the occupied cells reveal overlap in listening habits even before we inspect replay outcomes. The team compressed listener–song and listener–artist tables into short numeric profiles using singular value decomposition (SVD). It also trained tree models and neural networks that represented listeners, songs and listening context, then blended predictions because the families made different errors. Its validation used the last fifth of training data and excluded the competition test file when building validation features. We adopted the chronological evaluation and the listener–song SVD idea. Our implementation uses one affinity score and two tree fits. The winner's neural networks and listener–artist SVD remain possible extensions. [First-place implementation](https://github.com/lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution)

**Third place.** This team treated file order as another source of evidence. If Maya encounters three tracks by the same artist close together, that pattern could tell us more than the artist's name alone. The notebook's author described using earlier *known answers* for historical repeat rates and all *visible interactions* for counts and distances to other encounters. Moving the historical boundary produced several versions of the training problem. The team also used contextual LightFM factors and blended CatBoost and XGBoost predictions. We adopted grouped counts, previous and next gaps, history-only replay rates, two history boundaries and averaging. We use row positions because the input does not provide elapsed listening time. Seeing Maya encounter another track is a clue. It does not disclose whether she replayed Blue Sky. Future interactions are available in this offline competition batch. A service scoring Maya at the instant she first plays a track would need past-only features and a fresh evaluation. [Third-place implementation](https://github.com/VasiliyRubtsov/wsdm_music_recommendations/blob/master/pipeline.ipynb)

## Follow one row through the code

The new implementation lives in [src/contest.py](src/contest.py). Read main() for the overall sequence and features() for the calculations.

1. **Read the examples in order.** main() reads train.csv and separates target from the inputs. The listener ID is called msno. For standard validation the first 80% of rows are available for model building and the final 20% have their answers held back for evaluation. For submission, the script appends test.csv to the labeled rows and keeps its row IDs for the output.
2. **Look up the song.** Joining on song_id attaches artist, genre IDs, language and length to Maya's row. The original interaction also says where the listen began, such as a playlist or an album. The join checks that a song ID matches at most one metadata record so it cannot silently multiply examples.
3. **Describe the surrounding activity.** features() groups rows eight ways: by listener, song, artist, source type, listener–artist, listener–source type, listener–genre IDs and song–source type. For each group it counts occurrences and measures the distance in rows to the previous and next match. If Maya's encounters with this artist occur at rows 100, 140 and 190, the middle row has count 3, previous gap 40 and next gap 50. The gaps include intervening rows from other listeners.
4. **Summarize earlier outcomes.** For each group, count repeats in an earlier labeled history. A group with one repeat in one example would otherwise appear to have a 100% repeat rate. The code adds the equivalent of 20 examples at the overall historical rate. If the overall rate is 50%, that group receives (1 + 20 × 0.5) / (1 + 20), about 52%. A group with thousands of observations relies mostly on its own evidence.
5. **Estimate listener–song affinity.** Build a sparse table of listener–song encounter counts, compress large counts with a logarithm and use SVD to summarize overlap in 24 numerical dimensions. Think of one dimension as a listening pattern shared by a set of listeners and tracks. The code multiplies matching profile coordinates and sums them into one affinity score for Maya and Blue Sky. These dimensions are learned from encounters and have no assigned genre names. Affinity itself is an input to the predictor, not the replay probability.
6. **Learn combinations of clues.** Each row now has 38 inputs: four statistics for each of eight groups, one affinity score and five context or song fields. A histogram gradient-boosting classifier groups numeric values into ranges and learns a series of small decision trees. A tree might divide rows by historical listener–artist replay rate, then split one branch by the gap to the next encounter. That example illustrates how two clues can work together. The actual splits are learned by comparing predictions with known outcomes. Each new tree adjusts the scores left by the preceding trees. Each fit uses 180 iterations and a learning rate of 0.09, which limits each adjustment.
7. **Fit twice and average.** Imagine 100 ordered rows in standard validation. Rows 1–80 are available for building models. For the first fit, rows 1–44 provide historical labels, and 45–80 teach the trees. For the second, rows 1–52 provide history, and 53–80 teach the trees. Both score rows 81–100. The counts, gaps and SVD can use the identities in all 100 rows, but neither model receives the answers for 81–100. If the two fits score Maya's row 0.68 and 0.76, the final score is 0.72.
8. **Evaluate or deliver.** Validation compares scores with withheld answers. Submission mode uses all labeled rows as the model-building period, applies the same two-window method and writes one id and target score for each supplied test row. The resulting submission contained 2,556,790 rows.

## How to read the ROC curve and AUC

Imagine marking a row as “likely replay” whenever its score meets a cutoff. Lower the cutoff and you flag more rows. Some are real replays you previously missed. Others are false alarms. The **ROC curve** shows that tradeoff across all cutoffs. The vertical axis is the fraction of all actual replays you catch. The horizontal axis is the fraction of all actual non-replays you mistakenly flag. The upper-left corner means catching every replay with zero false alarms.

For a tiny worked example, suppose the replay scores are 0.9 and 0.6, and the non-replay scores are 0.7 and 0.2. At a cutoff of 0.8 you flag only the 0.9 row, catching half the replays with zero false alarms. This plots at (0, 0.5). Lower the cutoff to 0.65 and you also flag the 0.7 non-replay, moving to (0.5, 0.5). At 0.6 you catch both replays, moving to (0.5, 1). Connecting the points across all cutoffs traces the curve.

**AUC** is the area under that curve. An equivalent way to calculate it is to compare every replay with every non-replay. Here the 0.9 replay wins both comparisons and the 0.6 replay beats only 0.2. Three wins out of four gives AUC 0.75. Ties count as half a win. Random ordering averages 0.5, and perfect ordering earns 1. The script prints the area as a number. It does not generate a curve image.

## What the results establish

| Evaluation rows | Earlier full-data CatBoost | Current two-model average |
| --- | ---: | ---: |
| Same 70%–85% interval, 1,106,613 rows | 0.65284 | 0.71548 |
| Final fifth of the full training file | — | 0.71909 |

On the matched interval, the new pipeline gained 0.06264 AUC. In plain terms, pick one actual replay and one actual non-replay at random. The newer system ranks them correctly about 72 times in 100, compared with about 65 for the earlier model. Those pairs can involve different listeners. This measures overall ranking and leaves open how well the model orders songs for any particular listener.

The baseline comparison measures the combined change in inputs, estimator and training windows. See the controlled removal experiments below for the measured contribution of each feature group within the newer system. The winner's public leaderboard score used different evaluation rows, so local scores alone cannot establish contest placement.

## Reproduce the experiments

From the repository root with the project environment active, run:

```sh
python src/contest.py --rows 50000      # Quick pilot on the earliest 50,000 rows
python src/contest.py --baseline-split # Same evaluation period as notebook 04
python src/contest.py                  # Final-fifth validation
python src/contest.py --submit         # Generate submission.csv
```

The early pilot scored 0.80583 on its final 10,000 rows. Its small, earlier evaluation population makes it useful as a pipeline check. Use the matched full-data comparison for the portfolio claim.

## Data and delivery checks

The audit counted 7,377,418 labeled rows and 2,556,790 test rows. Both inputs had complete listener and song IDs. Training targets were all 0 or 1, song metadata IDs were unique, and the training file had no duplicate listener–song pairs. An exact join found that 320,446 test rows share a listener–song pair with the training file. The local chronological periods therefore differ from the competition test population in a measurable way. We retained the supplied test rows and generated a prediction for each. The model never looks up an exact pair's training target for its test answer.

We matched the saved CatBoost prediction file's row positions and answers to the raw training CSV and recomputed its AUC. The submission passed checks on column names, unique IDs, order against both test and template, finite values and probability bounds. A unit test checks feature calculations against known answers. The audit evaluates the competition's batch setting. The one-month answer window and unavailable precise timestamps would also need attention when designing a simulation of live deployment.

A separate full submission run in a temporary directory reproduced the original CSV byte for byte. Its SHA-256 digest was c782d62a00c8f57e4b1b0a4ef88ece712797fda1d11f5225bd7bfdfcd249b511 on the recorded environment.

## Holding features fixed while changing the learner

On the matched 70%–85% period, CatBoost trained on the new inputs and history windows reached 0.710625, compared with histogram boosting at 0.715480. This is a difference of 0.004855 for these two configurations. Both used 180 iterations and a 0.09 learning rate. The tree structures and fitting algorithms differ. The original notebook's CatBoost scored 0.652837 with its original inputs, rows and training settings. Moving to the new features and window procedure helped even with CatBoost. The 0.057788 difference between those two CatBoost runs includes several changes and cannot be assigned solely to features.

## Retraining experiments

Every removal refits both models from scratch. Delta means the AUC of the variant minus the full two-window average on the same evaluation rows. A negative value means that removing the feature family hurt ranking.

| Variant | Matched AUC | Delta | Final-fifth AUC | Delta |
| --- | ---: | ---: | ---: | ---: |
| All features, two-window average | 0.715480 | +0.000000 | 0.719093 | +0.000000 |
| Remove all historical replay rates | 0.691929 | -0.023551 | 0.698822 | -0.020271 |
| Remove all previous and next gaps | 0.707079 | -0.008401 | 0.709523 | -0.009569 |
| Remove all group counts | 0.707350 | -0.008130 | 0.710731 | -0.008362 |
| Remove SVD affinity | 0.712602 | -0.002878 | 0.711861 | -0.007232 |
| Remove artist and listener–artist replay rates | 0.713885 | -0.001595 | 0.717514 | -0.001579 |
| Use only the 55% history window | 0.712592 | -0.002888 | 0.716750 | -0.002342 |
| Use only the 65% history window | 0.716299 | +0.000819 | 0.719399 | +0.000306 |

Artist replay rates are a subset of all rates. Removing them leaves artist counts and gaps available. Counts and gaps also carry related information. The differences measure predictive value conditional on the remaining inputs. They cannot be added to reconstruct the overall gain. The 65% history fit scored slightly higher than the average in both periods. The shipped submission retains the prespecified average so the reported evaluation corresponds to the original model choice.
