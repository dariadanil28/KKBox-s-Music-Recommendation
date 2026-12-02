# Project decisions

## 2026-12-02 — Initial competition pipeline

| Choice | Alternative and reason | Evidence to revisit |
| --- | --- | --- |
| Keep the four exploratory notebooks and build a separate script. | Extending the latest notebook would reuse its interface. A script makes pilot, validation and submission share one implementation. | Reconcile the pipelines after a matched comparison. |
| Evaluate on the last fifth in row order, following the first-place report. | A shuffled split mixes early and late listening patterns. | Compare across earlier cutoffs for stability. |
| Use batch counts, previous and next gaps for users, songs, artists and context combinations. | Past-only features can run online. The competition supplies the complete batch, so next occurrence is observable. Row distance approximates time. | Measure the gain from future observations separately. |
| Factorize the unlabeled user–song count matrix with log counts and rank 24. | The third-place entry used contextual LightFM, while the winner also trained neural embeddings. SVD provides a reproducible latent affinity with existing dependencies. Rank and count scaling are starting assumptions. | Compare contextual embeddings and factor ranks on identical folds. |
| Use smoothed historical rates and two expanding history cutoffs of 55% and 65%. | More windows cost additional fits. Fixed history keeps every fitted row's own label out of its features. Twenty prior observations soften estimates for rare keys. | Test smoothing and window count separately. |
| Fit histogram boosting with 180 iterations and average the two windows equally. | The winners used multiple model families. The installed sklearn estimator gives a reproducible first ensemble. The settings and weights are provisional. | Compare CatBoost and a field-aware neural branch using holdout AUC and prediction correlation. |
| Keep documentation at the repository root. | Separate decision files scale to large teams. One chronological Markdown log is easier to read alongside this experiment. | Split the log if navigation becomes difficult. |

Sources: [First-place implementation](https://github.com/lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution) and [third-place notebook](https://github.com/VasiliyRubtsov/wsdm_music_recommendations/blob/master/pipeline.ipynb).

The 50,000-row pilot trained with a cutoff at 40,000 and scored 0.805825 ROC AUC on the final 10,000 rows. The existing CatBoost notebook recorded 0.652837 on the 70%–85% interval of the full file. Those scores measure different periods and do not establish an improvement.

Full validation on the final fifth scored 0.719093 ROC AUC. The winner reported about 0.7498 on the public leaderboard for a blend of LightGBM and neural ensembles. Different evaluation rows make the leaderboard figure a goal, not a measured local gap. A second evaluation uses notebook 04's exact boundaries to assess improvement against the existing project.

On the matched 70%–85% holdout (1,106,613 rows), the new pipeline achieved 0.715480 ROC AUC versus the existing notebook's 0.652837, a gain of 0.062643. This comparison measures the combined effect of features, estimator and windowing. Individual feature gains require ablation experiments.

## 2026-12-02 — Explain the implemented system from one prediction outward

Organize the architecture guide around one listener–song example. A file inventory alone left the prediction target and data flow unclear. Document notebook cleaning alongside the script's actual handling, then use a worked ranking example to explain AUC. Keep illustrative tree splits distinct from measured findings because the existing runs compare whole pipelines. Revisit these conclusions after matched feature-removal experiments.

## 2026-12-02 — Quality audit

- Retrain after removing a feature family. Shuffling one column would leave a model trained to expect that column and could produce implausible combinations. Keep the estimator settings, history windows and evaluation rows fixed. Report both existing periods to expose changes over time. The evaluation periods overlap from 80% to 85%, so their agreement is a stability check, not independent replication.
- Compare each constituent model with its average on the same rows to measure the blending decision directly. Contributions from overlapping signals depend on which other features remain, so the deltas cannot partition the original CatBoost-to-pipeline gain.
- Preserve the original competition predictor while running diagnostic variants. Selecting a winner from repeated evaluations on the same rows would bias the reported performance.
- Treat causal impact as a different research question. Historical logs do not randomly assign artist exposure. A causal study would need a defined intervention, such as randomly offering eligible listeners another track by that artist, and comparable follow-up. That experiment would measure the effect of the offer; actual listening remains the listener's choice.
- Put the file map and commands in the README and retain detailed explanations in the architecture guide. Ignore the reproducible submission in Git, add the missing CatBoost dependency for historical notebooks, and validate template IDs and probabilities before writing new submissions.
- Add a small regression test because indexing mistakes can produce plausible AUC values. Verify grouped gaps, counts, prior smoothing, unseen history, missing numeric values, feature dimensions and finite affinity against a hand-built fixture.

The test file contains 320,446 rows whose exact listener–song pair occurs in training. Local validation has no repeated training pairs. Preserve competition row coverage and report this difference when interpreting offline scores. Dropping overlapping test rows would make the submission incomplete.

Two automated checks ran successfully. The end-to-end synthetic check flips only the held-back answers and confirms that ranking performance reverses as expected. The separate submission regeneration used the full raw files and matched the original byte for byte. The baseline was checked from its saved predictions rather than retrained.

Compare CatBoost and sklearn histogram boosting using the same numeric feature matrix, chronological boundaries, learning rate, iteration count and averaging. CatBoost uses depth six as in notebook 04. This additional comparison tests the configured learners on comparable inputs. It does not imply that either package is universally better. Add guards for small pilot samples and invalid outcomes so users receive an actionable error when ranking cannot be evaluated.

On both periods, removing the full set of historical replay rates caused the largest measured loss. The 65% history fit alone beat the average slightly on both. Retain the evaluated submission and record the single fit as a simpler candidate for a fresh evaluation. Choosing it after examining both periods would reuse the evaluation evidence for selection. Exact values for all variants appear in the architecture overview's retraining table.

## 2026-12-02 — Publish the portfolio repository

Publish the source, research notebooks, environment requirements, tests and documentation on the existing GitHub repository. Clear executed notebook outputs because they can include local paths and raw data examples. Preserve the notebook source and keep the executed copies under the ignored data directory. Readers can rerun the notebooks locally, and the guide records the principal results. Keep downloaded data, trained models and submission scores local. Use the account's GitHub no-reply address for the publication commit. Preserve existing Git history so collaborators can update with a normal fast-forward.
