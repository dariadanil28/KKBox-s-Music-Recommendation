"""Chronological KKBox repeat-listen prediction. Run from repository root."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

RAW = Path("data/raw")


def features(frame, labels):
    user, song = frame.msno, frame.song_id
    matrix = coo_matrix((np.ones(len(frame), dtype="float32"), (user, song))).tocsr()
    matrix.data = np.log1p(matrix.data)
    rank = min(24, *matrix.shape)
    svd = TruncatedSVD(n_components=rank, random_state=42)
    users = svd.fit_transform(matrix)
    songs = svd.components_.T
    out = pd.DataFrame(index=frame.index)
    affinity = np.empty(len(frame), dtype="float32")
    for start in range(0, len(frame), 100000):
        rows = slice(start, start + 100000)
        affinity[rows] = np.einsum("ij,ij->i", users[user[rows]], songs[song[rows]])
    out["affinity"] = affinity
    pos = pd.Series(np.arange(len(frame)), index=frame.index)
    groupings = [
        ["msno"], ["song_id"], ["artist_name"], ["source_type"],
        ["msno", "artist_name"], ["msno", "source_type"],
        ["msno", "genre_ids"], ["song_id", "source_type"],
    ]
    for keys in groupings:
        name = "_".join(keys)
        groups = [frame[k] for k in keys]
        grouped = pos.groupby(groups, sort=False)
        out[name + "_count"] = grouped.transform("size").astype("float32")
        out[name + "_prev"] = grouped.diff().astype("float32")
        out[name + "_next"] = (-grouped.diff(-1)).astype("float32")
        historical_keys = [key.iloc[:len(labels)] for key in groups]
        history = labels.groupby(historical_keys, sort=False).agg(["sum", "count"])
        rate = (history["sum"] + 20 * labels.mean()) / (history["count"] + 20)
        index = groups[0] if len(groups) == 1 else pd.MultiIndex.from_arrays(groups)
        out[name + "_rate"] = rate.reindex(index).to_numpy(dtype="float32")
    for k in ["source_type", "source_screen_name", "source_system_tab", "language", "song_length"]:
        out[k] = frame[k]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, help="first N training rows for a pilot")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--baseline-split", action="store_true", help="match notebook 04 validation rows")
    parser.add_argument("--audit", action="store_true", help="retrain matched feature ablations and score each training window")
    parser.add_argument("--compare-estimator", action="store_true", help="fit CatBoost on the same numeric features and history windows")
    args = parser.parse_args()
    if args.rows is not None and args.rows < 10:
        parser.error("--rows must allow at least 10 ordered examples")
    if args.submit and args.rows is not None:
        parser.error("--submit requires the full training file")
    if args.compare_estimator and (args.submit or args.audit):
        parser.error("--compare-estimator is a separate validation experiment")
    if args.audit and args.submit:
        parser.error("--audit requires a labeled validation period")
    train = pd.read_csv(RAW / "train.csv", nrows=args.rows, dtype="category")
    y = train.pop("target").astype(int)
    cutoff = len(train) if args.submit else int(len(train) * .8)
    if args.baseline_split:
        cutoff = int(len(train) * .70)
        end = int(len(train) * .85)
        train, y = train.iloc[:end], y.iloc[:end]
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Training targets must be binary")
    if not args.submit and y.iloc[cutoff:].nunique() != 2:
        parser.error("Choose a larger sample with both outcomes in validation")
    if args.submit:
        test = pd.read_csv(RAW / "test.csv", dtype="category")
        ids = test.pop("id")
        train = pd.concat([train, test], ignore_index=True)
    metadata = pd.read_csv(RAW / "songs.csv", usecols=["song_id", "artist_name", "genre_ids", "language", "song_length"])
    frame = train.merge(metadata, how="left", on="song_id", validate="many_to_one")
    for k in frame.columns.difference(["song_length", "language"]):
        frame[k] = pd.factorize(frame[k])[0].astype("int32") + 1
    predictions = {}
    for fraction in [.55, .65]:
        boundary = int(cutoff * fraction)
        if y.iloc[boundary:cutoff].nunique() != 2:
            parser.error("Choose a larger sample with both outcomes in each training window")
        x = features(frame, y.iloc[:boundary])
        variants = {"full": []}
        if args.audit:
            variants.update({
                "without_artist_rates": ["artist_name_rate", "msno_artist_name_rate"],
                "without_affinity": ["affinity"],
                "without_gaps": [c for c in x if c.endswith(("_prev", "_next"))],
                "without_all_rates": [c for c in x if c.endswith("_rate")],
                "without_counts": [c for c in x if c.endswith("_count")],
            })
        for name, excluded in variants.items():
            inputs = x.drop(columns=excluded) if excluded else x
            model = HistGradientBoostingClassifier(max_iter=180, learning_rate=.09, early_stopping=False, random_state=42)
            if args.compare_estimator:
                from catboost import CatBoostClassifier

                model = CatBoostClassifier(
                    iterations=180, learning_rate=.09, depth=6, random_seed=42,
                    thread_count=4, verbose=False, allow_writing_files=False,
                )
            model.fit(inputs.iloc[boundary:cutoff], y.iloc[boundary:cutoff])
            probability = model.predict_proba(inputs.iloc[cutoff:])[:, 1]
            predictions.setdefault(name, []).append(probability)
            if args.audit and name == "full":
                print("single window", fraction, roc_auc_score(y.iloc[cutoff:], probability), flush=True)
            del inputs
        del x
    score = np.mean(predictions["full"], axis=0)
    if args.submit:
        expected_ids = pd.read_csv(RAW / "sample_submission.csv", usecols=["id"], dtype="string").id
        if not ids.astype("string").equals(expected_ids) or not expected_ids.is_unique:
            raise ValueError("Test IDs must match the unique template IDs in order")
        if not np.isfinite(score).all() or not ((score >= 0) & (score <= 1)).all():
            raise ValueError("Every submission probability must be finite and between zero and one")
        pd.DataFrame({"id": ids, "target": score}).to_csv("submission.csv", index=False)
    else:
        if args.audit:
            for name, windows in predictions.items():
                print(name, roc_auc_score(y.iloc[cutoff:], np.mean(windows, axis=0)))
        print("Chronological ROC AUC", roc_auc_score(y.iloc[cutoff:], score))


if __name__ == "__main__":
    main()
