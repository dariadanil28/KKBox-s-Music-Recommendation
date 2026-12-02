"""Small, hand-calculated checks on history labels and encounter ordering."""
import unittest

import numpy as np
import pandas as pd

from src.contest import features


class FeatureTests(unittest.TestCase):
    def test_batch_counts_and_gaps_are_separate_from_historical_answers(self):
        frame = pd.DataFrame({
            "msno": [1, 2, 1, 1] + list(range(3, 29)),
            "song_id": range(30),
            "artist_name": 1,
            "genre_ids": 1,
            "source_type": 1,
            "source_screen_name": 1,
            "source_system_tab": 1,
            "language": np.nan,
            "song_length": 100,
        })
        result = features(frame, pd.Series([1, 0]))
        self.assertEqual(result.shape, (30, 38))
        self.assertEqual(result.loc[2, "msno_artist_name_count"], 3)
        self.assertEqual(result.loc[2, "msno_artist_name_prev"], 2)
        self.assertEqual(result.loc[2, "msno_artist_name_next"], 1)
        self.assertAlmostEqual(result.loc[2, "msno_artist_name_rate"], 11 / 21)
        self.assertTrue(np.isnan(result.loc[4, "msno_rate"]))
        self.assertTrue(np.isnan(result.loc[3, "msno_next"]))
        self.assertTrue(result.language.isna().all())
        self.assertTrue(np.isfinite(result.affinity).all())


class ValidationTests(unittest.TestCase):
    def test_inverting_only_holdout_answers_reverses_auc(self):
        import io
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        from unittest.mock import patch

        from src import contest

        rng = np.random.default_rng(42)
        n = 1200
        user = rng.integers(0, 60, n)
        tracks = rng.integers(0, 40, n)
        events = pd.DataFrame({
            "msno": user, "song_id": tracks, "source_type": user % 3,
            "source_system_tab": 1, "source_screen_name": 1,
            "target": (user % 3 == 1).astype(int),
        })
        songs = pd.DataFrame({
            "song_id": range(40), "artist_name": np.arange(40) % 4,
            "genre_ids": 1, "song_length": 100, "language": 1,
        })
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            songs.to_csv(raw / "songs.csv", index=False)
            scores = []
            for _ in range(2):
                events.to_csv(raw / "train.csv", index=False)
                output = io.StringIO()
                with patch.object(contest, "RAW", raw), patch("sys.argv", ["contest.py"]), redirect_stdout(output):
                    contest.main()
                scores.append(float(output.getvalue().split()[-1]))
                holdout = events.index >= int(n * .8)
                events.loc[holdout, "target"] = 1 - events.loc[holdout, "target"]
        self.assertGreater(scores[0], .9)
        self.assertAlmostEqual(sum(scores), 1.0)
