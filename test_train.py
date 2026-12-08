import unittest

import pandas as pd

from train import evaluate, prepare_split


def fixture():
    return pd.DataFrame([
        {"Date": f"2024-05-{day:02}", "RainTomorrow": outcome, "RISK_MM": 500,
         "Rainfall": 3 if outcome == "Yes" else 0,
         "Location": "Unseen location" if day >= 5 else "Known location"}
        for day in range(1, 7) for outcome in ("Yes", "No")
    ]).iloc[::-1]


class TrainingTests(unittest.TestCase):
    def test_split_preserves_dates_and_excludes_target_proxy(self):
        train, test, _, _ = prepare_split(fixture(), 1 / 3, gap_days=0)
        self.assertEqual((len(train), len(test)), (8, 4))
        self.assertNotIn("RISK_MM", train.columns)
        self.assertEqual(set(train.Location), {"Known location"})
        self.assertEqual(set(test.Location), {"Unseen location"})

    def test_reports_both_baseline_and_classifier(self):
        report = evaluate(fixture(), 1 / 3)
        self.assertEqual(report["majority_class"]["balanced_accuracy"], 0.5)
        self.assertGreater(report["logistic_regression"]["balanced_accuracy"], 0.5)

    def test_default_gap_purges_training_labels_that_overlap_the_holdout(self):
        report = evaluate(fixture(), 1 / 3)
        self.assertEqual((report["train_rows"], report["test_rows"]), (6, 4))
        self.assertEqual(report["split"], {
            "last_train_date": "2024-05-03",
            "first_test_date": "2024-05-05",
            "gap_days": 1,
            "gap_rows": 2,
        })

    def test_invalid_or_empty_training_gap_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "whole number"):
            prepare_split(fixture(), gap_days=-1)
        with self.assertRaisesRegex(ValueError, "No earlier training"):
            prepare_split(fixture(), gap_days=365)

    def test_invalid_label_does_not_silently_become_negative(self):
        data = fixture()
        data.iloc[0, data.columns.get_loc("RainTomorrow")] = "?"
        with self.assertRaisesRegex(ValueError, "Yes/No"):
            prepare_split(data)


if __name__ == "__main__":
    unittest.main()
