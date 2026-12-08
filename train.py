"""Train and evaluate an offline next-day rain classifier on a chronological split."""
import argparse
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _prepare_split(data, test_fraction, gap_days):
    if not isinstance(gap_days, int) or not 0 <= gap_days <= 365:
        raise ValueError("gap_days must be a whole number from 0 to 365")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if not {"Date", "RainTomorrow"}.issubset(data.columns):
        raise ValueError("CSV must contain Date and RainTomorrow")
    data = data.dropna(subset=["RainTomorrow"]).copy()
    dates = pd.to_datetime(data["Date"], errors="raise").dt.normalize()
    if dates.isna().any():
        raise ValueError("Date cannot be missing")
    unique_dates = sorted(dates.unique())
    if len(unique_dates) < 2:
        raise ValueError("At least two distinct observation dates are required")
    cut = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * (1 - test_fraction))))
    first_test_date = unique_dates[cut]
    testing = dates >= first_test_date
    # The label on a training row describes a later day. Exclude the
    # adjacent day so that no training label is read from the holdout.
    training = dates < first_test_date - pd.Timedelta(days=gap_days)
    # Some dataset editions expose the observed *next-day* rainfall amount.
    # It cannot be used as a feature when predicting next-day rain.
    features = data.drop(columns=["Date", "RainTomorrow", "RISK_MM"], errors="ignore")
    target = data["RainTomorrow"].astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    )
    if target.isna().any():
        raise ValueError("RainTomorrow values must be Yes/No or 1/0")
    if not len(features.columns):
        raise ValueError("CSV has no weather features")
    if not training.any():
        raise ValueError("No earlier training observations remain after applying the gap")
    if target[training].nunique() != 2 or target[testing].nunique() != 2:
        raise ValueError("Both date partitions must contain rain and no-rain observations")
    report = {
        "last_train_date": dates[training].max().date().isoformat(),
        "first_test_date": first_test_date.date().isoformat(),
        "gap_days": gap_days,
        "gap_rows": int((~training & ~testing).sum()),
    }
    return features[training], features[testing], target[training], target[testing], report


def prepare_split(data, test_fraction=0.2, gap_days=1):
    """Return train and holdout features and labels without the boundary gap."""
    return _prepare_split(data, test_fraction, gap_days)[:4]


def evaluate(data, test_fraction=0.2, gap_days=1):
    x_train, x_test, y_train, y_test, split = _prepare_split(data, test_fraction, gap_days)
    numeric = list(x_train.select_dtypes(include="number").columns)
    categorical = [column for column in x_train if column not in numeric]
    process = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), categorical),
    ])
    model = make_pipeline(process, LogisticRegression(max_iter=1000))
    result = {"train_rows": len(x_train), "test_rows": len(x_test), "split": split}
    for name, estimator in [
        ("logistic_regression", model),
        ("majority_class", DummyClassifier(strategy="most_frequent")),
    ]:
        predictions = estimator.fit(x_train, y_train).predict(x_test)
        result[name] = {
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "f1_rain": f1_score(y_test, predictions, zero_division=0),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Historical weather CSV with Date and RainTomorrow")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--gap-days", type=int, default=1,
                        help="Days before the first holdout date to exclude (default: 1)")
    args = parser.parse_args()
    try:
        report = evaluate(pd.read_csv(args.csv), args.test_fraction, args.gap_days)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
