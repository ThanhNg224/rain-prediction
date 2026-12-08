# Rain Prediction

> An offline experiment for next-day rain prediction, evaluated on later dates rather than a random split.

Use a historical weather CSV you are allowed to process. The CLI fits preprocessing and a logistic regression classifier only on earlier observations, then compares its predictions with a majority-class baseline on later observations. It reports **balanced accuracy** and **F1 for the rain class**.

## Quick start

**Requires:** Python 3.11+ and a CSV with `Date` and `RainTomorrow`. Use Yes/No or 1/0 as labels; other columns can contain weather features. The original training dataset is not included.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py path/to/weather.csv --test-fraction 0.2 --gap-days 1
python -m unittest -v
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

## How the evaluation works

1. Keep every observation from the same date in the same partition.
2. Drop `RISK_MM` when present; it can expose next-day rainfall.
3. Learn missing-value handling, scaling, and encoding from training rows only.
4. Leave a one-day gap before the first holdout date by default so training labels do not rely on outcomes inside the holdout. Then evaluate the classifier and baseline on the same holdout.

[CLI and pipeline](train.py) · [Regression tests](test_train.py) · [Original experiment notebook](WeatherForcast%20%281%29.ipynb)

## Scope

The CLI and three regression tests ran with synthetic data. Metrics from a particular dataset are not evidence of performance in another location. The JSON also reports split boundaries and excluded rows. Use `--gap-days 0` only when intentionally reproducing the previous split. This workflow does not export a model or replace the bundled Raincaster model.

The [historical collection notebook](WeatherData.ipynb) is optional and separate. It requires `requests`, `city.list.json`, and your own `OPENWEATHER_API_KEY` outside Git. Its current-weather snapshots are not labeled training data.
