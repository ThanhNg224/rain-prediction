# Rain Prediction

An offline next-day rain classification experiment. The original notebooks are retained as research history. For a repeatable evaluation, use the CLI, which fits preprocessing on earlier dates only and compares its classifier with a majority-class baseline on later dates.

## Run locally

Use Python 3.11+ and a historical weather CSV available to you. The CSV must contain `Date` and `RainTomorrow` (Yes/No or 1/0); other columns are weather features. The historical notebook's dataset is not included. The CLI does not download data and does not require a weather API key.

```sh
python -m venv .venv
source .venv/bin/activate    # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py path/to/weather.csv --test-fraction 0.2
python -m unittest -v
```

Rows from the same observation day stay in the same partition, and `RISK_MM` is excluded because it is a next-day observation in historical dataset editions that include it. Treat the reported balanced accuracy and rain F1 as results for your specific data and time split. This CLI does not export a model or replace the model bundled in Raincaster.

The separate `WeatherData.ipynb` historical collection example requires `requests`, `city.list.json`, and your own `OPENWEATHER_API_KEY` environment variable. Its current-weather snapshots are not a substitute for the labeled training data.
