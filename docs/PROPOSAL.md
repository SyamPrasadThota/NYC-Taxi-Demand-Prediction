# Project proposal (short)

We will build an end-to-end big-data system that forecasts hourly taxi demand in each of New York
City's 263 taxi zones one day ahead, using four years (2022–2025) of NYC TLC trip records processed
with Apache Spark (tens of GB uncompressed, hundreds of millions of trips) joined with hourly weather,
public holidays, NYC permitted events and DOT street-construction permits. Beyond the forecast, we
ask a question we have not found answered for this data: when road work closes streets in a zone,
does taxi demand disappear or is it displaced to neighbouring zones, and do disruption-aware
features make forecasts more accurate precisely during disruptions? We will compare a Spark ML
gradient-boosted model with seasonal baselines under a strict chronological split, estimate
disruption effects with zone- and date-fixed-effects regressions, track all experiments in MLflow,
serve forecasts through FastAPI, and present an interactive Streamlit dashboard.
