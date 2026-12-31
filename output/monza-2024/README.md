# Monza 2024 external validation

The models trained on Lewis Hamilton's Monza 2022 telemetry were applied to the same driver's Monza 2024 race telemetry. The run reused the saved neural weights, ARIMA and ARIMAX coefficients, feature scaling and 50/50 ensemble weights.

Hamilton finished fifth in the official race classification. The forecast target in this study is his speed in km/h. The [official race result](https://www.formula1.com/en/results/2024/races/1244/italy/race-result) identifies the event and the driver.

## Telemetry and evaluation

FastF1 could load the 2024 event classification, but its timing and telemetry feeds were unavailable during this run. The data came from the [OpenF1 historical API](https://openf1.org/docs/), race session **9590**, driver **44**. The project keeps the downloaded car data, position data, timing and tyre stints under `data/monza-2024/openf1/`.

The preparation step maps the measured speed and pedal data to race lap timestamps, integrates speed to estimate distance, and applies the project's cubic resampling at 10 Hz. Lap 2 supplies the track geometry and is held out of scoring. The evaluated subset excludes the standing start, pit entry and exit laps, and laps with car-telemetry gaps over one second. A total of 31 laps remain for scoring.

The one-step comparison uses the intersection of **25,041 timestamps** shared by all 17 temporal forecasts. Seq2Seq's full ten-step target requirement accounts for the difference from the 25,320 targets available to the one-step models when evaluated independently. The spatial evaluation uses 17,740 observed positions. The speed targets come from real telemetry resampled offline. The braking zoom also shows the original speed samples. The 2022 and 2024 comparisons use different laps and sources, so changes in error cannot be attributed to year alone.

## Results

| Model or baseline | 2024 MAE (km/h) | 2024 RMSE (km/h) | Interpretation |
|---|---:|---:|---|
| ARIMA + LSTM | **0.435** | 0.804 | Lowest overall MAE on shared one-step targets. |
| ARIMA + Deep LSTM | 0.438 | 0.799 | Lowest individual RMSE on shared one-step targets. |
| 50/50 Ensemble | 0.444 | **0.797** | Lowest overall RMSE in both race editions. |
| CNN-BiLSTM | 0.457 | 0.810 | Lowest MAE and RMSE among the tested neural models without a statistical input. |
| ARIMA baseline | 0.473 | 0.916 | Lower MAE than the plain LSTM on this session. |
| Plain LSTM | 0.527 | 0.915 | Its RMSE is nearly identical to that of ARIMA. |
| Persistence | 2.287 | 3.596 | Carries the last measured speed forward. |

The winner by MAE changed from the ensemble in 2022 (0.482 km/h) to ARIMA + LSTM in 2024 (0.435 km/h). The 2024 MAE lead over the ensemble is 0.009 km/h. ARIMA + LSTM and ARIMA + Deep LSTM each record the lowest MAE on ten laps. ARIMAX + LSTM does so on nine laps, and ARIMA on two laps.

At **1.0 second**, Seq2Seq MAE is **6.337 km/h**, compared with **21.906 km/h** for persistence. In the **full-lap spatial** task, CNN-BiLSTM scores **10.580 km/h** MAE and **12.799 km/h** RMSE. The saved mean training profile performs better at **9.707 km/h** MAE and **12.001 km/h** RMSE. This reverses the order observed for the spatial profiles on Monza 2022.

## Figures and data

- [One-step MAE and RMSE for all models](one_step_comparison.png)
- [Measured and predicted speeds with a braking zoom](observed_vs_predicted.png)
- [Signed errors for each temporal model](residuals_each_model.png)
- [Changes from 2022 to 2024](comparison_between_years.png)
- [Seq2Seq errors at all forecast horizons](seq2seq_horizons.png)
- [Spatial profiles against observed speed](spatial_observed_vs_predicted.png) and [spatial MAE by lap](spatial_profile_comparison.png)
- [All matched one-step scores](common_one_step_scores.csv), [scores by lap](one_step_scores_by_lap.csv), [aligned predictions](aligned_predictions.csv) and [changes from 2022](change_vs_reference.csv)
- [All protocols and baselines](../../runs/monza-2024-evaluation/metrics.csv) and [spatial scores by lap](spatial_scores_by_lap.csv)

## Reproduce the evaluation

Run these commands from the project root in PowerShell. Use a new run directory if the evaluation directory already exists.

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python data_preparation/openf1.py --session-key 9590 --grand-prix "Italian Grand Prix" --driver-number 44 --driver HAM --geometry-lap 2 --output-dir data/monza-2024
$laps = @(Import-Csv data/monza-2024/laps_clean.csv | Where-Object LapNumber -ne '2' | ForEach-Object LapNumber)
& $python main.py evaluate --data-dir data/monza-2024 --input-hz 10 --geometry-lap 2 --checkpoints runs/monza-checkpoints --output-dir runs/monza-2024-evaluation --laps @laps
& $python -m model_comparison.external_session --evaluation runs/monza-2024-evaluation --output-dir output/monza-2024 --session-label "Monza 2024 | Lewis Hamilton" --reference results/model_comparison/all_model_scores.csv --raw-telemetry data/monza-2024/arima/reference_driver_all_laps_telemetry.csv
```
