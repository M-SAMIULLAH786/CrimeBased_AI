# Model documentation

## Area-level historical baseline

`src/historical.py` groups incident points by `area_id` and UTC day and fits Scikit-learn `PoissonRegressor` to the daily incident count. It builds a complete daily area panel, including zero-count days, which assumes the supplied dataset has complete reporting coverage for the full date range. Features are area ID (one-hot encoded), weekday, month, and day of year; incident coordinates are not model features. The holdout is the final 20% of distinct dates, with no date overlap; reported MAE/RMSE are generated on that held-out portion when the training script runs. Evaluation metadata records whether any training rows were marked synthetic, and API predictions preserve that flag.

The training command compares the primary Poisson model against a Random Forest regressor, CPU-only XGBoost regressor, and training-period area-by-weekday mean baseline using the exact same chronological holdout and MAE/RMSE. Logistic Regression is evaluated for the distinct binary task of incident occurrence (`daily count > 0`), reporting precision, recall, F1, false-positive rate, and confusion matrix. It is not compared as a daily count regressor because its output is a class probability; evaluation is marked unavailable if the training dates contain only one class. The Poisson model remains the serving model rather than selecting a model based on the test holdout.

On the committed synthetic dataset (776 generated points; 432 training and 108 holdout area-days), the measured count metrics were:

| Chronological holdout model | MAE | RMSE |
|---|---:|---:|
| PoissonRegressor (serving baseline) | 1.08729 | 1.32053 |
| RandomForestRegressor | 1.07221 | 1.33818 |
| CPU XGBoost regressor | 1.06362 | 1.31664 |
| Area/weekday seasonal-naive mean | 1.03616 | 1.30622 |

The simple seasonal baseline scored best on this synthetic holdout; these results do not establish which model is best on real data. Logistic Regression classified every holdout day as an incident: precision 0.74074, recall 1.0, F1 0.85106, false-positive rate 1.0, confusion matrix `[[0, 28], [0, 80]]`. This is a useful failure signal, not an acceptable operational detector.

Metrics are only descriptive of the supplied dataset. No real dataset has been supplied or evaluated in this repository. Training output must not be presented as a validated estimate, transported between geographies, or used to make decisions about individuals.

## Vision

No object/action/event model is installed or evaluated. The offline OpenCV fallback samples at most 300 frames (and decodes at most the configured frame limit), reports normalized pixel differences between sampled grayscale frames, and exposes video metadata and sample timestamps. A `VideoEventDetector` interface accepts explicit event-specific model results in a separate path; frame differences alone never populate `events`. The camera-associated route accepts an operator-uploaded clip only, stores a motion-summary record, and never opens its configured stream URL. Empty `events` means no event detector ran; it does not mean “the scene is safe.” Neither visual changes nor detector observations automatically create alerts.

## Sensors and fusion

Known metrics use explicit thresholds in `src/anomaly.py`. A high configured smoke/temperature reading can create a high-priority review alert, but a threshold crossing is not proof of fire. Unknown metrics are stored without claiming an anomaly detector classified them. Fusion rules state their source/confidence limitations and never lower verified event priority because of an area-level prediction.

## Evaluation limitations

This repository does not report fabricated model performance. There is no independent real-world test set, detector benchmark, calibration study, fairness assessment, or operational validation. CPU XGBoost avoids bundling GPU runtimes and keeps the model comparison runnable on ordinary hardware.
