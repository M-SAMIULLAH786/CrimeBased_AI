# Model documentation

## Area-level historical baseline

`src/historical.py` groups incident points by `area_id` and UTC day and fits Scikit-learn `PoissonRegressor` to the daily incident count. It builds a complete daily area panel, including zero-count days, which assumes the supplied dataset has complete reporting coverage for the full date range. Features are area ID (one-hot encoded), weekday, month, and day of year; incident coordinates are not model features. The holdout is the final 20% of distinct dates, with no date overlap; reported MAE/RMSE are generated on that held-out portion when the training script runs. Evaluation metadata records whether any training rows were marked synthetic, and API predictions preserve that flag.

Metrics are only descriptive of the supplied dataset. No real dataset has been supplied or evaluated in this repository. Training output must not be presented as a validated estimate, transported between geographies, or used to make decisions about individuals.

## Vision

No object/action/event model is installed or evaluated. The upload endpoint only checks whether OpenCV can inspect basic video metadata. Empty event results mean “not evaluated/not detected by a detector,” not “the scene is safe.”

## Sensors and fusion

Known metrics use explicit thresholds in `src/anomaly.py`. A high configured smoke/temperature reading can create a high-priority review alert, but a threshold crossing is not proof of fire. Unknown metrics are stored without claiming an anomaly detector classified them. Fusion rules state their source/confidence limitations and never lower verified event priority because of an area-level prediction.

## Evaluation limitations

This repository does not report fabricated model performance. There is no independent real-world test set, detector benchmark, calibration study, false-positive rate estimate, fairness assessment, or operational validation.
