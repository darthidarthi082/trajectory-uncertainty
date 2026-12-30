# Vehicle Trajectory Prediction and Failure Detection

Predicts a vehicle's next 6 seconds of motion from 2 seconds of history (Argoverse 2 Motion Forecasting), then estimates when the prediction is likely to fail.

## Data
- Argoverse 2 Motion Forecasting subset: 5,000 train and 1,000 validation scenarios
- Input: 20 steps (2 s) of the focal vehicle; target: 60 steps (6 s), at 10 Hz
- Paths are shifted to the last observed position and rotated to the vehicle heading; values are normalised

## Results (validation set, 6 s horizon)

| Method | minADE | minFDE | Miss rate |
|---|---|---|---|
| Constant velocity | 4.46 m | 11.77 m | 84.4% |
| Kalman filter | 4.47 m | 11.77 m | 84.3% |
| LSTM encoder-decoder | 3.79 m | 9.92 m | 83.7% |
| LSTM ensemble (3 models) | 3.79 m | 9.98 m | 84.1% |

## Failure detection (failure = final error > 10 m)

| Signal | AUROC |
|---|---|
| Single variance head | about 0.50 |
| Ensemble disagreement | 0.632 |
| Motion + disagreement (cross-validation) | 0.710 |
| Motion + disagreement (held-out 30%) | 0.704 +/- 0.018 |
| Motion + disagreement + lane-map features (held-out 30%) | 0.705 +/- 0.013 |

Rejecting the 20% least trusted predictions lowers the mean 6 s error from about 10.0 m to about 8.7 m.

## Findings
- The LSTM cuts the 6 s final error by about 16% against constant velocity; more training data improved this gain.
- The Kalman filter gives no gain over constant velocity.
- A single variance head does not detect failures; ensemble disagreement does better, and motion features do better still.
- Lane-map features gave no reliable gain on the held-out split.

## Limitations
- Small data subset, a single failure threshold, a single predicted path per vehicle, no map or neighbour input to the predictor.

## Next steps
- Multi-path prediction (6 trajectories), neighbouring-vehicle input, map input to the predictor.

## Files
- download_subset.py, build_dataset.py, dataset.py: data download and preprocessing
- baseline_cv.py, baseline_kf.py, train_lstm.py, train_unc.py, train_ensemble.py: models
- failure_detector.py, failure_detector2.py, map_features.py, risk_coverage.py, test_split.py: failure detection and evaluation
