# High-Risk vs. Low-Risk Lifting Classification from Wearable Sensors

**Can window-based EMG and IMU features tell a high-risk lift from a low-risk lift when a passive exoskeleton is worn?**

This project builds an end-to-end Python pipeline that turns raw wearable-sensor recordings into a machine-learning classifier. Holding exoskeleton use constant isolates lifting risk as the only variable.

## Results

A Random Forest classifier reached **67.6% accuracy** and **0.757 AUC-ROC** under leave-one-subject-out cross-validation. The model was always tested on a person it had never seen.

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Majority-class baseline | 0.485 | 0.414 | 0.833 | 0.553 | 0.500 |
| Logistic Regression | 0.620 | 0.623 | 0.655 | 0.635 | 0.670 |
| **Random Forest** | **0.676** | **0.724** | **0.628** | **0.666** | **0.757** |

EMG (muscle activity) features drove the classification. EMG max, std, mean and RMS were the four most important features, together about 45% of total importance. Even with exoskeleton support, muscles still respond measurably differently to high-risk lifts.

![Model comparison](figures/model_comparison.png)

![Feature importance](figures/feature_importance.png)

## Data

- 6 participants, each performing a high-risk and a low-risk lifting trial with an exoskeleton (12 trials)
- 8 wearable sensors per trial, each recording EMG (1,259 Hz), accelerometer and gyroscope (148 Hz)
- The raw dataset is not included in this repository.

## Pipeline

1. **Parse and split** each trial file into per-sensor and per-modality files (EMG, accelerometer, gyroscope).
2. **Clean** rows with missing values and run quality checks for outliers, flatlines and dropouts.
3. **Filter EMG** with a 20–450 Hz 4th-order Butterworth bandpass filter (zero-phase), then full-wave rectify.
4. **Window** signals into 250 ms non-overlapping windows and extract 13 features:
   - EMG: mean, max, min, std, RMS
   - Accelerometer and gyroscope magnitude: mean, max, sum, range
5. **Normalize** features with a per-participant z-score to remove differences between individuals.
6. **Average** features across the 8 sensors, giving 4,778 windows.
7. **Evaluate** with leave-one-subject-out cross-validation. The scaler is fit on training subjects only in each fold, so no test data leaks into training.
8. **Interpret** with feature importance, PCA, a correlation matrix and feature distributions.

## Why leave-one-subject-out?

A random 80/20 split would put windows from the same person in both training and test sets. The model could then learn each person's movement signature instead of the difference between high and low risk. Holding out one whole participant per fold gives an honest estimate of how the model generalizes to new people.

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, matplotlib

## Run it

The notebook was built in Google Colab.

1. Install the dependencies: `pip install -r requirements.txt`
2. Upload the dataset zip and update `zip_path` in the first code cell.
3. Run all cells in `lifting_risk_classification.ipynb`.

## Notes

This was an individual final project for a Data Science course at Santa Clara University. The preprocessing pipeline was adapted from an earlier team midterm project that asked a different question (exoskeleton vs. no exoskeleton).
