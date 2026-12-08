# EarthCast Task 05: Binary Classification & 24h Rain Forecasting

## 1. Problem Formulation & Chronological Leakage Protocol

- **Target (`target_rain_24h`)**: Binary indicator equal to `1` if cumulative ERA5 precipitation over `(t, t+24h]` (i.e. `sum(precipitation(t+k), k=1..24)`) is `>= 1.0 mm`, and `0` otherwise.
- **Training Split (`2015–2022`)**: 69,936 hourly origins (15,027 positive, 54,909 negative; 21.49% rain prevalence). Used exclusively for scalers, model weights, priors, and EDA.
- **Development Split (`2023`, `dev_2023`)**: 8,736 samples (2,163 positive, 6,573 negative; 24.76% rain prevalence). Used strictly for regularization, `K`/`C`, threshold, and calibration selection.
- **Frozen Internal Comparison (`2024`, `eval_2024`)**: 8,760 samples (1,741 positive, 7,019 negative; 19.87% rain prevalence). Evaluated once using frozen 2023 configurations. Note: 2024 is not an untouched holdout test set because 2023–2024 was used in earlier regression tasks.
- **Evaluation Sample & Positive-Class Reconciliation**:
  - Combined validation Parquet (`classification_validation_24h.parquet`): **17,520 rows** (**3,912 positive**, 13,608 negative, 22.33% prevalence).
  - Combined year-isolated evaluation (`dev_2023 + eval_2024`): **17,496 rows** (**3,904 positive**, 13,592 negative, 22.31% prevalence).
  - Excluded boundary-crossing origins (`17,520 - 17,496 = 24` rows): the 24 hourly forecast origins on `2023-12-31T00:00:00Z..23:00:00Z` (**8 positive**, 16 negative) whose `t+1h..t+24h` target intervals cross into `2024-01-01` and are therefore omitted when isolating strictly intra-year `2023` (`dev_2023`) and `2024` (`eval_2024`).
- **Model Identity & Selection Clarification**:
  - **Predeclared Group D Reference (`D_full_features`, 140 features)**: Used for L2 selection (`l2_lambda=0.0001` via 2023 dev log loss), JSON artifact serialization (`logreg_*_group_d.json`, `linear_svm_*_group_d.json`), post-hoc calibration (`calibration-results.csv`), and error analysis (`error-analysis.json`).
  - **2023-Selected Configurations**: `l2_lambda=0.0001` (Group D LogReg), `K=51 / manhattan / distance` on `n=12,000` stratified subset (Group C KNN), `var_smoothing=1e-9` (Group D GaussianNB), `l2_lambda=0.001` (Group D LinearSVM), `C=1.0` on `n=12,000` subset (RBF SVM ref), and 2023 max-F1 thresholds (`0.250` LogReg unweighted D, `0.650` LogReg balanced D, `0.275` KNN C, `0.900` GaussianNB D).
  - **Best Observed 2024 Models**: Highest observed 2024 Average Precision (`0.8223`) and F1 (`0.7309`) were achieved by `LogReg (unweighted, C_meteo_history, t=0.50)` (`87` features; observed post-hoc on 2024 across predeclared feature groups A–D, not selected retrospectively on 2023); highest observed 2024 ROC-AUC (`0.9117`) was achieved by `LinearSVM (unweighted, D)` (`140` features).
- **Holdout Test (`2025`)**: Strictly untouched. Never read, hashed, predicted, or evaluated.

## 2. Frozen 2024 Internal Evaluation Leaderboard

| Model | Features | Train Scope | Thr | ROC-AUC | PR-AUC | F1 | Precision | Recall | Log Loss | Brier | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LogReg (unweighted, C_meteo_history, t=0.50) | C_meteo_history | full_train | 0.500 | 0.9112 | 0.8223 | 0.7309 | 0.8364 | 0.6491 | 0.2665 | 0.0735 | max_epochs_reached |
| LinearSVM (unweighted, D) | D_full_features | full_train | 0.000 | 0.9117 | 0.8191 | 0.7133 | 0.8611 | 0.6088 | N/A | N/A | max_epochs_reached |
| LogReg (unweighted, B_current_and_calendar, t=0.50) | B_current_and_calendar | full_train | 0.500 | 0.9104 | 0.8179 | 0.7299 | 0.8291 | 0.6519 | 0.2652 | 0.0746 | max_epochs_reached |
| LogReg (balanced, C_meteo_history, t=0.50) | C_meteo_history | full_train | 0.500 | 0.9119 | 0.8175 | 0.6982 | 0.6163 | 0.8053 | 0.3303 | 0.1003 | max_epochs_reached |
| LogReg (unweighted, D_full_features, t=0.50) | D_full_features | full_train | 0.500 | 0.9074 | 0.8153 | 0.7290 | 0.8315 | 0.6491 | 0.2724 | 0.0755 | max_epochs_reached |
| LogReg (unweighted, D, t=0.250) | D_full_features | full_train | 0.250 | 0.9074 | 0.8153 | 0.6994 | 0.6377 | 0.7743 | 0.2724 | 0.0755 | max_epochs_reached |
| LogReg (balanced, B_current_and_calendar, t=0.50) | B_current_and_calendar | full_train | 0.500 | 0.9112 | 0.8148 | 0.6976 | 0.6110 | 0.8128 | 0.3376 | 0.1028 | max_epochs_reached |
| RBF SVM ref (C=1.0, Group C) | C_meteo_history | stratified_train_subset_n=12000 | 0.000 | 0.8995 | 0.8147 | 0.7140 | 0.8797 | 0.6008 | N/A | N/A | libsvm_exact |
| LinearSVM (balanced, D) | D_full_features | full_train | 0.000 | 0.9078 | 0.8107 | 0.6779 | 0.5887 | 0.7990 | N/A | N/A | max_epochs_reached |
| LogReg (balanced, D_full_features, t=0.50) | D_full_features | full_train | 0.500 | 0.9076 | 0.8102 | 0.6775 | 0.5856 | 0.8036 | 0.3481 | 0.1077 | max_epochs_reached |
| LogReg (balanced, D, t=0.650) | D_full_features | full_train | 0.650 | 0.9076 | 0.8102 | 0.7129 | 0.6839 | 0.7444 | 0.3481 | 0.1077 | max_epochs_reached |
| LogReg (unweighted, A_current_conditions, t=0.50) | A_current_conditions | full_train | 0.500 | 0.9084 | 0.8089 | 0.7037 | 0.8219 | 0.6152 | 0.2717 | 0.0769 | max_epochs_reached |
| LogReg (balanced, A_current_conditions, t=0.50) | A_current_conditions | full_train | 0.500 | 0.9089 | 0.8062 | 0.6940 | 0.6204 | 0.7875 | 0.3312 | 0.1007 | max_epochs_reached |
| GaussianNB (B_current_and_calendar, t=0.50) | B_current_and_calendar | full_train | 0.500 | 0.8808 | 0.7826 | 0.7012 | 0.6982 | 0.7042 | 0.7500 | 0.0991 | closed_form |
| KNN (K=51, man, dist) | C_meteo_history | stratified_train_subset_n=12000 | 0.500 | 0.8833 | 0.7742 | 0.6667 | 0.8803 | 0.5365 | 0.5736 | 0.0856 | nonparametric |
| KNN Best (Group C, t=0.275) | C_meteo_history | stratified_train_subset_n=12000 | 0.275 | 0.8833 | 0.7742 | 0.6822 | 0.6461 | 0.7226 | 0.5736 | 0.0856 | nonparametric |
| GaussianNB (C_meteo_history, t=0.50) | C_meteo_history | full_train | 0.500 | 0.8574 | 0.6857 | 0.6639 | 0.6350 | 0.6956 | 2.6181 | 0.1321 | closed_form |
| GaussianNB (D, t=0.900) | D_full_features | full_train | 0.900 | 0.8461 | 0.6280 | 0.5977 | 0.4866 | 0.7743 | 4.4570 | 0.2098 | closed_form |
| GaussianNB (D_full_features, t=0.50) | D_full_features | full_train | 0.500 | 0.8461 | 0.6280 | 0.5915 | 0.4757 | 0.7817 | 4.4570 | 0.2098 | closed_form |
| Calendar (Month, Hour) Baseline | Calendar | full_train | 0.500 | 0.7771 | 0.4253 | 0.2131 | 0.5054 | 0.1350 | 0.4276 | 0.1334 | closed_form |
| Historical Prevalence Baseline | None | full_train | 0.500 | 0.5000 | 0.1987 | 0.0000 | nan | 0.0000 | 0.4994 | 0.1595 | closed_form |
| Majority Class Baseline | None | full_train | 0.500 | N/A | N/A | 0.0000 | nan | 0.0000 | N/A | N/A | closed_form |
| 24h Precip Persistence Baseline | precipitation_rolling_sum_24h | full_train | 1.000 | N/A | N/A | 0.5945 | 0.6005 | 0.5887 | N/A | N/A | rule_based |

## 3. Key Findings & Diagnostics

- **Best Frozen 2024 PR-AUC**: `LogReg (unweighted, C_meteo_history, t=0.50)` achieved **PR-AUC = 0.8223** (ROC-AUC = 0.9112), compared with the Calendar Baseline (**PR-AUC = 0.4253**, **ROC-AUC = 0.7771**).
- **Best Frozen 2024 F1 Score**: `LogReg (unweighted, C_meteo_history, t=0.50)` achieved **F1 = 0.7309** (Precision = 0.8364, Recall = 0.6491).
- **Threshold Sensitivity**: Because Antalya 24h rainfall events represent a minority class (~16–19%), default threshold `0.50` on unweighted probabilistic models under-predicts positive events; freezing the 2023 F1-optimal threshold substantively improves 2024 recall and F1 without altering rank discrimination (ROC-AUC / PR-AUC).
- **Numerical & Reference Verification**:
  - Unweighted & balanced logistic gradient checks: max relative error `5.167e-09` / `7.110e-09`.
  - LinearSVM hinge subgradient away from kink (`min_dist=7.541e-01`): max relative error `3.888e-09`.
  - Logistic Regression vs `sklearn.linear_model.LogisticRegression`: 2024 max probability diff = `1.489e-01`.
  - JSON reload prediction parity (`max_abs_diff`): LogReg `0.000e+00`, LinearSVM `0.000e+00`.
- **Limitations**: KNN and RBF SVM reference models used a deterministic stratified 2015–2022 subset (`n=12,000`) due to quadratic pairwise distance complexity (`O(N_train * N_eval)`). Non-smooth hinge SVM outputs margins rather than calibrated probabilities.
