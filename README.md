# Tata Play Subscriber Retention & Support Copilot

## Overview

This capstone project develops an integrated data and AI solution for subscriber retention and customer support using synthetic Tata Play subscriber data.

The project consists of four connected parts:

- Part A: Data Foundation and SQL Analytics.
- Part B: Churn Prediction You Can Trust.
- Part C: Customer Segmentation, Spend Prediction and Revenue at Risk.
- Part D: LLM-Based Support and Retention Copilot.

The system identifies subscribers at risk of cancellation, estimates expected recharge revenue at risk, classifies support tickets, extracts structured information, retrieves relevant policies and generates validated retention recommendations.

### Key Results

| Metric | Result |
|---|---:|
| Clean subscribers | 2,400 |
| Clean recharge records | 12,985 |
| Churn prediction test accuracy | 80.00% |
| Churn prediction test F1 | 0.607 |
| Estimated test cost savings | INR 68,700 |
| Spend prediction R2 | 0.993 |
| Actual churners among top 15 | 12 |
| Top-15 estimated revenue at risk | INR 8,716.53 |
| Few-shot ticket classification accuracy | 97.26% |
| Successful ticket extractions | 146/150 |
| RAG top-3 source retrieval | 12/12 |
| Valid retention briefs | 15/15 |

## Reproduce

### Requirements

- Python 3.11 or 3.12.
- SQLite 3.25 or later.
- Git and pip.
- Internet access for initial dependency and embedding model downloads.

Verified environment: Python 3.12.10 and SQLite 3.49.1.

The requirements.txt file contains pinned dependencies from a clean environment. Dependency compatibility and required library imports have been verified.

The supplied mock LLM is used by default. No paid API key is required.

### 1. Clone and configure the repository

```powershell
git clone https://github.com/kavitha507/Tata-Play-Retention-Copilot.git
cd Tata-Play-Retention-Copilot
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

### 2. Generate the synthetic dataset

```powershell
python generate_data.py
```

Expected generation counts:

- Subscribers: 2,415
- Raw recharges: 13,055
- Support tickets: 150
- Policy documents: 5

### 3. Reproduce Part A

```powershell
python src/data_preprocessing.py
python src/clean_subscribers.py
python src/clean_recharges.py
python src/build_database.py
python src/run_sql.py
```

### 4. Reproduce Part B

```powershell
python src/features.py
python src/prepare_data.py
python src/leakage_experiment.py
python src/preprocessing.py
python src/train_model.py
python src/compare_models.py
python src/tune_tree.py
python src/tune_models.py
python src/threshold_selection.py
python src/final_evaluation.py
python src/interpret_model.py
```

### 5. Reproduce Part C

```powershell
python src/cluster_analysis.py
python src/create_segments.py
python src/correlation_analysis.py
python src/spend_model.py
python src/spend_stability.py
python src/revenue_at_risk.py
```

### 6. Reproduce Part D

```powershell
python src/test_llm_client.py
python src/classify_tickets.py
python src/extract_ticket_fields.py
python src/rag_policy_assistant.py
python src/copilot.py
```

Run all commands from the repository root. Grid search and the first embedding model download may take several minutes.

### Repository Structure

```text
Tata-Play-Retention-Copilot/
    data/
        raw/
        clean/
        policies/
        tataplay.db
    outputs/
    sql/
        queries.sql
    src/
    generate_data.py
    mock_llm.py
    requirements.txt
    README.md
    .gitignore
```

## Part A - Data Foundation

### A1. Raw Data Audit

| Metric | Subscribers | Recharges |
|---|---:|---:|
| Raw rows | 2415 | 13055 |
| Columns | 17 | 6 |
| Exact duplicate rows | 15 | 60 |
| Distinct primary identifiers | 2400 | 12995 |

Subscriber data quality issues:

- Missing age: 99 (4.10%).
- Missing payment mode: 116 (4.80%).
- Missing next-cycle recharge: 516 (21.37%).
- Invalid ages: 6.
- Raw city spellings: 22.
- Raw auto-renew spellings: 6.

Recharge data quality issues:

- Non-numeric recharge amounts: 366.
- Orphan recharge rows: 10.
- Raw status spellings: 6.

Column-level data types, missing counts and percentages are exported to:

- outputs/raw_subscribers_audit.csv
- outputs/raw_recharges_audit.csv

### A2. Subscriber Cleaning

Exact duplicate rows were removed. City names and auto-renew values were standardized. Invalid ages outside 10-100 were converted to missing values.

Missing values were preserved during cleaning instead of being imputed before the machine-learning split.

| Metric | Clean Result |
|---|---:|
| Subscribers | 2400 |
| Missing age | 104 |
| Missing payment mode | 114 |
| Missing next-cycle recharge | 514 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |
| Auto-renew Yes | 1045 |
| Auto-renew No | 1355 |

City normalization includes Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi and Hyd to Hyderabad.

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

### A3. Recharge Cleaning

- Removed 60 duplicate records.
- Removed 10 orphan records.
- Standardized recharge statuses.
- Converted recharge amounts to numeric values.
- Rebuilt 364 invalid amounts using the corresponding subscriber monthly recharge.
- Parsed recharge dates.

| Status | Records |
|---|---:|
| Success | 11442 |
| Failed | 1422 |
| Pending | 121 |
| Total | 12985 |

Total successful recharge revenue: INR 6,457,573.

### A4. SQLite Database

The cleaned datasets are stored in data/tataplay.db.

| Table | Rows |
|---|---:|
| subscribers | 2400 |
| recharges | 12985 |
| plans | 6 |

### A5. SQL Analytics

#### Q1. Revenue by Plan

Only successful recharges contribute to revenue.

| Plan | Total Revenue INR | Average Recharge INR | Distinct Subscribers |
|---|---:|---:|---:|
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.60 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.30 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |

An independent Pandas aggregation matches the SQL results.

#### Q2. Subscribers Without Successful Recharges

- Never successfully recharged: 76.
- Zero-tenure subscribers among them: 68.

A LEFT JOIN preserves subscribers without successful recharge records. An INNER JOIN would exclude them.

#### Q3. City-wise Revenue Rankings

| City | RANK = 1 | DENSE_RANK = 1 | ROW_NUMBER = 1 |
|---|---:|---:|---:|
| Bengaluru | 10 | 10 | 1 |
| Chennai | 10 | 10 | 1 |
| Delhi | 5 | 5 | 1 |
| Hyderabad | 5 | 5 | 1 |
| Kolkata | 2 | 2 | 1 |
| Mumbai | 6 | 6 | 1 |
| Pune | 4 | 4 | 1 |

RANK preserves ties and leaves gaps. DENSE_RANK preserves ties without gaps. ROW_NUMBER assigns a unique position to each subscriber.

Kolkata example:

| Subscriber | Revenue | Rank | Dense Rank | Row Number |
|---|---:|---:|---:|---:|
| TP00074 | 6876 | 1 | 1 | 1 |
| TP00917 | 6876 | 1 | 1 | 2 |
| TP00143 | 6582 | 3 | 2 | 3 |
| TP01355 | 6582 | 3 | 2 | 4 |

#### Q4. Running Recharge Total

Subscriber TP00010:

| Recharge Date | Amount INR | Running Total INR |
|---|---:|---:|
| 2025-10-15 | 498 | 498 |
| 2025-12-15 | 498 | 996 |
| 2026-01-15 | 498 | 1494 |
| 2026-02-15 | 498 | 1992 |
| 2026-03-13 | 498 | 2490 |

The running total uses a window function ordered by recharge date and recharge ID.

All four SQL queries and independent verification checks passed.




### Complete Raw Data Audit

#### Subscribers (2,415 rows x 17 columns)

| Column | Data Type | Missing Count | Missing Percentage |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.0% |
| city | str | 0 | 0.0% |
| plan_id | str | 0 | 0.0% |
| tenure_months | int64 | 0 | 0.0% |
| age | float64 | 99 | 4.0994% |
| payment_mode | str | 116 | 4.8033% |
| auto_renew | str | 0 | 0.0% |
| add_on_count | int64 | 0 | 0.0% |
| monthly_recharge_inr | int64 | 0 | 0.0% |
| hours_watched_per_week | float64 | 0 | 0.0% |
| hd_hours_per_week | float64 | 0 | 0.0% |
| sports_hours_per_week | float64 | 0 | 0.0% |
| channels_watched | int64 | 0 | 0.0% |
| support_calls_90d | int64 | 0 | 0.0% |
| closure_request_logged | str | 0 | 0.0% |
| next_cycle_recharge_inr | float64 | 516 | 21.3665% |
| churned | int64 | 0 | 0.0% |

#### Recharges (13,055 rows x 6 columns)

| Column | Data Type | Missing Count | Missing Percentage |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.0% |
| subscriber_id | str | 0 | 0.0% |
| recharge_date | str | 0 | 0.0% |
| amount_inr | str | 0 | 0.0% |
| status | str | 0 | 0.0% |
| channel | str | 0 | 0.0% |

## Part B - Churn Prediction You Can Trust

### B1. Business Problem

| Component | Definition |
|---|---|
| Decision maker | Retention desk |
| Decision | Whether to target a subscriber with a retention offer |
| Target | churned |
| Problem type | Binary classification |
| False negative cost | INR 1200 |
| False positive cost | INR 300 |
| Positive class | Subscriber churns |
| Overall churn rate | 514 of 2400 (21.42%) |

A false negative represents a missed churner. A false positive represents an unnecessary retention offer.

### B2. Feature Engineering

The prediction snapshot is 2026-03-31.

Recharge history features:

- n_success_6m: successful recharges in the last six months.
- n_failed_6m: failed recharges in the last six months.
- recency_days: days since the most recent successful recharge.

Missing recharge counts are filled with zero. Recency remains missing for the 76 subscribers without a successful recharge.

The dataset contains 16 legitimate predictor features.

Numerical features:

- tenure_months
- age
- add_on_count
- monthly_recharge_inr
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d
- n_success_6m
- n_failed_6m
- recency_days

Categorical features:

- city
- plan_id
- payment_mode
- auto_renew

### B3. Data Splitting and Leakage

Stratified splitting with random_state=42 was used.

| Split | Subscribers | Churners |
|---|---:|---:|
| Training | 1440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The subscriber identifier, target and future-information columns are excluded from the predictors.

Leakage columns:

- closure_request_logged
- next_cycle_recharge_inr

| Experiment | Validation Accuracy | Validation F1 |
|---|---:|---:|
| With leakage | 0.9833 | 0.9612 |
| Without leakage | 0.8229 | 0.5143 |

Future information artificially improves validation performance but is unavailable at prediction time. A model using these columns cannot be deployed for advance churn prediction because the information becomes available only during or after the target period.

### B4. Preprocessing and Baseline

Numerical preprocessing uses median imputation and StandardScaler.

Categorical preprocessing uses most-frequent imputation and OneHotEncoder with handle_unknown=ignore.

Preprocessing is fitted on training data only.

| Dataset | Before | After |
|---|---|---|
| Training | 1440 x 16 | 1440 x 31 |
| Validation | 480 x 16 | 480 x 31 |
| Test | 480 x 16 | 480 x 31 |

Training median age: 38.

Training tenure mean: 22.6528 months.
Full dataset tenure mean: 22.46 months.

These means differ because the training set is a random subset of the full dataset. The scaler learns statistics only from training rows to prevent leakage.

No missing values remain after preprocessing.

Majority-class validation baseline:

- Accuracy: 0.7854.
- F1-score: 0.

Accuracy alone is misleading because most subscribers do not churn.

### B5. Model Comparison

| Model | Training Accuracy | Validation Accuracy | Validation Precision | Validation Recall | Validation F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

Unrestricted tree models can overfit the training data. All later churn models use a Pipeline containing the ColumnTransformer and estimator, ensuring preprocessing is fitted only on the appropriate training rows.

### B6. Decision Tree Depth Experiment

| Depth | Training Accuracy | Validation Accuracy | Validation F1 |
|---|---:|---:|---:|
| 1 | 0.815 | 0.777 | 0.434 |
| 2 | 0.832 | 0.810 | 0.413 |
| 3 | 0.839 | 0.806 | 0.408 |
| 4 | 0.844 | 0.800 | 0.422 |
| 5 | 0.863 | 0.796 | 0.529 |
| 6 | 0.883 | 0.798 | 0.545 |
| 7 | 0.908 | 0.777 | 0.488 |
| 8 | 0.924 | 0.752 | 0.489 |
| 9 | 0.944 | 0.758 | 0.468 |
| 10 | 0.957 | 0.746 | 0.440 |

Depth 6 provides the highest validation F1 in this experiment. Increasing depth beyond this point increases training accuracy while validation performance deteriorates, showing overfitting. A greedy decision tree repeatedly chooses locally beneficial splits and can eventually learn noise rather than generalizable patterns.

### B7. Hyperparameter Tuning

GridSearchCV uses five-fold stratified cross-validation, shuffled with random_state=42, and F1 scoring on training data only.

Logistic Regression C values:

0.01, 0.1, 1, 10, 100.

Random Forest search:

- n_estimators: 50, 100, 150.
- max_depth: 3, 4, 5, 6, 8.
- max_features: 3, 4, 5.

The Random Forest search evaluates 45 combinations and 225 cross-validation fits.

| Model | Best Parameters | Mean CV F1 | CV Standard Deviation |
|---|---|---:|---:|
| Logistic Regression | C=100 | 0.5073 | 0.035 |
| Random Forest | trees=100, depth=8, features=5 | 0.4385 | 0.061 |

### B8. Cost-Sensitive Threshold Selection

Thresholds from 0.10 to 0.90 were evaluated in steps of 0.05 using validation predictions.

Business cost = 1200 * FN + 300 * FP.

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 265 | 112 | 19 | 84 | 0.429 | 0.816 | 0.562 | 56400 |
| Random Forest | 0.30 | 308 | 69 | 27 | 76 | 0.524 | 0.738 | 0.613 | 53100 |

Random Forest was selected because its validation cost of INR 53,100 was lower than Logistic Regression's INR 56,400. It also achieved a higher validation F1. Logistic Regression is easier to explain using coefficients, whereas Random Forest requires feature importance and additional interpretation. The lower validation business cost justifies selecting Random Forest despite this explainability trade-off.

The test set was not used to select the model or threshold.

### B9. Final Test Evaluation

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold | 0.20 | 0.30 |
| True negatives | 275 | 310 |
| False positives | 102 | 67 |
| False negatives | 17 | 29 |
| True positives | 86 | 74 |
| Accuracy | 0.7521 | 0.8000 |
| Precision | 0.4574 | 0.5248 |
| Recall | 0.8350 | 0.7184 |
| F1-score | 0.5911 | 0.6066 |
| Test cost INR | 51000 | 54900 |

Selected model: Random Forest.

Although Logistic Regression has a lower observed test cost, changing the selected model after observing test results would compromise the held-out evaluation.

| Strategy | Test Cost INR |
|---|---:|
| No retention action | 123600 |
| Offer everyone | 113100 |
| Selected Random Forest | 54900 |

Savings versus no action: INR 68,700 (55.58%).

Savings versus offering everyone: INR 58,200.

Acceptance criteria:

| Criterion | Result | Status |
|---|---:|---|
| Cost at most 60% of no-action cost | 54900 | PASS |
| Recall at least 0.55 | 0.7184 | PASS |
| F1 at least 0.50 | 0.6066 | PASS |

The selected pipeline is saved in outputs/churn_model.joblib.

Reloaded model predictions match the original predictions.

Test probabilities for 480 subscribers are saved in outputs/test_scores.csv.

### B10. Model Interpretation

Top five Random Forest feature importances:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.196122 |
| recency_days | 0.090646 |
| tenure_months | 0.081846 |
| n_success_6m | 0.078591 |
| hd_hours_per_week | 0.066802 |

Selected standardized Logistic Regression coefficients:

| Feature | Coefficient |
|---|---:|
| support_calls_90d | 1.074682 |
| tenure_months | -0.511159 |
| n_failed_6m | 0.211074 |

More support calls and failed recharges are associated with increased churn risk. Longer tenure is associated with reduced churn risk.

These associations are not evidence of causation.

#### Business interpretation of Random Forest features

- support_calls_90d: Frequent support calls may indicate unresolved customer problems.
- recency_days: Time since the last successful recharge helps identify inactive subscribers.
- tenure_months: Subscriber history helps distinguish new and established customers.
- n_success_6m: Successful recharge frequency indicates payment continuity.
- hd_hours_per_week: HD viewing activity provides information about service engagement.

#### Cross-validation consistency

Logistic Regression is more consistent across folds because its F1 standard deviation (0.035) is lower than Random Forest's (0.061). Lower variation indicates more stable performance across different training and validation subsets.

#### Data isolation and evaluation order

1. Training data: fit preprocessing, train models and perform cross-validation.
2. Validation data: compare models, select tree depth, choose cost-optimal thresholds and select the final model.
3. Test data: evaluate the selected model and the tuned alternatives only after model and threshold selection.

No imputer, scaler, encoder or threshold search saw test rows during fitting or selection. The two future-information columns were excluded from all legitimate churn models and used only in the controlled leakage experiment.

## Part C - Segments, Spend Model and Revenue at Risk

### C1. K-Means Clustering

Three standardized features are used:

- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

K-Means uses random_state=42 and n_init=10.

| K | Inertia | Silhouette |
|---|---:|---:|
| 2 | 3728.22 | 0.4199 |
| 3 | 2812.96 | 0.3464 |
| 4 | 2193.93 | 0.3400 |
| 5 | 1781.09 | 0.3434 |
| 6 | 1502.48 | 0.3440 |
| 7 | 1292.83 | 0.3638 |
| 8 | 1191.42 | 0.3355 |

K=8 has lower inertia than K=2 because more centroids reduce within-cluster squared distances. K=2 has the highest silhouette because the two broad groups are relatively well separated, but it produces coarse segmentation. Neither metric alone determines the most useful business segmentation.

K=4 is selected as a business-interpretable compromise between cluster separation, inertia reduction and useful retention profiles.

### C2. Segment Profiles

| Segment | Subscribers | Avg Tenure | Avg Weekly Hours | Avg Recharge INR | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Budget / Moderate-Risk | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Loyal Standard | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.63% |
| At-Risk New | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

The At-Risk New segment has the highest churn rate. Premium subscribers have the highest average recharge value.

All 2400 subscribers receive exactly one segment assignment.

Churn labels are used only to describe segments after clustering, not to construct them. Cluster IDs are arbitrary labels and have no ordinal meaning.

#### Recommended retention actions

| Segment ID | Segment | Recommended Action |
|---|---|---|
| 0 | Budget / Moderate-Risk | Recommend affordable recharge plans. |
| 1 | Loyal Standard | Provide loyalty rewards to maintain engagement. |
| 2 | Premium | Prioritize personalized support to protect high-value revenue. |
| 3 | At-Risk New | Provide onboarding assistance and proactive recharge support. |

These are proposed business strategies, not experimentally validated outcomes. Actual offers must follow the retention policy.

### C3. New Subscriber Assignment

New subscriber:

- Tenure: 4 months.
- Weekly viewing: 15 hours.
- Monthly recharge: INR 520.

Standardized features:

[-1.2063, -0.3226, -0.1429]

| Cluster | Euclidean Distance |
|---|---:|
| 0 | 1.7083 |
| 1 | 2.0937 |
| 2 | 3.1170 |
| 3 | 0.1529 |

The nearest centroid is cluster 3, At-Risk New.

Manual distance calculation and K-Means prediction agree.

### C4. Correlation Analysis

#### Complete correlation matrix

| Feature | Viewing Hours | HD Hours | Sports Hours | Channels Watched | Add-on Count |
|---|---:|---:|---:|---:|---:|
| Viewing Hours | 1.000 | 0.979 | 0.947 | 0.938 | 0.418 |
| HD Hours | 0.979 | 1.000 | 0.927 | 0.921 | 0.414 |
| Sports Hours | 0.947 | 0.927 | 1.000 | 0.891 | 0.397 |
| Channels Watched | 0.938 | 0.921 | 0.891 | 1.000 | 0.392 |
| Add-on Count | 0.418 | 0.414 | 0.397 | 0.392 | 1.000 |

Sports hours and channels watched have a correlation of 0.891, which is below the absolute correlation threshold of 0.90.

#### Feature pairs above 0.90

| Feature Pair | Correlation |
|---|---:|
| Viewing hours and HD hours | 0.979 |
| Viewing hours and sports hours | 0.947 |
| Viewing hours and channels watched | 0.938 |
| HD hours and sports hours | 0.927 |
| HD hours and channels watched | 0.921 |

These strong correlations indicate multicollinearity, which can make ordinary regression coefficients unstable.

### C5. Spend Prediction

The regression dataset contains 1886 active subscribers.

Training rows: 1508.
Testing rows: 378.

Target: next_cycle_recharge_inr.

Seven predictors:

- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

Linear Regression, Ridge and Lasso use standardized features.

Ridge and Lasso alpha values are selected using five-fold cross-validation and R2 scoring.

| Model | Best Alpha | CV R2 | Test R2 | MAE INR | RMSE INR |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.9941 | 0.9930 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.1564 | 24.7010 |
| Lasso | 0.10 | 0.9941 | 0.9930 | 20.1135 | 24.6488 |

Lasso sets the coefficients of tenure_months, hours_watched_per_week and channels_watched to exactly zero. Its L1 penalty encourages sparse coefficients, allowing redundant correlated predictors to be removed while retaining similar predictive information in other features. A zero coefficient does not necessarily mean the feature has no business relevance.

The tuned Ridge pipeline is saved in outputs/spend_model.joblib.

The high R2 reflects the synthetic data generation process and should not be interpreted as guaranteed real-world performance.

### C6. Coefficient Stability

Five repeated experiments use 80% samples of the regression training set.

| Seed | Linear Regression | Ridge Alpha=30 |
|---|---:|---:|
| 0 | -5.731 | 13.260 |
| 1 | -1.712 | 15.554 |
| 2 | -4.839 | 13.581 |
| 3 | -7.736 | 13.024 |
| 4 | -4.733 | 13.786 |

Population standard deviation of viewing-hours coefficients:

- Linear Regression: 1.945.
- Ridge: 0.896.

Ridge reduces coefficient variability by approximately 54%. Regularization helps stabilize coefficients under multicollinearity. Individual ordinary regression coefficients should therefore be interpreted cautiously because correlated predictors can exchange explanatory weight across different training samples.

### C7. Revenue at Risk

Expected revenue at risk is calculated as:

churn_probability * predicted_next_recharge_inr

The analysis uses the 480 held-out test subscribers and the saved churn and spend models.

| Rank | Subscriber | Churn Probability | Predicted Recharge INR | Revenue Risk INR |
|---|---|---:|---:|---:|
| 1 | TP00798 | 0.8176 | 973.55 | 796.00 |
| 2 | TP02346 | 0.7270 | 1012.06 | 735.79 |
| 3 | TP02228 | 0.5828 | 1194.10 | 695.89 |
| 4 | TP00923 | 0.5319 | 1298.76 | 690.81 |
| 5 | TP00986 | 0.7046 | 908.66 | 640.20 |
| 6 | TP00453 | 0.5758 | 1037.07 | 597.15 |
| 7 | TP00061 | 0.6887 | 866.39 | 596.67 |
| 8 | TP01620 | 0.6533 | 893.39 | 583.63 |
| 9 | TP00188 | 0.6572 | 784.09 | 515.33 |
| 10 | TP02317 | 0.4429 | 1116.04 | 494.27 |
| 11 | TP01548 | 0.3662 | 1320.75 | 483.71 |
| 12 | TP01015 | 0.4021 | 1195.13 | 480.60 |
| 13 | TP00834 | 0.6513 | 726.82 | 473.37 |
| 14 | TP00447 | 0.4435 | 1059.25 | 469.76 |
| 15 | TP02113 | 0.7454 | 621.59 | 463.35 |

Total estimated revenue at risk: INR 8,716.53.

Actual churners among top 15: 12.

Acceptance criterion of at least 9 actual churners: PASS.

The complete priority list, including segment names and actual churn labels, is saved in outputs/retention_priority.csv.

These are retrospective test-set estimates, not confirmed future revenue losses.

## Part D - Support Copilot

### D1. LLM Client

The reusable call_llm function accepts conversation messages, temperature and maximum token settings.

The supplied mock LLM is the default backend.

#### Optional live API configuration

The default LLM_MODE is mock and requires no real API key.

To enable live mode, set these PowerShell environment variables:

- $env:LLM_MODE = "live"
- $env:OPENROUTER_API_KEY = "YOUR_API_KEY"

Then run python src/llm_client.py.

The same call_llm function uses requests.post in live mode.

Endpoint: https://openrouter.ai/api/v1/chat/completions

Model: openai/gpt-4o-mini

To return to mock mode, set $env:LLM_MODE = "mock".

Never commit real API keys to GitHub. All reported project results use the supplied mock backend. Live mode was not tested.

The client handles HTTP errors, rate-limit retries and truncated responses.

| Demonstration | Result |
|---|---|
| Missing authorization | HTTP 401 |
| Incorrect URL | HTTP 404 |
| Token limit | finish_reason=length |
| Conversation without history | Name unknown |
| Conversation with history | Name remembered |
| Successful logical requests | 30 |
| Total mock API calls | 33 |
| Recovered rate limits | 3 |

Rate limits are handled using bounded exponential backoff. Conversation history must be included in the messages supplied to the model.

All LLM client demonstrations passed.

### D2. Ticket Classification

LangChain prompt templates and output parsing are used to compare weak, zero-shot and few-shot prompting.

| Strategy | Tickets | Valid | Correct | Accuracy |
|---|---:|---:|---:|---:|
| Weak | 146 | 0 | 0 | 0.00% |
| Zero-shot | 146 | 146 | 123 | 84.25% |
| Few-shot | 146 | 146 | 142 | 97.26% |

Each strategy recovered 18 rate-limit responses.

Few-shot prompting improves classification by providing examples and clearer category boundaries.

Remaining few-shot errors:

| Ticket | Expected | Predicted |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

Errors demonstrate challenges involving multiple intents, negation and identification of the primary customer request.

All four misclassified tickets mention multiple intents. Improve the prompt by instructing the classifier to prioritize the customer's primary request and distinguish negated intentions. Add representative examples of ambiguous, multi-intent and negated tickets.

Chain-of-thought prompting may justify its additional token cost for complex multi-step reasoning tasks. It is unnecessary for this simple four-label classification task, where concise label-only responses are sufficient.

Results are saved in outputs/ticket_classification.csv.

### D3. Structured Ticket Extraction

Pydantic validates structured ticket records containing:

- subscriber_id: optional string.
- category: billing, signal, plan_change, cancellation or other.
- urgency: integer from 1 to 5.
- wants_refund: boolean.

Validation demonstrations:

- String urgency "3" is converted to integer 3.
- Urgency 9 is rejected.
- Unsupported category refund is rejected.

Invalid responses trigger corrective retries containing the previous response and validation error.

A maximum of three attempts is permitted. After three unsuccessful attempts, the ticket is recorded for manual review instead of crashing the extraction process or fabricating a valid record.

| Result | Count |
|---|---:|
| Total tickets | 150 |
| First-attempt successes | 118 |
| Successes after retry | 28 |
| Total valid records | 146 |
| Manual review required | 4 |
| Refund requests | 31 |
| Missing subscriber IDs | 75 |

First-attempt failures:

- Non-JSON responses: 16.
- Schema validation failures: 16.

Valid category distribution:

| Category | Count |
|---|---:|
| billing | 51 |
| signal | 48 |
| plan_change | 28 |
| cancellation | 19 |

Manual review tickets: T0018, T0059, T0104 and T0141.

Failed records are not replaced with invented information.

#### Detailed first-attempt failure breakdown

| Failure Type | Reference Count |
|---|---:|
| JSON wrapped in conversational prose | 12 |
| Unreadable tickets | 4 |
| Urgency outside the allowed range (7) | 6 |
| Category outside the allowed list | 10 |
| Total | 32 |

These are the assignment reference counts. The observed aggregate counts are 16 non-JSON failures and 16 schema failures.

The extraction success rate is 97.33% (146/150).

In production, manual_review tickets would be routed to a human support agent with the original ticket and validation error. The agent would correct or request missing information before further processing.

Pydantic rejects urgency 9 with less_than_equal and category refund with literal_error.

Results are saved in outputs/ticket_extractions.jsonl.

### D4. Retrieval-Augmented Generation

The policy assistant uses five supplied policy documents and ChromaDB with its default ONNX all-MiniLM-L6-v2 embedding model.

Configuration:

- Chunk size: 400 characters.
- Overlap: 60 characters.
- Total chunks: 13.
- Similarity metric: cosine.
- Retrieval: top 3 chunks.
- Minimum top-1 similarity: 0.32.

Retrieved policy text and source filenames are included in the grounded prompt.

The assistant is instructed to answer only using the supplied policy context.

Fallback response:

I don't have enough information to answer that.

### D5. RAG Evaluation

| Metric | Result |
|---|---:|
| Total evaluation questions | 16 |
| Answerable questions | 12 |
| Unanswerable questions | 4 |
| Top-1 source hits | 12/12 |
| Top-3 source hits | 12/12 |
| Expected facts found | 12/12 |
| Correct unanswerable fallbacks | 4/4 |
| Keyword baseline source hits | 9/12 |
| Mean answerable top-1 similarity | 0.5135 |

Answerable top-1 similarities range from approximately 0.334 to 0.637.

Unanswerable similarities:

| Question Topic | Similarity |
|---|---:|
| Cricket | 0.0694 |
| Paneer | -0.0466 |
| Student discount | 0.2954 |
| International roaming | 0.3037 |

The threshold of 0.32 separates these evaluation examples. Its narrow margin requires further validation on unseen questions.

The ungrounded assistant returns non-fallback responses for all 16 questions, including questions not supported by the policies. Grounding and abstention reduce unsupported answers.

#### Example of an ungrounded answer

Question: Does the company offer a student discount?

Ungrounded response: As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.

Grounded response: I don't have enough information to answer that.

The ungrounded response invents a processing time and fee without policy evidence. The grounded assistant correctly abstains. The mock returns the same invented answer for all 16 ungrounded questions.

### D6. Chunk Size Comparison

| Chunk Size | Overlap | Chunks | Top-3 Source Hits | Retrieved Fact Hits | Grounded Fact Hits |
|---|---:|---:|---:|---:|---:|
| 400 | 60 | 13 | 12/12 | 12/12 | 12/12 |
| 200 | 30 | 25 | 12/12 | 11/12 | 8/12 |

Both configurations retrieve the correct source documents, but smaller chunks can separate policy conditions from their associated actions. Consequently, retrieving the correct document does not guarantee that the retrieved text contains the complete fact needed to answer the question.

The 400-character configuration is retained because it preserves complete facts more reliably.

### D7. Integrated Retention Copilot

The integrated system combines:

- SQLite subscriber and recharge records.
- Shared feature engineering.
- Saved churn prediction pipeline.
- Predicted recharge revenue.
- Customer segment assignments.
- Policy retrieval.
- Pydantic-validated retention briefs.

For each priority subscriber, the copilot retrieves database facts, reconstructs features and verifies the churn probability against the saved priority list to four decimal places.

Risk bands:

| Risk | Probability |
|---|---|
| High | At least 0.40 |
| Medium | At least 0.20 and below 0.40 |
| Low | Below 0.20 |

The policy retrieval query includes risk band, tenure and failed recharge count.

Recommendations must follow the retrieved retention policy.

| Policy Condition | Recommended Action |
|---|---|
| High risk and at least 3 failed recharges | Auto-renew setup call and 7-day grace extension |
| Other high risk with tenure at least 12 months | 15% loyalty discount on next three recharges |
| Other high risk | Free add-on pack for 2 months |
| Medium or low risk | No retention offer; monitor account |

### D8. Final Copilot Results

| Verification | Result |
|---|---|
| Valid retention briefs | 15/15 |
| Churn probability consistency | PASS |
| Pydantic validation | PASS |
| Policy consistency | PASS |
| Correct policy source | 15/15 |

Risk distribution:

| Risk Band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

Recommended actions:

| Action | Subscribers |
|---|---:|
| Auto-renew setup and grace extension | 4 |
| Loyalty discount | 4 |
| Free add-on pack | 6 |
| Monitor without offer | 1 |

All 15 briefs cite retention_offers_policy.txt.

The final output is saved in outputs/retention_briefs.jsonl.

## Important Output Files

| File | Purpose |
|---|---|
| outputs/raw_subscribers_audit.csv | Subscriber data audit |
| outputs/raw_recharges_audit.csv | Recharge data audit |
| outputs/sql_q1_revenue.csv | Revenue by plan |
| outputs/sql_q2_no_success.csv | Subscribers without successful recharges |
| outputs/sql_q3_rankings.csv | City-wise revenue rankings |
| outputs/sql_q4_running_total.csv | Running recharge totals |
| outputs/sql_ranking_counts.csv | Ranking verification |
| outputs/churn_features.csv | Engineered features |
| outputs/leakage_experiment.csv | Leakage comparison |
| outputs/grid_search_results.csv | Hyperparameter tuning |
| outputs/threshold_results.csv | Cost-sensitive thresholds |
| outputs/final_test_evaluation.csv | Final held-out evaluation |
| outputs/churn_model.joblib | Selected churn pipeline |
| outputs/test_scores.csv | Held-out churn probabilities |
| outputs/random_forest_importance.csv | Feature importance |
| outputs/logistic_coefficients.csv | Logistic coefficients |
| outputs/kmeans_metrics.csv | Clustering evaluation |
| outputs/segments.csv | Subscriber segment assignments |
| outputs/segment_profiles.csv | Segment summaries |
| outputs/new_subscriber_distances.csv | New subscriber cluster assignment |
| outputs/correlation_matrix.csv | Correlation analysis |
| outputs/spend_model_comparison.csv | Regression evaluation |
| outputs/lasso_coefficients.csv | Lasso feature coefficients |
| outputs/spend_stability.csv | Coefficient stability |
| outputs/spend_model.joblib | Tuned Ridge pipeline |
| outputs/retention_priority.csv | Revenue-based priority list |
| outputs/ticket_classification.csv | Ticket classification results |
| outputs/ticket_extractions.jsonl | Validated ticket records |
| outputs/policy_chunks.csv | Policy chunks |
| outputs/rag_eval.csv | Policy assistant evaluation |
| outputs/rag_chunk_comparison.csv | Chunk-size comparison |
| outputs/retention_briefs.jsonl | Final retention recommendations |

## Limitations and Next Steps

### Limitations

1. The project uses synthetic data rather than actual Tata Play subscriber records.
2. The dataset represents a single prediction snapshot rather than multiple time periods.
3. Model accuracy and estimated savings may not generalize to production data.
4. The deterministic mock LLM does not represent the full variability of production language models.
5. Revenue-at-risk prioritization is demonstrated retrospectively on held-out test subscribers.
6. The RAG similarity threshold has a narrow separation margin and was evaluated on a small question set.
7. Correlated features can make individual model coefficients difficult to interpret.
8. Estimated revenue at risk is not guaranteed revenue loss.

### Next Steps

- Validate the system using authorized real-world subscriber data.
- Perform time-based validation and monitor model drift.
- Calibrate churn probabilities on independent data.
- Evaluate retention campaigns through controlled experiments.
- Expand the policy knowledge base and RAG evaluation dataset.
- Introduce human review for uncertain or sensitive recommendations.
- Apply appropriate privacy, security and access controls.

## Conclusion

The project demonstrates an end-to-end subscriber retention and support workflow integrating reliable data preparation, SQL analytics, cost-sensitive machine learning, customer segmentation, revenue estimation, structured LLM extraction and policy-grounded recommendations.

The selected churn model satisfies the tested business-cost, recall and F1 acceptance criteria. The integrated retention copilot produces 15 validated, policy-consistent recommendations.

This is an educational capstone using synthetic data and a mock LLM, not a deployed Tata Play production system.
