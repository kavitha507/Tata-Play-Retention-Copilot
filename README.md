# Tata Play Subscriber Retention & Support Copilot

## Overview

This project develops a data-driven subscriber retention and support copilot for Tata Play. It combines data cleaning, SQL analytics, churn prediction, customer segmentation, revenue-at-risk estimation, ticket classification, structured information extraction, and retrieval-augmented generation (RAG).

The system identifies subscribers who may churn, estimates their potential recharge revenue at risk, classifies customer support tickets, retrieves relevant policy information, and generates policy-grounded retention recommendations.

### Main objectives

- Build a clean and reliable subscriber database.
- Predict subscriber churn using machine learning.
- Identify meaningful customer segments.
- Estimate subscriber recharge revenue at risk.
- Classify support tickets and extract structured information.
- Retrieve policy information and generate retention recommendations.

## Reproduce

### Requirements

- Python 3.11 or later
- SQLite 3.25 or later
- pip
- Git

### Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Tata-Play-Retention-Copilot
```

Create and activate a virtual environment.

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

### Generate data

```powershell
python generate_data.py
```

Expected generated data:

- 2,415 subscribers
- 13,055 raw recharge records
- 150 support tickets
- 5 policy documents

The project uses the supplied offline mock LLM implementation for reproducible LLM experiments. No paid API key is required.

Run the source scripts from the project root directory. The scripts generate cleaned datasets, the SQLite database, machine-learning models, evaluation results, policy indexes, and retention briefs under the project directories.

## Part A â€“ Data Foundation

### Data cleaning

The raw subscriber dataset contained 2,415 records. After removing 15 exact duplicate records, 2,400 unique subscriber records remained.

Missing values were identified in:

- Age: 104
- Payment mode: 114
- Next-cycle recharge amount: 514

Invalid ages outside the range of 10â€“100 were treated as missing. Missing values were not arbitrarily filled in the cleaned subscriber dataset.

Recharge cleaning:

- Raw recharge records: 13,055
- Exact duplicate records removed: 60
- Orphan recharge records removed: 10
- Final recharge records: 12,985
- Invalid recharge amounts rebuilt: 364

Recharge status distribution:

| Status | Records |
|---|---:|
| Successful | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

Total successful recharge value: **â‚¹6,457,573**.

### SQLite database

Created a SQLite database containing:

| Table | Records |
|---|---:|
| Plans | 6 |
| Recharges | 12,985 |
| Subscribers | 2,400 |

SQL analysis covered:

- Revenue by plan.
- Subscribers without successful recharges.
- Ranking subscribers within cities using window functions.
- Running successful recharge totals.

## Part B â€“ Churn Prediction You Can Trust

### Feature engineering

Created three additional features using recharge history:

- `n_success_6m`
- `n_failed_6m`
- `recency_days`

The feature dataset contains 2,400 subscribers and 20 columns.

The data was divided into:

| Dataset | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Test | 480 |

The test dataset was reserved for final evaluation.

### Preprocessing

- Numerical features: median imputation and standard scaling.
- Categorical features: most-frequent imputation and one-hot encoding.
- Preprocessing was fitted on training data only.

The transformed training dataset contained 31 features.

### Model comparison

| Model | Validation Accuracy | Validation F1 |
|---|---:|---:|
| Logistic Regression | 0.833 | 0.560 |
| Decision Tree | 0.750 | 0.459 |
| Random Forest | 0.823 | 0.514 |

Logistic Regression was selected for the final cost-sensitive threshold evaluation.

### Cost-sensitive threshold selection

Assumed business costs:

- False Negative: â‚¹1,200
- False Positive: â‚¹300

Selected Logistic Regression threshold: **0.20**

Validation results:

- Precision: 0.429
- Recall: 0.816
- F1-score: 0.562
- Total estimated cost: â‚¹56,400

### Final test evaluation

| Metric | Result |
|---|---:|
| Accuracy | 0.752 |
| Precision | 0.457 |
| Recall | 0.835 |
| F1-score | 0.591 |
| False Negatives | 17 |
| False Positives | 102 |

Final test cost: **â‚¹51,000**.

Baseline comparisons:

- No retention action: â‚¹123,600
- Offer everyone: â‚¹113,100
- Selected model: â‚¹51,000

Estimated savings:

- â‚¹72,600 compared with no action.
- â‚¹62,100 compared with offering everyone.

The final model satisfies the project evaluation thresholds for cost, recall, and F1-score.

### Model interpretation

Important positive churn-associated coefficients included:

- Support calls in the last 90 days.
- Auto-renewal being disabled.
- Recharge recency.
- Failed recharges in the last six months.

These are model associations and should not be interpreted as proof of causation.

## Part C â€“ Segments, Spend Model and Revenue at Risk

### Customer segmentation

K-Means clustering was evaluated for K values from 2 to 8. K=4 was selected for business interpretability.

| Segment | Subscribers | Avg. Tenure | Avg. Viewing Hours/Week | Avg. Recharge (â‚¹) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Budget / Moderate-Risk | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Loyal Standard | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| At-Risk New | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

The At-Risk New segment has the highest churn rate and is an important retention priority.

### Correlation analysis

Five usage-related features were analyzed.

Strong correlations above 0.90 included:

- Viewing hours and HD hours: 0.979
- Viewing hours and sports hours: 0.947
- Viewing hours and channels watched: 0.938
- HD hours and sports hours: 0.927
- HD hours and channels watched: 0.921

These correlations indicate potential multicollinearity.

### Spend prediction

The spend model was trained on 1,886 active subscribers.

| Model | RÂ² | MAE (â‚¹) | RMSE (â‚¹) |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.161 | 24.672 |
| Ridge | 0.993 | 20.117 | 24.628 |
| Lasso | 0.993 | 19.989 | 24.540 |
| Tuned Ridge | 0.993 | 20.157 | 24.668 |
| Tuned Lasso | 0.993 | 20.095 | 24.619 |

Ridge regression showed more stable coefficients across repeated training samples than ordinary linear regression in the stability experiment.

The high RÂ² reflects the generated dataset and should not be assumed to represent real-world performance.

### Revenue at risk

The revenue-at-risk analysis combines churn probabilities and predicted next-cycle recharge amounts.

Top-15 priority results:

- Priority subscribers: 15
- Already churned among top 15: 12
- Estimated revenue risk: **â‚¹11,011.04**

This is a model-based expected recharge value at risk, not confirmed future revenue loss.

## Part D â€“ Support Copilot

### LLM client

Implemented an LLM client using the supplied mock LLM by default, with optional live API configuration.

Features include:

- Retry handling.
- Rate-limit recovery.
- HTTP error handling.
- Token-limit warnings.

The client was tested with HTTP error scenarios and repeated requests. Rate-limit retries were successfully recovered.

### Support ticket classification

Compared weak prompting, zero-shot prompting, and few-shot prompting.

| Approach | Valid Predictions | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 146 | 123 | 84.25% |
| Zero-shot | 146 | 123 | 84.25% |
| Few-shot | 146 | 142 | 97.26% |

Few-shot prompting achieved the best classification accuracy.

### Structured ticket extraction

Pydantic was used to validate extracted ticket information.

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Successful first attempt | 118 |
| Successful after retry | 28 |
| Manual review required | 4 |
| Successfully extracted | 146 |

Extracted ticket information includes subscriber IDs, ticket categories, and refund-related signals.

### RAG policy assistant

Implemented a policy retrieval system using ChromaDB and its embedding functionality.

Configuration:

- Chunk size: 400 characters
- Chunk overlap: 60 characters
- Retrieved chunks: Top 3

Evaluation:

| Metric | Result |
|---|---:|
| Policy questions | 16 |
| Policy chunks | 14 |
| Top-1 source hits | 12/12 |
| Top-3 source hits | 12/12 |
| Expected facts found | 12/12 |
| Correct unanswerable fallbacks | 4/4 |

The chunk-size comparison also evaluated 200-character chunks with 30-character overlap.

### Retention Copilot

The final copilot integrates:

- Subscriber database.
- Churn prediction model.
- Spend prediction model.
- Customer segmentation.
- Policy retrieval.
- Structured retention brief generation.

The final verification showed:

- Maximum churn probability difference: 0.0
- Maximum spend prediction difference: 0.0
- Policy documents indexed: 5
- Policy chunks: 14
- Valid retention briefs: 15/15

High-risk subscriber recommendations included:

- Auto-renew setup call and a 7-day grace extension.
- A 15% loyalty discount on the next three recharges.
- A free add-on pack for two months.

Recommendations are generated using subscriber information and retrieved policy context.

## Limitations and Next Steps

### Limitations

- The project uses generated data rather than actual Tata Play customer records.
- Model performance on generated data may not generalize to real subscribers.
- Churn predictions and revenue-at-risk estimates are not guarantees.
- Correlated features can affect model interpretation.
- The mock LLM provides reproducible testing but does not represent production LLM quality.
- Policy retrieval depends on the supplied policy documents and their coverage.

### Next steps

- Validate models using real, consented subscriber data.
- Monitor model performance and data drift.
- Evaluate retention campaigns using controlled experiments.
- Improve policy coverage and retrieval evaluation.
- Add human review for sensitive or uncertain support recommendations.
- Deploy the copilot with appropriate privacy, security, and access controls.

