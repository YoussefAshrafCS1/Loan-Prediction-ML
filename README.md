# Loan Eligibility Prediction (Machine Learning)

A supervised classification pipeline that predicts whether a loan application will be approved (`Loan_Status = Y/N`) from applicant data. It compares three algorithms at three regularization levels each, showing underfitting, overfitting and a balanced fit side by side, then evaluates the chosen model on a separate held-out test file.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

## Pipeline

1. **Missing values**: mode imputation for categorical columns, median for numeric ones.
2. **Duplicates**: removed from the training set.
3. **Encoding**: binary label encoding, ordinal mapping for `Dependents` (`3+` becomes `3`), one-hot encoding for `Property_Area`.
4. **Feature engineering**: `TotalIncome`, `Income_to_Loan_Ratio`, `EMI_per_Income`.
5. **Exploratory analysis**: target distribution, correlation heatmap, feature distributions (Matplotlib / Seaborn).
6. **Outliers**: IQR clipping on income and loan-amount columns.
7. **Scaling**: `StandardScaler` fitted on training data and reused for the test set and for live predictions.
8. **Training and evaluation**: stratified 80/20 split, then accuracy, precision, recall, F1 and confusion matrix for every model.
9. **Interactive mode**: a command-line prompt that takes a new application and prints *Loan Approved* or *Loan Rejected*.

## Models compared

| Algorithm | Underfitting setting | Overfitting setting | Balanced setting |
|---|---|---|---|
| Logistic Regression | `C=0.001` | `C=100` | `C=1.0`, `class_weight='balanced'` |
| SVM | linear, `C=0.01` | RBF, `C=100, gamma=10` | RBF, `C=1` |
| Decision Tree | `max_depth=2` | `max_depth=100` | `max_depth=15` |

## Results

Reproduced from the current code with scikit-learn 1.9:

| Model | Validation accuracy (61 rows) | Train accuracy |
|---|---|---|
| Logistic Regression (balanced) | 88.5% | 79.8% |
| SVM, RBF `C=1` | 91.8% | 84.8% |
| Decision Tree `max_depth=15` | 90.2% | 99.2% |
| SVM, RBF `gamma=10` (overfit) | 70.5% | 100% |

**Final model:** class-balanced Logistic Regression, the model `main.py` uses for the final evaluation and for live predictions. On the separate held-out file `test_data.csv` (77 rows) it scores **79.2% accuracy and 0.86 F1**.

> The dataset is small (304 training rows), so validation scores vary noticeably between splits. The held-out test score is the more reliable figure.

## Data

| File | Rows | Description |
|---|---|---|
| `train_data.csv` | 304 | Raw training data |
| `test_data.csv` | 77 | Held-out test data |
| `preprocessed_train.csv` | 304 | Training data after preprocessing (written by `main.py`) |

## Run it

```bash
pip install -r requirements.txt
python main.py
```

The script shows the EDA plots, prints each model's metrics, and then opens the interactive prediction prompt.

## Tech stack

Python · pandas · NumPy · scikit-learn (LogisticRegression, SVC, DecisionTreeClassifier, StandardScaler) · Matplotlib · Seaborn
