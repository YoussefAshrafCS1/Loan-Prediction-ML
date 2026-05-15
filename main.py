# importations
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, f1_score, \
recall_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# reading the dataset
df = pd.read_csv('train_data.csv')

print(f"Original shape: {df.shape}")  # Initial shape of the dataset


# ============================================================
# STEP 1 to 6: PREPROCESSING FUNCTION
# ============================================================
def preprocess_data(df, is_train=True, scaler=None):
    # STEP 1: Handle Missing Values
    df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
    df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
    df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median())
    df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].median())
    df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

    if is_train:
        print(f"\nStep 1 - Missing values after imputation:\n{df.isnull().sum().sum()} total missing")

    # STEP 2: Remove Duplicates
    if is_train:
        before = len(df)
        df = df.drop_duplicates()
        after = len(df)
        print(f"\nStep 2 - Duplicates removed: {before - after} | Shape now: {df.shape}")

    # STEP 3: Convert Categorical → Numerical
    # Binary label encoding
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
    df['Married'] = df['Married'].map({'Yes': 1, 'No': 0})
    df['Education'] = df['Education'].map({'Graduate': 1, 'Not Graduate': 0})
    df['Self_Employed'] = df['Self_Employed'].map({'Yes': 1, 'No': 0})

    # Ordinal mapping
    df['Dependents'] = df['Dependents'].astype(str).str.replace('+', '', regex=False).astype(int) #Converts 3+ values to 3

    # One-Hot Encoding for Property_Area
    df = pd.get_dummies(df, columns=['Property_Area'], drop_first=False)
    for col in ['Property_Area_Rural', 'Property_Area_Semiurban', 'Property_Area_Urban']:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # Target
    if 'Loan_Status' in df.columns:
        df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

    if is_train:
        print(f"\nStep 3 - Categorical conversion done | Shape now: {df.shape}")

    # STEP 4: Clean Data & Feature Engineering
    if 'Loan_ID' in df.columns:
        df = df.drop(columns=['Loan_ID'])

    # Feature Engineering
    df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['Income_to_Loan_Ratio'] = df['TotalIncome'] / df['LoanAmount']
    df['EMI_per_Income'] = (df['LoanAmount'] / df['Loan_Amount_Term']) / df['TotalIncome']

    if is_train:
        print(f"\nStep 4 - Data cleaned & features engineered | Shape now: {df.shape}")
        print(f"Features: {list(df.columns)}")

    # Features to scale
    cols_to_scale = [
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
        'Loan_Amount_Term', 'Credit_History',
        'TotalIncome', 'Income_to_Loan_Ratio', 'EMI_per_Income'
    ]

    if is_train:
        # ============================================================
        #  EDA->VISUALIZATIONS (before outlier clipping)
        # ============================================================

        # 1. Target Distribution
        plt.figure(figsize=(6, 4))
        sns.countplot(x='Loan_Status', data=df)
        plt.title("Target Distribution (Loan_Status)")
        plt.show()

        # 2. Correlation Heatmap
        plt.figure(figsize=(10, 6))
        sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
        plt.title("Correlation Heatmap")
        plt.show()

        # 3. Key Numerical Feature Distributions
        key_cols = ['ApplicantIncome', 'LoanAmount', 'Credit_History', 'TotalIncome']
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
        for i, col in enumerate(key_cols):
            sns.histplot(df[col], kde=True, ax=axes[i])
            axes[i].set_title(f"Distribution of {col}")
        plt.tight_layout()
        plt.show()

    # STEP 5 (Applied before final scaling): Handle Outliers (IQR Clipping)
    outlier_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']
    for col in outlier_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

    if is_train:
        print(f"\nStep 5 - Outliers clipped using IQR method on: {outlier_cols}")

    # STEP 6: Feature Scaling
    if is_train:
        scaler = StandardScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
        print(f"\nStep 6 - Feature scaling applied to {len(cols_to_scale)} numerical columns")
        return df, scaler
    else:
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])
        return df


# ============================================================
# EXECUTION
# ============================================================

# Read datasets
train_df = pd.read_csv('train_data.csv')
test_df = pd.read_csv('test_data.csv')

# Preprocess
train_processed, shared_scaler = preprocess_data(train_df, is_train=True)
test_processed = preprocess_data(test_df, is_train=False, scaler=shared_scaler)

# Prepare X and y
X = train_processed.drop(columns=['Loan_Status'])
y = train_processed['Loan_Status']

# STEP 7: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Prepare final test set from test_data.csv
X_test_final = test_processed.drop(columns=['Loan_Status'])
y_test_final = test_processed['Loan_Status']

print(f"\nStep 7 - Data split:")
print(f"  X_train: {X_train.shape} | y_train: {y_train.shape}")
print(f"  X_test:  {X_test.shape}  | y_test:  {y_test.shape}")

# Save preprocessed data
train_processed.to_csv('preprocessed_train.csv', index=False)
print(f"\nPreprocessed data saved to 'preprocessed_train.csv'")
print(f"Final feature columns: {list(X.columns)}")

# ============================================================
# MODEL TRAINING & EVALUATION
# ============================================================

# =========================== MODEL 1: Logistic Regression ===========================
# Varying C (Regularization) and solver to handle different complexity levels

print('\n')
print(f"=========================== MODEL: First Logistic Regression (Underfitting) ===========================")
# Hyperparameters: C=0.001 (Very strong regularization), solver='liblinear'
# This model is likely too constrained to capture all patterns
lr_model_1 = LogisticRegression(C=0.001, solver='liblinear', max_iter=1000)
lr_model_1.fit(X_train, y_train)
y_pred_lr1 = lr_model_1.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_lr1):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr1) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_lr1):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_lr1):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_lr1))
print(f"Training Set Accuracy : {lr_model_1.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {lr_model_1.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)

print('\n')
print(f"=========================== MODEL: Second Logistic Regression (Overfitting) ===========================")
# Hyperparameters: C=100 (Almost no regularization), solver='lbfgs'
# This model follows the training data very closely
lr_model_2 = LogisticRegression(C=100, solver='lbfgs', max_iter=1000)
lr_model_2.fit(X_train, y_train)
y_pred_lr2 = lr_model_2.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_lr2):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr2) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_lr2):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_lr2):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_lr2))
print(f"Training Set Accuracy : {lr_model_2.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {lr_model_2.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)

print('\n')
print(f"=========================== MODEL: Third Logistic Regression (Sweet Spot) ===========================")
# Hyperparameters: C=1.0 (Balanced regularization), solver='lbfgs'
lr_model_3 = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, class_weight='balanced')
lr_model_3.fit(X_train, y_train)
y_pred_lr3 = lr_model_3.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_lr3):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr3) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_lr3):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_lr3):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_lr3))
print(f"Training Set Accuracy : {lr_model_3.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {lr_model_3.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)

# =========================== MODEL 2: SVM (Support Vector Machine) ===========================
# Varying C and Kernel type to find the optimal decision boundary

print('\n')
print(f"=========================== MODEL: First SVM (Underfitting) ===========================")
# Hyperparameters: kernel='linear', C=0.01 (Very small C)
# Simple linear boundary that might miss complex relationships
svm_model_1 = SVC(kernel='linear', C=0.01, random_state=0)
svm_model_1.fit(X_train, y_train)
y_pred_svm1 = svm_model_1.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_svm1):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_svm1) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_svm1):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_svm1):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_svm1))
print(f"Training Set Accuracy : {svm_model_1.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {svm_model_1.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)

print('\n')
print(f"=========================== MODEL: Second SVM (Overfitting) ===========================")
# Hyperparameters: kernel='rbf', C=100, gamma=10 (High gamma forces model to fit every point)
svm_model_2 = SVC(kernel='rbf', C=100, gamma=10, random_state=0)
svm_model_2.fit(X_train, y_train)
y_pred_svm2 = svm_model_2.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_svm2):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_svm2) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_svm2):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_svm2):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_svm2))
print(f"Training Set Accuracy : {svm_model_2.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {svm_model_2.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)

print('\n')
print(f"=========================== MODEL: Third SVM (Sweet Spot) ===========================")
# Hyperparameters: kernel='rbf', C=1.0 (Standard balanced SVM)
svm_model_3 = SVC(kernel='rbf', C=1, random_state=0)
svm_model_3.fit(X_train, y_train)
y_pred_svm3 = svm_model_3.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_svm3):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_svm3) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_svm3):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_svm3):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_svm3))
print(f"Training Set Accuracy : {svm_model_3.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {svm_model_3.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)

# =========================== MODEL 3: Decision Tree ===========================
# Varying max_depth and criterion (Gini vs Entropy)

print('\n')
print(f"=========================== MODEL: First Decision Tree (Underfitting) ===========================")
# Hyperparameters: max_depth=2, criterion='gini'
# Tree is too shallow to learn the data properly
dt_model_1 = DecisionTreeClassifier(max_depth=2, criterion='gini', random_state=42)
dt_model_1.fit(X_train, y_train)
y_pred_dt1 = dt_model_1.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_dt1):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt1) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_dt1):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_dt1):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_dt1))
print(f"Training Set Accuracy : {dt_model_1.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {dt_model_1.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)

print('\n')
print(f"=========================== MODEL: Second Decision Tree (Overfitting) ===========================")
# Hyperparameters: max_depth=100 (Unrestricted depth), criterion='entropy'
# Tree grows too deep and memorizes noise in the training set
dt_model_2 = DecisionTreeClassifier(max_depth=100, criterion='entropy', random_state=42)
dt_model_2.fit(X_train, y_train)
y_pred_dt2 = dt_model_2.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_dt2):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt2) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_dt2):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_dt2):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_dt2))
print(f"Training Set Accuracy : {dt_model_2.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {dt_model_2.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)

print('\n')
print(f"=========================== MODEL: Third Decision Tree (Sweet Spot) ===========================")
# Hyperparameters: max_depth=15, criterion='gini'
# Optimal depth for generalization
dt_model_3 = DecisionTreeClassifier(max_depth=15, criterion='gini', random_state=42)
dt_model_3.fit(X_train, y_train)
y_pred_dt3 = dt_model_3.predict(X_test)

print(f"Precision : {precision_score(y_test, y_pred_dt3):0.4f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt3) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred_dt3):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_dt3):.4f}")
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_dt3))
print(f"Training Set Accuracy : {dt_model_3.score(X_train, y_train) * 100:.2f}%")
print(f"Test Set Accuracy : {dt_model_3.score(X_test, y_test) * 100:.2f}%")
print("=" * 60)



# ============================================================
# FINAL EVALUATION ON EXTERNAL TEST SET (test_data.csv)
# ============================================================
# Evaluating our best performing model on the unseen test_data.csv file

print('\n')
print(f"=========================== FINAL PROJECT EVALUATION (test_data.csv) ===========================")
# Choosing lr_model_3 as our best performing model
final_pred = lr_model_3.predict(X_test_final)

print(f"Final Accuracy on External Test: {accuracy_score(y_test_final, final_pred) * 100:.2f}%")
print(f"Final F1-Score on External Test: {f1_score(y_test_final, final_pred):.4f}")
print("=== Final Confusion Matrix ===")
print(confusion_matrix(y_test_final, final_pred))
print("="*80)


# ============================================================
# PREDICTION MODE: User Input → Prediction
# ============================================================

def predict_new(model, scaler):
    print("\n" + "="*60)
    print("ENTER LOAN APPLICATION DETAILS")
    print("="*60)

    while True:
        data = {}

        data['Gender'] = input("Gender (Male/Female): ").strip().title()
        data['Married'] = input("Married (Yes/No): ").strip().title()
        data['Dependents'] = input("Dependents (0/1/2/3+): ").strip()
        data['Education'] = input("Education (Graduate/Not Graduate): ").strip()
        data['Self_Employed'] = input("Self_Employed (Yes/No): ").strip().title()
        data['ApplicantIncome'] = float(input("ApplicantIncome: ").strip())
        data['CoapplicantIncome'] = float(input("Co-applicantIncome: ").strip())
        data['LoanAmount'] = float(input("LoanAmount: ").strip())
        data['Loan_Amount_Term'] = float(input("Loan_Amount_Term: ").strip())
        data['Credit_History'] = float(input("Credit_History (0/1): ").strip())
        data['Property_Area'] = input("Property_Area (Urban/Semiurban/Rural): ").strip().title()
        data['Loan_Status'] = 'Y'

        input_df = pd.DataFrame([data])
        processed = preprocess_data(input_df, is_train=False, scaler=scaler)

        if 'Loan_Status' in processed.columns:
            processed = processed.drop(columns=['Loan_Status'])
        processed = processed.reindex(columns=X.columns, fill_value=0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = model.predict(processed)[0]

        result = "Y" if pred == 1 else "N"
        label = "Loan Approved" if pred == 1 else "Loan Rejected"

        print("\n" + "="*60)
        print(f"PREDICTION: {label} ({result})")
        print("="*60)

        again = input("\nPredict another? (yes/no): ").strip().lower()
        if again != 'yes':
            print("Exiting prediction mode.")
            break


# Run prediction with best model
predict_new(lr_model_3, shared_scaler)