# Loan Approval Prediction (Logistic Regression) — Mini Project

## 📌 Project Description
A mini project to predict **loan approval status** using a **Logistic Regression** classifier.  
The goal is to build a simple, interpretable baseline that takes applicant details (income, loan amount, credit history, etc.) and predicts whether a loan application is likely to be **approved** or **not approved**.

---

## 📊 Dataset Details
Typical columns (as seen in common loan datasets):
- **Loan_ID** *(identifier; dropped from modeling)*
- **Gender**, **Married**, **Dependents**
- **Education**, **Self_Employed**
- **ApplicantIncome**, **CoapplicantIncome**
- **LoanAmount**, **Loan_Amount_Term**
- **Credit_History** *(important predictor)*
- **Property_Area**
- **Loan_Status** *(target: Y/N → 1/0)*

---

## 🛠️ Activities Performed
1. **Data Reading & Cleaning**
   - Loaded CSV to Pandas
   - Handled missing values (numerical: median/imputer; categorical: most-frequent)
   - Removed/ignored identifiers (e.g., `Loan_ID`)

2. **Feature Engineering & Encoding**
   - One-hot encoding for categorical features
   - Optional binning/transform for skewed variables (e.g., `LoanAmount`)
   - Feature scaling (StandardScaler) for numeric columns

3. **Train/Test Split & Baseline**
   - Stratified split (e.g., 80/20) to preserve class balance
   - Baseline majority-class check for reference

4. **Modeling: Logistic Regression**
   - Pipeline: `ColumnTransformer` + `StandardScaler` + `LogisticRegression`
   - Hyperparameters tuned via `GridSearchCV`/`StratifiedKFold` (optional)

5. **Evaluation**
   - Metrics: **Accuracy**, **Precision**, **Recall**, **F1**, **ROC-AUC**
   - Confusion matrix & ROC curve
   - Feature importance via coefficients (after scaling)

6. **Prediction & Inference**
   - Batch predictions on test set
   - Example: single-applicant prediction with a JSON/dict input

