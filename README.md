# SECOM Semiconductor Wafer Failure Prediction

A machine learning project that uses semiconductor manufacturing sensor measurements to predict whether a wafer is likely to be classified as **Pass** or **Fail**.

The project includes a Jupyter Notebook for data preparation, model development and evaluation, a saved model bundle created with Joblib, and a Streamlit web application for uploading sensor data and viewing predictions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Model Evaluation](#model-evaluation)
- [Streamlit Application](#streamlit-application)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Input CSV Requirements](#input-csv-requirements)
- [Limitations](#limitations)

---

## Project Overview

Semiconductor manufacturing involves many process measurements collected through sensors. Identifying wafers that may fail quality checks can help highlight potentially problematic production records.

This project builds a binary classification pipeline using the SECOM dataset. The trained pipeline is saved and loaded by a Streamlit application, where users can upload a CSV file containing sensor measurements and receive Pass/Fail predictions.

**Technologies used:**

- Python
- Jupyter Notebook
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## Problem Statement

Build a machine learning system that uses semiconductor process and sensor measurements to classify a wafer record into one of two classes:

- **Pass (0):** The record belongs to the Pass class.
- **Fail (1):** The record belongs to the Fail class.

The dataset is highly imbalanced: Pass records substantially outnumber Fail records. Therefore, evaluation should consider failure-class precision and recall, not accuracy alone.

## Dataset

The project uses the SECOM dataset file `uci-secom.csv`.

The dataset used in this project contains:

| Property | Value |
|---|---:|
| Total records | 1,567 |
| Original columns | 592 |
| Time column | 1 |
| Sensor measurement features | 590 |
| Target classes | 2 |

The `Time` column is treated as metadata and is not used as a model feature. The target values are mapped as follows:

| Original target | Encoded target | Meaning |
|---:|---:|---|
| -1 | 0 | Pass |
| 1 | 1 | Fail |

The class distribution is approximately:

| Class | Records | Percentage |
|---|---:|---:|
| Pass | 1,463 | 93.36% |
| Fail | 104 | 6.64% |

The original dataset is not included in this repository by default. Add it locally if you want to reproduce the notebook workflow.

## Machine Learning Workflow

The notebook follows these main stages.

1. **Data loading and inspection**  
   Load the CSV file, inspect its dimensions, examine missing values and understand the target distribution.

2. **Target preparation**  
   Remove the `Time` metadata column from the feature set and map the target labels from `-1` and `1` to `0` and `1`.

3. **Train/test split**  
   Split the data into training and test sets using stratification so that the class proportions are maintained.

4. **Training/validation split**  
   Split the training portion again to create model-training and validation subsets. The test set is kept separate from model selection and threshold selection.

5. **Preprocessing pipeline**  
   The fitted pipeline performs the following operations:
   - Remove columns whose missing-value proportion exceeds 50%.
   - Impute remaining missing values using the median.
   - Remove zero-variance features.
   - Standardize the features.
   - Apply Principal Component Analysis (PCA).

6. **Classification**  
   Use Linear Support Vector Classification (LinearSVC) to predict the class.

7. **Hyperparameter selection**  
   Use GridSearchCV to select PCA dimensionality, the LinearSVC regularization parameter (`C`) and class-weight configuration. Average precision is used as the primary search scoring metric.

8. **Model evaluation**  
   Use nested cross-validation for an estimate of model-selection performance. Select a decision threshold using the validation set by maximizing the F2 score. Evaluate the final model on the held-out test set using that threshold.

### Final selected configuration

The executed notebook selected:

| Parameter | Selected value |
|---|---|
| PCA variance target | 0.95 |
| LinearSVC `C` | 0.01 |
| Class weights | `{0: 1, 1: 5}` |

For the final selected pipeline, the feature counts were:

| Stage | Number of features/components |
|---|---:|
| Original sensor features | 590 |
| After missing-column removal | 566 |
| After variance filtering | 444 |
| PCA components | 158 |

The selected decision threshold is stored in the Joblib model bundle and reused by the Streamlit application.

## Model Evaluation

The final held-out test set contains 314 records, including 21 Fail records.

Using the validation-selected threshold, the test-set results were:

| Metric | Test result |
|---|---:|
| Accuracy | 64.33% |
| Precision (Fail class) | 5.83% |
| Recall (Fail class) | 28.57% |
| F1-score (Fail class) | 9.68% |
| F2-score (Fail class) | 16.04% |
| ROC-AUC | 0.5340 |
| PR-AUC / Average precision | 0.1301 |

Test-set confusion matrix:

| | Predicted Pass | Predicted Fail |
|---|---:|---:|
| Actual Pass | 196 | 97 |
| Actual Fail | 15 | 6 |

### Interpretation

The model demonstrates the complete machine learning and deployment workflow, but its ability to identify Fail records is limited on the held-out test set. In particular, the Fail-class precision is low, meaning many records predicted as Fail are actually Pass records.

The model should therefore be treated as an experimental classification system, not as a validated manufacturing quality-control system. Predictions should not be used as the sole basis for real production decisions.

## Streamlit Application

The Streamlit application provides a browser-based interface for using the saved model.

Its main features are:

- Dark-themed dashboard with project and model information.
- CSV file upload.
- Validation that all required sensor feature columns are present.
- Selection of the required 590 input features in the original training order.
- Prediction using the saved preprocessing and classification pipeline.
- Application of the validation-selected decision threshold.
- Summary cards for total records, predicted Pass and predicted Fail.
- Charts showing the predicted class distribution.
- A detailed prediction table with decision scores.
- Download of the prediction results as a CSV file.

**Important:** The decision score is the LinearSVC decision-function output. It is not a probability of failure.

## Project Structure

A suggested project structure is:

```text
ML PROJECT/
│
├── env/                              # Python virtual environment
│
├── model_artifacts/
│   └── secom_model.joblib            # Saved model bundle
│
├── app.py                            # Streamlit application
├── requirements.txt                  # Python dependencies
├── README.md                          # Project documentation
│
├── uci-secom.csv                     # Dataset (if stored locally)
└── SECOM_Leakage_Safe_Evaluation.ipynb # Model development notebook
```

Your actual notebook filename may differ. Keep the notebook and dataset paths consistent with your local setup.

## Installation and Setup

### 1. Clone or download the project

Open a terminal in the project directory.

### 2. Create and activate a virtual environment

If you already have the `env` virtual environment, activate it.

**Windows PowerShell:**

```powershell
.\env\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

If you need to create the dependency file, install the packages used by the application and notebook, then save the environment:

```powershell
pip install streamlit pandas numpy scikit-learn joblib matplotlib
pip freeze > requirements.txt
```

### 4. Check the model file

Make sure the saved model bundle exists at:

```text
model_artifacts/secom_model.joblib
```

The Streamlit application loads this file relative to the location of `app.py`.

## Running the Application

With the virtual environment activated, run:

```powershell
streamlit run app.py
```

Streamlit will provide a local address, usually:

```text
http://localhost:8501
```

Open that address in a browser.

To stop the application, return to the terminal and press `Ctrl + C`.

## Input CSV Requirements

The uploaded CSV must contain all 590 sensor feature columns used during model training, with the same column names.

- Each row represents one wafer record.
- The application selects the required columns in the saved training order.
- Extra columns, such as `Time` or an existing `Pass/Fail` target column, are ignored by the prediction pipeline.
- Missing sensor values can be handled by the saved median-imputation step.
- The application reports an error if any required sensor feature column is absent.

The uploaded data should use the same feature definitions and measurement conventions as the training dataset. A CSV with matching column names but different measurement meanings or units may produce invalid predictions.

## Limitations

- The dataset is highly imbalanced, with relatively few Fail records.
- The held-out test results show low precision and limited recall for the Fail class.
- LinearSVC decision scores are not calibrated probabilities.
- The model has been evaluated on the available dataset, but it has not been validated for real-world manufacturing deployment.
- Prediction quality depends on the uploaded data matching the training feature definitions and measurement conventions.

## Future Improvements

Possible future work includes:

- Evaluating the model on additional labelled semiconductor production data.
- Improving feature engineering using manufacturing-process knowledge.
- Investigating methods to improve minority-class detection.
- Calibrating model outputs if probability estimates are required.
- Adding monitoring and validation for incoming production data.
- Conducting further evaluation before any real manufacturing use.

---

## Author

**Project:** SECOM Semiconductor Wafer Failure Prediction  
**Domain:** Machine Learning  
**Application:** Streamlit  
**Classifier:** PCA + LinearSVC

## Team Members

This project was developed collaboratively by:

- Member 1 – GitHub: @Advait199
- Member 2 – GitHub: @ayushvardhan25
- Member 3 – GitHub: @futureankit555-coder
- Member 4 – GitHub: @pandeyashutosh1910-droid
- Member 5 – GitHub: @divyansh-glitched
