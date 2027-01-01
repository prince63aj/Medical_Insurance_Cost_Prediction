# Medical Insurance Cost Prediction Using Machine Learning

## Project Overview

Medical insurance charges vary from person to person depending on factors such as age, BMI, smoking habits, gender, number of children and residential region.

The aim of this project is to analyse these factors and develop a Machine Learning model that predicts an individual's medical insurance expenses using regression algorithms.

This project uses Python for data analysis, visualization, data preprocessing and model development.

## Objectives

- Understand the factors that influence medical insurance charges.
- Perform Exploratory Data Analysis (EDA) to identify patterns and relationships.
- Clean and preprocess the dataset.
- Apply feature engineering and fold-safe preprocessing.
- Build and compare different regression models.
- Improve model performance using hyperparameter tuning.
- Evaluate average performance and fold-to-fold variation.
- Inspect held-out residuals and subgroup error patterns.
- Try an interactive insurance cost estimate with a Streamlit app.

## Dataset Information

**Dataset Name:** Medical Cost Personal Dataset

**Source:** Kaggle

**Dataset Link:** https://www.kaggle.com/datasets/mirichoi0218/insurance

**Dataset Details:**
- Total Records: 1,338
- Total Columns: 7
- File Format: CSV
- Target Variable: `charges`
- One duplicate row is removed before modeling (1,337 rows remain).

### Dataset Attributes

| Column | Description |
|---|---|
| age | Age of the individual |
| sex | Gender of the individual |
| bmi | Body Mass Index |
| children | Number of dependents |
| smoker | Smoking status (yes/no) |
| region | Residential region |
| charges | Individual medical insurance expenses |

## Technologies and Libraries Used

- Python
- Pandas – Data manipulation and analysis
- NumPy – Numerical operations
- Matplotlib – Data visualization
- Seaborn – Statistical visualization
- Scikit-learn – Machine Learning and model evaluation

## Project Workflow

### 1. Data Understanding
- Loading the dataset.
- Understanding dataset structure and attributes.
- Checking data types and statistical summaries.

### 2. Exploratory Data Analysis (EDA)
- Distribution of medical insurance charges.
- Age and insurance charges relationship.
- BMI and insurance charges relationship.
- Impact of smoking habits on insurance expenses.
- Comparison of charges across different regions and demographic groups.
- Correlation analysis.

### 3. Data Cleaning and Preprocessing
- Handling missing values.
- Removing duplicate records.
- Checking inconsistent records.
- Detecting and inspecting outliers; valid BMI observations are retained.
- Encoding categorical variables.
- Feature scaling.

### 4. Feature Engineering
- Creating age groups.
- Creating BMI categories.
- Creating smoking-related interaction features.
- Exploring relationships between smoking, BMI and age.

### 5. Machine Learning Models

The notebook compares a mean-prediction baseline with these regression approaches:

1. Linear Regression
2. Ridge Regression on original charges
3. Ridge Regression on log-transformed charges
4. Random Forest Regressor
5. Gradient Boosting Regressor
6. RBF Support Vector Regressor

Scaling and one-hot encoding are fitted inside each model pipeline. The comparison reports mean and standard deviation across five shuffled cross-validation folds.

### 6. Hyperparameter Tuning

GridSearchCV with the same five shuffled folds (seed `42`) is used to tune the selected models and improve their performance.

Linear Regression is evaluated without hyperparameter tuning; a mean-prediction DummyRegressor is the baseline.

### 7. Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- 95% bootstrap intervals for held-out MAE, RMSE and R²
- A 90% split-conformal prediction interval for individual estimates
- A training-only learning curve for the selected model

Model performance is compared before and after hyperparameter tuning.

### 8. Final Model Analysis

- Testing the selected model on the untouched test dataset.
- Estimating uncertainty in held-out metrics with bootstrap resampling.
- Comparing actual and predicted insurance charges.
- Analysing residuals and held-out errors across demographic groups.
- Identifying important features using permutation importance.
- Saving and reloading the fitted pipeline with Joblib.
- Documenting findings, limitations and conclusions.

## Project Structure

```text
Medical-Insurance-Cost-Prediction/
│
├── Analysis.ipynb
│
├── app.py
│
├── train_model.py
│
├── insurance.csv
│
├── requirements.txt
│
├── .gitignore
│
├── tests/
│   └── test_app.py
│
└── README.md
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/prince63aj/Medical_Insurance_Cost_Prediction
```

### Step 2: Navigate to the Project Folder

```bash
cd Medical_Insurance_Cost_Prediction
```

### Step 3: Create an Environment and Install Dependencies

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use Python 3.13. The dependency versions are pinned in `requirements.txt`. In VS Code, select the `.venv` Python environment as the notebook kernel.

### Step 4: Open and Run the Notebook

Open the project folder in Visual Studio Code, then open `Analysis.ipynb`.

Run all cells in order. Keep `insurance.csv` in the same folder as the notebook.

Alternatively, start Jupyter from the project folder:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook Analysis.ipynb
```

The notebook saves the trained model and its calibrated prediction-interval settings in `insurance_cost_model.joblib` in the project folder. This generated file is ignored by Git.

### Run the prediction app

Start the app from the project folder. If the generated model bundle is missing, the app trains the selected RBF SVR from `insurance.csv` on first launch, calibrates its prediction interval, and saves the bundle locally. Later launches reuse that file.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To build or refresh the model bundle without launching the app:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

The app accepts ages 18-64, BMI values from 10-70, and 0-5 children. It warns when BMI is outside the range observed in the model-training split, since predictions beyond that range are extrapolations. BMI outliers are retained rather than globally capped before splitting. The app displays a 90% split-conformal prediction interval calibrated from a held-out part of the training data. This targets marginal coverage on similar data and is not a guarantee for an individual or an insurance quote.

### Example prediction

With the model bundle produced by the current seeded notebook run:

| Input | Value |
|---|---|
| Age | 35 |
| Sex | Female |
| BMI | 26.0 |
| Children | 1 |
| Smoking status | No |
| Region | Northeast |

The app estimates charges of **$6,393.74** and displays a 90% prediction interval of **$0.00-$13,092.04**. Results may vary with dependency versions or if the model is retrained.

### Run app tests

The tests cover app input feature generation and a trained preprocessing/model pipeline save-and-load round trip.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Reproducibility

- Train/test split seed: `42` (20% held out).
- Calibration split: 20% of the remaining training data; the final test set is not used to calibrate intervals.
- Individual prediction intervals: 90% split-conformal coverage target using absolute calibration residuals.
- Cross-validation: five shuffled folds with seed `42`.
- Test-metric bootstrap: 1,000 resamples with seed `42`.
- Learning-curve sample shuffle: seed `42`.
- Random Forest, Gradient Boosting, and permutation-importance seeds: `42`.
- Results may still vary across Python versions, operating systems, or numerical library implementations.

## Key Findings

The analysis explores the influence of different demographic and lifestyle factors on medical insurance expenses.

For the current seeded split, the 90% individual prediction interval covered 91.8% of held-out test cases with a mean width of about $12,524. This is an empirical result for this dataset and split, not an individual guarantee.

Some important patterns investigated include:

- Smoking status has a strong relationship with insurance charges.
- Insurance expenses generally increase with age.
- BMI can influence insurance costs, particularly among smokers.
- Regional and gender-based differences are also examined.

## Limitations

- The dataset contains only 1,338 records.
- The available attributes are limited to the information provided in the dataset.
- The model cannot account for every individual medical condition or insurance policy detail.
- Predictions are estimates and may differ from actual insurance premiums.

## Conclusion

This project demonstrates how Machine Learning regression algorithms can be used in Healthcare Analytics to estimate medical insurance expenses.

Through Exploratory Data Analysis, preprocessing, feature engineering and model evaluation, the project identifies important factors associated with insurance charges and compares different regression algorithms.

The project also provides practical experience in applying Python and Machine Learning techniques to a real-world prediction problem.

---

**Project Domain:** Healthcare Analytics

**Project Type:** Machine Learning – Regression

**Programming Language:** Python

**Development Environment:** Visual Studio Code
