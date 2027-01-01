# Medical Insurance Cost Prediction Using Machine Learning

## Hosted React preview

[Deploy ChargeScope to Render](https://render.com/deploy?repo=https://github.com/prince63aj/Medical_Insurance_Cost_Prediction)

The Blueprint builds React and the FastAPI model service in one container using `Dockerfile.react`. Review the free web service plan before confirming. Once the health check passes, open the service HTTPS URL. Use **viewer** as the username and the generated **DASHBOARD_PASSWORD** from the service environment as the password. Keep both that password and the separate **INSURANCE_API_KEY** private.

Use synthetic inputs for this preview. The browser login is shared. Close the private browser session to clear browser credentials. The API key protects monitoring and history. History is disabled by default. The service does not provision a database. The image trains from the original CSV during the build. Local model promotions do not change the hosted model. Deploy updates manually after reviewing changes. The readiness endpoint is `/health/ready`.

## ChargeScope for Windows

![ChargeScope React estimator](docs/react-desktop.png)

[Phone preview](docs/react-mobile.png)

Double-click **Start ChargeScope.cmd** in a configured workspace. The launcher starts FastAPI on 127.0.0.1 port 8100 and opens the React interface in your default browser. No Streamlit installation or account is needed for this interface. Leave the terminal open while using the dashboard. Press Ctrl+C to stop the service.

### First-time setup after cloning

Use Python 3.13 and Node.js 22.12 or later. From the repository root in PowerShell, run these commands once.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
Push-Location frontend
npm.cmd ci
npm.cmd run build
Pop-Location
.\.venv\Scripts\python.exe serve_ui.py --open
```

The launcher trains a missing local model on first use. Rebuild with `npm.cmd run build` inside `frontend` after editing the React code. Use `serve_ui.py` without `--open` to print a one-time sign-in link. Keep that link private. If the browser session expires, restart the launcher. The browser session can request estimates, explanations, PDF reports and aggregated analytics. Prediction history and monitoring require the separate API key. Automatic estimates, including the default example and comparisons, count toward monitoring and any enabled history. Keep this launcher local.

**Estimator** updates after editing a profile. **Compare** lets you change a second profile independently. **Insights** groups observed charges by region, smoking status and age, BMI or children. **Models** shows the saved validation results. The Streamlit interface remains available separately with its own dependencies.

To repeat the optional browser checks with Microsoft Edge installed, install Playwright in the virtual environment and run `.\.venv\Scripts\python.exe tests/browser_ui.py` with port 8100 free and history disabled.

## Project Overview

Medical insurance charges vary from person to person depending on factors such as age, BMI, smoking habits, gender, number of children and residential region.

The aim of this project is to analyse these factors and develop a Machine Learning model that predicts an individual's medical insurance expenses using regression algorithms.

This project uses Python for data analysis, visualization, data preprocessing and model development.

## Local prediction API

Use Python 3.13 from the project root. Train once if the local model is missing or outdated. The service loads the saved model at startup and fails startup if its probe prediction fails. Restart after retraining.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
.\.venv\Scripts\python.exe train_model.py
$env:INSURANCE_API_KEY = .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
# Open a child PowerShell for the client before launching the server.
Start-Process powershell.exe
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --no-access-log
```

The child PowerShell inherits the generated key. Run this request there. For Swagger at http://127.0.0.1:8000/docs, use **Authorize** with the same key. The health and documentation endpoints remain public. Missing or incorrect keys return HTTP 401 for prediction requests. Startup requires at least 32 visible ASCII characters without spaces. To rotate the key, stop the service, regenerate the variable and restart both processes. Keep keys out of URLs, source control and logs.

```powershell
$profile = @{age=35; sex="female"; bmi=26.0; children=1; smoker="no"; region="northeast"}
Invoke-RestMethod -Method Post -Headers @{"X-API-Key"=$env:INSURANCE_API_KEY} -Uri http://127.0.0.1:8000/v1/predict -ContentType application/json -Body ($profile | ConvertTo-Json)
```

The response includes estimated charges, lower and upper bounds in USD, the marginal coverage target and a BMI extrapolation flag. The example returns about $6,390.30 with the current seeded model. Invalid or extra fields return HTTP 422. Send profiles only in the JSON body. The API does not save profiles. This shared key only protects the API prediction endpoint. The standalone Streamlit dashboard loads the model directly. Keep both services on localhost and use synthetic inputs. The Docker image currently runs only the dashboard.

- GET `/health/live` checks the process.
- GET `/health/ready` runs a synthetic prediction and returns HTTP 503 on failure.

Install the full `requirements.txt` for test dependencies. Run `python -m unittest discover -s tests` to check both interfaces.

### Offline retraining and rollback

Use `train_model.py` for initial setup. Subsequent runs of that script and the notebook export overwrite the local model directly. Use the commands below for controlled updates. Run one writer at a time and keep the original `insurance.csv` unchanged so its seeded 268-row test set stays fixed.

```powershell
# Rehearse on the original data without replacing the active model.
.\.venv\Scripts\python.exe retrain.py train

# When new labeled records are available, run the full candidate workflow.
.\.venv\Scripts\python.exe retrain.py train --extra E:\data\additional.csv --validation E:\data\fresh.csv
```

The command automates training, tuning, calibration and comparison. It prints JSON and writes a candidate and report under `model_runs/<run_id>/`. Both optional CSVs use the original columns including actual charges. The additional CSV should contain all approved extra training records across updates. Each run starts from the original development data. Use a separate, previously unseen validation cohort. The script checks exact normalized row overlap within this run. It cannot detect repeated individuals or reuse of data across earlier runs. Do not use predicted charges as labels.

The initial promotion policy requires at least 100 distinct fresh validation rows and a reduction of at least 1% in validation RMSE. On both sets MAE and RMSE must not increase, observed interval coverage must reach 90%, and the interval radius must not increase. These project defaults do not establish statistical significance. Review the report and subgroup performance before promotion. A completed training command can return `eligible: false`. No scheduled job or automatic switch is enabled.

```powershell
$runId = Read-Host "Reviewed run ID"
.\.venv\Scripts\python.exe retrain.py promote $runId
# Only if you need to restore the model replaced by this run
.\.venv\Scripts\python.exe retrain.py rollback $runId
```

Promotion checks the current and replacement file fingerprints, backs up the existing bundle and atomically replaces the local file. Rollback checks both fingerprints again. Only use trusted local artifacts and protect the run directory from edits. Restart the API after either operation and check readiness and the model version. Docker images are separate and train their own model at build time. The Streamlit comparison charts and SHAP reference sample continue to use the original dataset.

### Monitor the prediction API

From the authenticated PowerShell client, read the current process metrics.

```powershell
$metrics = Invoke-RestMethod -Headers @{"X-API-Key"=$env:INSURANCE_API_KEY} -Uri http://127.0.0.1:8000/v1/monitoring
$metrics | Select-Object requests, statuses, mean_latency_ms, drift_status, pending_successes
$metrics.windows | Select-Object -Last 1 | ConvertTo-Json -Depth 6
```

All POST requests to /v1/predict count toward HTTP status totals and mean server latency. Only successful predictions enter drift monitoring. The API retains aggregate counts in memory for the last ten completed batches of 100 successful predictions. Each worker starts fresh on restart. The dashboard bypasses this endpoint. No database is required.

The saved model includes training-set counts for the six inputs and model estimates. Age and BMI use the same groups as feature engineering. Estimated charges use USD cutoffs of 5,000, 10,000, 20,000 and 40,000. Each completed batch reports total variation distance for each distribution, calculated as half the sum of absolute differences in bin proportions. Zero means identical proportions and one means no overlap.

The initial alert threshold of 0.15 is a heuristic. Review repeated alerts against traffic mix and data quality before acting. Small batches can trigger alerts by chance. Alerts appear in the response only. They cannot establish accuracy loss without observed charges. A status of `warming_up` means the first batch is incomplete. For `missing_reference`, rebuild the bundle with `train_model.py` and restart the API.

### Optional prediction history

History is disabled by default. Every successful API prediction includes `model_version`, the SHA-256 fingerprint of the exact saved model bundle loaded on startup. This identifies the artifact, excluding the serving code. With history disabled, `prediction_id` is null.

To enable local SQLite history, set this variable in the server shell before starting Uvicorn from the repository root.

```powershell
$env:INSURANCE_DATABASE_URL = "sqlite:///predictions.db"
```

For PostgreSQL, set the same variable to a connection URL of the form `postgresql+psycopg://user:password@host:5432/database`. Supply credentials through your environment. The database must already exist and the account needs permission to create the table and index on first use. Install the updated API requirements before restarting.

Save the response and fetch a record from the authenticated client shell.

```powershell
$headers = @{"X-API-Key"=$env:INSURANCE_API_KEY}
$result = Invoke-RestMethod -Method Post -Headers $headers -Uri http://127.0.0.1:8000/v1/predict -ContentType application/json -Body ($profile | ConvertTo-Json)
Invoke-RestMethod -Headers $headers -Uri "http://127.0.0.1:8000/v1/predictions/$($result.prediction_id)"
```

Only API predictions are recorded. The table stores a random UUID, UTC timestamp, model fingerprint and estimate rounded to cents. It excludes input profiles and keys. Anyone with the shared key and ID can read that record. Records persist until removed by the database operator. Unsetting the variable and restarting stops future writes and lookups without deleting existing records.

A database initialization failure stops startup. Readiness checks table access. Database read or write errors return HTTP 503. Unknown IDs or disabled history return HTTP 404 on authenticated lookups. Local tests use a temporary SQLite file and CI repeats the history test against an isolated PostgreSQL service.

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

The notebook and app share the same BMI categories. Values of 18.5, 25 and 30 begin the Normal, Overweight and Obese categories, respectively. If you trained a model before this change, run the training command above once to refresh the saved model.

The app accepts ages 18-64, BMI values from 10-70, and 0-5 children. It warns when BMI is outside the range observed in the model-training split, since predictions beyond that range are extrapolations. BMI outliers are retained rather than globally capped before splitting. The app displays a 90% split-conformal prediction interval calibrated from a held-out part of the training data. This targets marginal coverage on similar data and is not a guarantee for an individual or an insurance quote.

### ChargeScope dashboard

![ChargeScope desktop estimate](docs/dashboard.png)

[Mobile layout](docs/mobile.png)

- **Estimate** shows the prediction interval and each input's dollar contribution. Edit the fields in Your profile to update the estimate.
- **Compare** holds an independent alternative. Copy the current profile before changing one field to isolate its effect on the estimate.
- **Explore data** filters observed charges by region and plots them against age, BMI or number of children.
- **Models** shows the saved fold scores in `benchmark.csv`. Refresh them after changing the data or model grids with `python benchmark.py`.

### How explanations work

`explain.py` calculates interventional SHAP directly. It averages model outputs over a seeded sample of 32 original training rows for all 64 subsets of the six inputs. Each combination rebuilds age groups, BMI categories and smoking interactions. The reference prediction plus the six Shapley values equals the displayed estimate before rounding. The reference sample affects the values and mixing fields can produce unusual profiles. These contributions do not measure causal effects.

### Additional model comparison

`benchmark.py` uses the same preprocessing pipeline and 855 training rows as the standalone trainer. Three inner folds tune each candidate by mean squared error. Five shared outer folds estimate performance. The calibration and test sets are excluded. These figures are fold averages and differ from the notebook's single test split.

| Model | MAE (USD) | RMSE (USD) | R? |
|---|---:|---:|---:|
| SVR | 2,020 | 4,470 | 0.851 |
| CatBoost | 2,489 | 4,521 | 0.847 |
| XGBoost | 2,548 | 4,566 | 0.844 |
| LightGBM | 2,546 | 4,570 | 0.844 |

SVR had the lowest mean RMSE among these configurations. The small RMSE gap to CatBoost may vary with the split. The benchmark leaves the deployed model unchanged.

### Download an estimate

In **Estimate**, select **Download report**. The one-page report includes the current profile, estimated charges, interval and six SHAP contributions. It is generated in memory and includes personal inputs. Review the file before sharing it.

### Track experiments locally

From the project directory, use the following PowerShell commands. MLflow is optional. The tracking script imports the existing benchmark results, so rerun `benchmark.py` first when changing the model comparison.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-tracking.txt -c requirements-app.txt
.\.venv\Scripts\python.exe track_benchmark.py
.\.venv\Scripts\mlflow.exe server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 and select **Insurance regression**. Each import creates one parent run and four child runs. Compare mean_RMSE or inspect each fold using the RMSE metric. The database and artifacts stay local and are ignored by Git.

### Run with Docker

From the repository root with Docker running, build the dashboard and open http://127.0.0.1:8501 after startup.

```powershell
docker build -t insurance-dashboard .
docker run --rm -p 127.0.0.1:8501:8501 insurance-dashboard
```

The build trains a fresh SVR from the bundled dataset and includes the saved comparison CSV. Rebuild after changing either file. The app runs as an unprivileged user. GitHub Actions runs the dashboard tests, builds the image and checks startup on pushes and pull requests.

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

The app estimates charges of **$6,390.30** and displays a 90% prediction interval of **$0.00-$13,095.01**. Results may vary with dependency versions or if the model is retrained.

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

The RBF SVR achieved an MAE of $2,000.29, an RMSE of $4,261.84 and an R? of 0.901 on 268 held-out records.

For the current seeded split, the 90% individual prediction interval covered 91.8% of held-out test cases with a mean width of about $12,535. This is an empirical result for this dataset and split, not an individual guarantee.

Coverage varied by smoking status. The interval covered 53 of 60 smokers (88.33%) and 193 of 208 non-smokers (92.79%). The small smoker sample limits how precisely we can estimate this difference.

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
