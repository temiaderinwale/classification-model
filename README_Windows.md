# Windows Starter Pack: Kaggle Classification with 20 Models (Exercise 2)

Default dataset: **Telco Customer Churn** (Kaggle). Target: `Churn` (Yes / No).

## 1. Install
- Python 3.12 or 3.13 from python.org. Tick **"Add python.exe to PATH"** during setup.
- Visual Studio Code, plus its **Python** extension.

## 2. Add the Kaggle data
1. Open https://www.kaggle.com/datasets/blastchar/telco-customer-churn and sign in.
2. Click **Download**, then unzip the file.
3. Copy `WA_Fn-UseC_-Telco-Customer-Churn.csv` into `data/` and rename it `telco_churn.csv`.

## 3. Open the folder in VS Code
File → Open Folder → `classification_20_models`, then Terminal → New Terminal.

## 4. Create and activate a virtual environment

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1

If PowerShell blocks the script, run this once and try again:

    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

Or switch the terminal to Command Prompt and run `.venv\Scripts\activate.bat`.

## 5. Install packages

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

## 6. Select the interpreter
Ctrl + Shift + P → **Python: Select Interpreter** → choose the one inside `.venv`.

## 7. Run, in this order

    python explore_data.py                 # step 1: understand the data (about 10 seconds)
    python run_classification.py --quick   # step 2: smoke test, one setting per model (about 30 seconds)
    python run_classification.py           # step 3: the real run with full validation tuning (2-5 minutes)

## 8. Check outputs/
- `model_comparison_results.csv`: the main table (metrics, hyperparameters, timings)
- `hyperparameter_search_log.csv`: every candidate setting tried and its validation score
- `confusion_matrices_all_models.png`, `roc_curves_all_models.png`, `metrics_heatmap.png`
- `model_warnings.txt`: read this before you claim all 20 models finished

## Using a different Kaggle dataset
Edit the CONFIGURATION block at the top of `run_classification.py`:
`TARGET`, `POSITIVE_LABEL` and `ID_COLUMNS`. Multiclass targets also work.
The script uses macro averages and a one-vs-rest ROC for multiclass targets.

Important: no metric values exist until you run the script on the real Kaggle CSV.
