# Diabetes Risk Estimator (English)

A simple Streamlit interface for the XGBoost classifier in `12.ipynb`. The app cleans the supplied CSV using the notebook's preprocessing rules, trains the model, shows holdout accuracy, and estimates a model probability for entered values.

## Files

- `streamlit_app.py` — English interactive app
- `requirements.txt` — Python packages
- `diabetes_risk.csv` — copy your dataset here, or upload it from the app

## Run on Windows

Open PowerShell in this folder, then run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

If PowerShell blocks activation, run the app without activating the environment:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\streamlit.exe run streamlit_app.py
```

The app opens in your browser. If the CSV is not beside `streamlit_app.py`, upload it using the file picker.

The notebook's code, labels, and messages are already in English. The app and this guide are also in English. Estimates are for educational use only and are not medical advice.




## Author

Abhinav Guleria and abhinavguleria08-code

## Live Demo

You can access my demo from here - https://diabetes-risk-prediction-39feeqzgbtzfrdarnnkcle.streamlit.app/
