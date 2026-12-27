# Churn Analysis Pipeline

An end-to-end MLOps pipeline for customer churn prediction. This project automates data extraction,
Scikit-Learn/Imblearn feature engineering, Optuna hyperparameter tuning, and Mlflow model tracking.

# Architecture and Workflow

The project has two connected workflows: an offline pipeline that prepares data and trains a model,
and an application workflow that uses the promoted model to predict customer churn. The ETL step
validates and cleans the source CSV before storing it in a SQLite warehouse. Training reads that
warehouse, selects and tunes a model, evaluates it, and tracks and registers the result in MLflow.
The FastAPI backend loads the Production model from MLflow at startup, while the Streamlit frontend
sends customer data to the API and displays the predicted churn and its probability.

```mermaid
flowchart TD
    subgraph Preparation["Data preparation and model training"]
        CSV["Source CSV"] --> ETL["ETL: validate, clean, and load"]
        ETL --> SQLite["SQLite data warehouse"]
        SQLite --> Training["Split data, select, tune, and evaluate model"]
        Training --> MLflow["MLflow: track runs and register model"]
        MLflow --> Production["Promoted Production model"]
    end

    subgraph Prediction["Churn prediction"]
        Frontend["Streamlit frontend"] -->|"Customer data"| API["FastAPI backend"]
        Production -->|"Loaded at startup"| API
        API -->|"Churn prediction and probability"| Frontend
    end
```

# Getting Started

1. **Clone the repository:**
```bash
git clone [https://github.com/davi-ssantos1/churn-analysis.git](https://github.com/davi-ssantos1/churn-analysis.git)
cd churn-analysis
```

2. **Set up the environment (via poetry):**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/MacOS: source .venv/bin/activate

pip install poetry
poetry install
```

3. **Set up Jupyter hooks:**
```bash
nbstripout --install
```

4. **Download the source data:**
Download the raw CSV from the [Kaglle Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
Extract the file and save it exactly as `Telco-Customer-Churn.csv` inside the `data/raw_data/` directory.

5. **Prepare the model:**
```bash
poetry run python -m churn_analysis --pipeline etl
poetry run python -m churn_analysis --pipeline models
```

6. **Run the application** (in separate terminals):
```bash
poetry run python -m churn_analysis --pipeline backend
```
```bash
poetry run python -m churn_analysis --pipeline frontend
```

7. **View the Model Registry:**
Once model training finishes, launch the tracking server to view the evaluation metrics and tuned models:
```bash
poetry run mlflow ui
```