# Hospital Analytics

Predicts two outcomes for hospital patients from the same dataset:
- **Length of stay (LOS)** — a regression problem
- **30-day readmission risk** — a classification problem

## Features
- Data cleaning and preprocessing (median/mode imputation, duplicate removal)
- One-hot encoding of categorical features
- Exploratory Data Analysis (EDA)
- Regression model (Linear Regression) for length of stay
- Classification model (Logistic Regression) for 30-day readmission
- Feature scaling with StandardScaler (fit on training data only)
- Model evaluation — MAE/RMSE for LOS, Accuracy/ROC-AUC for readmission
- Saved models, scalers, and metrics for reproducibility and deployment

## Project Structure
hospital-analytics/

├── data/ # raw dataset

├── notebooks/ # EDA

├── src/ # preprocess.py, utils.py, train.py

├── models/ # saved .pkl models and scalers

├── results/ # evaluation metrics (JSON)

├── requirements.txt

└── README.md

## How to Run
pip install -r requirements.txt
python src/train.py






