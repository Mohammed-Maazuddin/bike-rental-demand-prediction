# 🚲 Bike Rental Demand Prediction

## 📌 Project Overview

This project focuses on predicting hourly bike rental demand using Machine Learning techniques.

The model uses historical rental patterns, time-related information, and weather conditions to estimate the number of bikes rented per hour.

An interactive web application is developed using Streamlit to allow users to enter rental conditions and obtain predictions.

## 🎯 Objectives

- Analyze historical bike rental demand.
- Perform data cleaning and exploratory data analysis.
- Engineer relevant features for model training.
- Train and compare multiple regression algorithms.
- Tune the best-performing model using GridSearchCV.
- Deploy the final model using Streamlit.

## 📂 Project Structure

```text
Bike Rentals/
│
├── data/
│   ├── hour.csv
│   └── day.csv
│
├── models/
│   ├── bike_rental_model.pkl
│   └── bike_rental_features.pkl
│
├── notebook/
│   └── Bike_Rental_Demand_Prediction.ipynb
│
├── app.py
└── README.md
```

## 📊 Dataset

The project uses the Bike Sharing dataset, specifically the hourly rental dataset (`hour.csv`).

- Total records: 17,379
- Target variable: `cnt`
- Prediction objective: Hourly bike rental demand

The columns `casual` and `registered` were removed to prevent target leakage, and `instant` was removed as an identifier.

## ⚙️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib

## 🔍 Project Workflow

1. Data loading and inspection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Chronological train-test splitting (80:20)
6. Model training
7. Model evaluation and comparison
8. Hyperparameter tuning using GridSearchCV
9. Final model selection
10. Streamlit application development

## 🤖 Models Evaluated

The following regression models were evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Tuned Random Forest Regressor

## 📈 Model Performance Comparison

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 138.31 | 183.28 | 0.3090 |
| Decision Tree | 57.41 | 91.43 | 0.8280 |
| Random Forest | 45.81 | 71.11 | 0.8960 |
| Tuned Random Forest | 45.84 | 70.99 | 0.8963 |

### Final Model

**Tuned Random Forest Regressor** was selected as the final model because it achieved the best RMSE and R² score on the test set.

- MAE: 45.84
- RMSE: 70.99
- R² Score: 0.8963

The baseline Random Forest achieved a slightly lower MAE, so the improvement from tuning is marginal rather than substantial.

## 🖥️ Streamlit Application

The application allows users to:

- Select season, year, month, weekday and hour.
- Enter weather-related conditions.
- Predict hourly bike rental demand.
- View model performance comparisons.

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd "Bike Rentals"
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## 📌 Key Learnings

- Data preprocessing and feature engineering
- Avoiding target leakage
- Time-based train-test splitting
- Regression model evaluation
- Hyperparameter tuning
- Model persistence using Joblib
- Building interactive applications with Streamlit

## 👨‍💻 Author

**Mohammed Maazuddin**

Machine Learning | Data Science | Python | SQL

