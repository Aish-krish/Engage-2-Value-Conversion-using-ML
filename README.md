
# E-commerce Shopper Behavior Analysis

## Overview
A machine learning project focused on analyzing customer shopping behavior and predicting purchase values using large-scale e-commerce interaction data.

This project demonstrates:
- Data preprocessing
- Exploratory analysis
- Feature engineering
- Machine learning pipeline construction
- Predictive analytics for customer behavior

---

## Problem Statement
The objective of this project is to predict customer purchase values based on browsing behavior, device information, traffic sources, engagement metrics, and session-level analytics.

---

## Features
- Automated preprocessing pipeline
- Missing value handling
- Categorical feature encoding
- Random Forest regression model
- Purchase value prediction
- Submission file generation

---

## Dataset
The dataset contains:
- User browsing activity
- Session information
- Device/browser details
- Geographic information
- Traffic source analytics
- Purchase values

### Files
- `train_data.csv`
- `test_data.csv`
- `sample_submission.csv`

---

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-Learn

---

## Machine Learning Workflow

### 1. Data Cleaning
- Removed columns with excessive missing values
- Handled null values using imputers

### 2. Feature Engineering
- Separated categorical and numerical features
- Applied OneHotEncoding for categorical variables

### 3. Model Building
Implemented:
- RandomForestRegressor

### 4. Evaluation
Metrics used:
- Mean Absolute Error (MAE)
- R² Score

---

## Project Structure

```bash
.
├── train_data.csv
├── test_data.csv
├── sample_submission.csv
├── ecommerce_behavior_analysis.py
├── submission.csv
└── README.md
```

---

## How to Run

### Install Dependencies
```bash
pip install pandas numpy scikit-learn
```

### Execute the Project
```bash
python ecommerce_behavior_analysis.py
```

---

## Output
The model generates:
- Validation metrics
- `submission.csv` containing predicted purchase values

---

## Future Enhancements
- XGBoost / LightGBM integration
- Hyperparameter tuning
- Deep learning models
- Real-time customer segmentation
- Interactive dashboards using Tableau or Power BI

---

## Author
Aishwarya Krishnakumar
