# Salary Prediction Model

## BAIS:3300 - Digital Product Development

This repository contains a machine learning model that predicts salaries based on survey data from the 2022 Kaggle survey.

### Features
- Random Forest Regression model trained on cleaned Kaggle survey data
- Label-encoded categorical features (age, gender, country, highest degree, coding experience, current title, company size)
- Exported model as `salary_predict_model.pkl` for use in Flask API

### Files
- `salary_prediction.ipynb` - Jupyter notebook with full data cleaning, encoding, training, and testing pipeline
- `train_model.py` - Standalone Python script to reproduce the model training
- `salary_predict_model.pkl` - Trained Random Forest model
- `2022_kaggle_survey_results_public.csv` - Source dataset
- `notes.txt` - Label encoding mappings
- `requirements.txt` - Python dependencies

### Usage
```python
import joblib
import pandas as pd

model = joblib.load('salary_predict_model.pkl')
input_data = pd.DataFrame([[7, 0, 55, 3, 4, 13, 2]],
    columns=["age", "gender", "country", "highest_deg", "code_experience", "current_title", "company_size"])
prediction = model.predict(input_data)
print(f"Predicted salary: ${prediction[0]:,.2f}")
```

### Author
Steven Madasu
