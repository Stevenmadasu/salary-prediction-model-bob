"""
Salary Prediction Model Training Script
Replicates the Jupyter notebook: salary_prediction.ipynb
Trains a RandomForestRegressor and exports salary_predict_model.pkl
"""

import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Set random seed for reproducibility
random.seed(42)

# ============================================================
# 1. Read the data
# ============================================================
print("=" * 60)
print("Step 1: Reading data...")
data = pd.read_csv('2022_kaggle_survey_results_public.csv')
print(f"Original data shape: {data.shape}")
print(data.head())

# ============================================================
# 2. Clean the data - drop rows with missing values
# ============================================================
print("\n" + "=" * 60)
print("Step 2: Cleaning data (dropping NaN rows)...")
data.dropna(inplace=True)
print(f"Cleaned data shape: {data.shape}")

# ============================================================
# 3. Prep variables - split into x and y
# ============================================================
print("\n" + "=" * 60)
print("Step 3: Splitting into features (x) and target (y)...")
x = data.loc[:, ['age', 'gender', 'country', 'highest_deg', 'code_experience', 'current_title', 'company_size']]
y = data.loc[:, ['annual_comp']]

# ============================================================
# 4. Label encode categorical features
# ============================================================
print("\n" + "=" * 60)
print("Step 4: Label encoding categorical features...")

columns_to_encode = [
    "age", "gender", "country", "highest_deg",
    "code_experience", "current_title", "company_size",
]

for column in columns_to_encode:
    le = LabelEncoder()
    x[column + '_enc'] = le.fit_transform(x[column])

# Print mappings
le2 = LabelEncoder()
for column in columns_to_encode:
    le2.fit(x[column])
    mapping = {code: label for code, label in enumerate(le2.classes_)}
    print(f"{column} mapping: {mapping}")

# Drop original categorical columns and rename encoded ones
for column in columns_to_encode:
    x.drop(column, inplace=True, axis=1)

x.rename(columns={
    "age_enc": "age",
    "gender_enc": "gender",
    "country_enc": "country",
    "highest_deg_enc": "highest_deg",
    "code_experience_enc": "code_experience",
    "current_title_enc": "current_title",
    "company_size_enc": "company_size",
}, inplace=True)

print("\nEncoded x data frame head:")
print(x.head())

# ============================================================
# 5. Convert salary ranges to random numeric values
# ============================================================
print("\n" + "=" * 60)
print("Step 5: Converting salary ranges to numeric values...")

def calculate_midpoint(salary_range):
    if salary_range == ">$1,000,000":
        return 1000000
    else:
        low, high = salary_range.replace(",", "").replace("$", "").split("-")
        return round(random.randint(int(low), int(high)))

y["annual_comp"] = y["annual_comp"].apply(calculate_midpoint)
print(f"y data frame head:\n{y.head()}")

# ============================================================
# 6. Train/test split and model training
# ============================================================
print("\n" + "=" * 60)
print("Step 6: Training RandomForest model...")

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
print(f"Training set: {x_train.shape}, Test set: {x_test.shape}")

model = RandomForestRegressor(n_estimators=70, max_depth=7)
model.fit(x_train, y_train.values.ravel())
y_predict = model.predict(x_test)

# ============================================================
# 7. Evaluate model
# ============================================================
print("\n" + "=" * 60)
print("Step 7: Model evaluation...")
print(f"MAE: {mean_absolute_error(y_test, y_predict):.2f}")
print(f"R2 Score: {r2_score(y_test, y_predict):.4f}")

# ============================================================
# 8. Export model
# ============================================================
print("\n" + "=" * 60)
print("Step 8: Exporting model to salary_predict_model.pkl...")
joblib.dump(model, 'salary_predict_model.pkl')
print("Model saved successfully!")

# ============================================================
# 9. Test the exported model with the required payload
# ============================================================
print("\n" + "=" * 60)
print("Step 9: Testing exported model with required payload...")
print("Loading salary_predict_model.pkl...")
loaded_model = joblib.load('salary_predict_model.pkl')

# Test payload: age=7, gender=0, country=55, highest_deg=3, coding_exp=4, title=13, company_size=2
test_values = [7, 0, 55, 3, 4, 13, 2]
input_data = pd.DataFrame([test_values],
    columns=["age", "gender", "country", "highest_deg", "code_experience", "current_title", "company_size"])

print(f"\nInput data:\n{input_data}")

prediction = loaded_model.predict(input_data)
print(f"\n{'=' * 60}")
print(f"PREDICTED SALARY: ${prediction[0]:,.2f}")
print(f"Raw prediction value: {prediction[0]}")
print(f"{'=' * 60}")
print(f"\nThis value MUST match the Flask API response!")
print(f"Payload used: age=7, gender=0, country=55, highest_deg=3, coding_exp=4, title=13, company_size=2")
