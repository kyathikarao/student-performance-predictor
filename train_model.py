import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

print("Loading dataset...")

df = pd.read_csv('data/student_data.csv')

# Drop leakage columns
columns_to_drop = [
    'Student_ID',
    'Math_Score',
    'Science_Score',
    'English_Score',
    'Performance_Level',
    'Pass_Fail'
]

df = df.drop(columns=columns_to_drop)

# Features and target
X = df.drop('Final_Percentage', axis=1)
y = df['Final_Percentage']

# Identify categorical columns
categorical_cols = list(X.select_dtypes(include=['object']).columns)

# Add 'Class' manually as categorical
categorical_cols.append('Class')
numerical_cols = [col for col in X.columns if col not in categorical_cols]

print("\nCategorical Columns:")
print(categorical_cols)

print("\nNumerical Columns:")
print(numerical_cols)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ],
    remainder='passthrough'
)

# Model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining model...")

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"MAE: {mae:.2f}")
print(f"R2 Score: {r2:.2f}")
import pickle

# Save the trained model
with open('model/model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\n✅ Model saved successfully!")