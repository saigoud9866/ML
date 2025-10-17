import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

# Load dataset
df = pd.read_csv("hello.csv")

# Clean text columns
df['weather'] = df['weather'].astype(str).str.title()
df['traffic'] = df['traffic'].astype(str).str.title()

# Define columns
nominal_cols = ['type_of_vehicle','festival','order_day','city_type','is_weekend']
ordinal_cols = ['weather','traffic']
numerical_cols = ['ratings','distance','multiple_deliveries','pickup_time_minutes','vehicle_condition']

# Define target and features
y = df['time_taken']
X = df.drop(['time_taken'], axis=1)

# Define order for ordinal encoding
seq_order = [
    ['Unknown', 'Sunny', 'Cloudy', 'Windy', 'Stormy', 'Fog', 'Sandstorms'],
    ['Unknown', 'Low', 'Medium', 'High', 'Jam']
]

# Transformers for each column type
nominal_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown='ignore'))
])

ordinal_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(categories=seq_order, handle_unknown='use_encoded_value', unknown_value=-1))
])

numerical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

# Combine all transformers
Transformer = ColumnTransformer([
    ("Nominal", nominal_transformer, nominal_cols),
    ("Ordinal", ordinal_transformer, ordinal_cols),
    ("Numeric", numerical_transformer, numerical_cols)
], remainder='drop')

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create Random Forest pipeline
model = Pipeline([
    ("Preprocessing", Transformer),
    ("Random Forest", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Train model
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluate model
print("Random Forest Regression Results:")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

#  Save model to file
joblib.dump(model, "model.pkl")

print("\n Model saved successfully as 'model.pkl'")
