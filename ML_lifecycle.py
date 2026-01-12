import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib

print("--- Regression Model ---")

# Step 1: Load Regression data
reg_data = pd.read_csv("Regression_data.csv")
print("Regression data loaded")

# Step 2: Separate features & target
X_reg = reg_data[["EXPERIENCE", "HOURS"]]
y_reg = reg_data["SALARY"]

# Step 3: Train-Test Split
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.3, random_state=42)

# Step 4: Train model
reg_model = LinearRegression()
reg_model.fit(Xr_train, yr_train)
print("Regression model trained")

# Step 5: Evaluate model
reg_predictions = reg_model.predict(Xr_test)
reg_mse = mean_squared_error(yr_test, reg_predictions)
print("Regression MSE:", reg_mse)

# Step 6: Save the model
joblib.dump(reg_model, "regression_model.pkl")
print("Regression model saved")