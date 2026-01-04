import numpy as np
import pandas as pd
import joblib

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score


# =========================================
# 1. Load Dataset (NO INTERNET)
# =========================================
data = load_diabetes()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target   # Continuous values (like prices)


# =========================================
# 2. Train-Test Split
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================================
# 3. Decision Tree Regressor
# =========================================
model = DecisionTreeRegressor(
    random_state=42
)


# =========================================
# 4. Train Model
# =========================================
model.fit(X_train, y_train)


# =========================================
# 5. Evaluate Model
# =========================================
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)


# =========================================
# 6. Save Model (.pkl)
# =========================================
joblib.dump(model, "house_price_model.pkl")
print("Model saved as house_price_model.pkl")


# =========================================
# 7. Load & Test Model
# =========================================
loaded_model = joblib.load("house_price_model.pkl")

sample = X_test.iloc[0].values.reshape(1, -1)
prediction = loaded_model.predict(sample)

print("Predicted Value:", prediction[0])
