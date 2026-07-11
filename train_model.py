import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# 1 Generate synthetic manufacturing sensor data

np.random.seed(42)
n_rows = 1000

data = {
    "Air_Temperature_K": np.random.normal(300, 2, n_rows),
    "Process_Temperature_K": np.random.normal(310, 1.5, n_rows),
    "Rotational_Speed_RPM": np.random.normal(1500, 150, n_rows),
    "Torque_Nm": np.random.normal(40, 10, n_rows),
    "Tool_Wear_min": np.random.randint(0, 250, n_rows)
}
df = pd.DataFrame(data)

# define a mechanical failure condition
df['Failure'] = np.where(
    (df['Air_Temperature_K'] > 303) & (df["Torque_Nm"] > 50) | (
        df["Tool_Wear_min"] > 220), 1, 0
)

# 2 Split into feature and target
X = df.drop(columns=["Failure"])
y = df["Failure"]
print(f"Shape of X: {X.shape}")
print(f"Shape of y: {y.shape}")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 3 Build ML Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# 4 Train the model
pipeline.fit(X_train, y_train)
print(
    f"Model trained successfully.\n Test Accuracy: {pipeline.score(X_test, y_test):.2%}")

# 5 Save the trained pipeline as a pickle file
with open("maintenance_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)
