
# ==========================================
# PART 1: Import Libraries & Preprocessing
# ==========================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
df = pd.read_csv("telecom_customer_churn.csv")

# Fill missing values
df["Offer"] = df["Offer"].fillna("None")

# Remove Zip Code
df.drop(columns=["Zip Code"], inplace=True)

# Separate target before encoding
target_encoder = LabelEncoder()
df["Customer Status"] = target_encoder.fit_transform(
    df["Customer Status"].astype(str)
)

# Encode feature columns
label_encoders = {}

for col in df.drop(columns=["Customer Status"]).columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

print("Target classes:", target_encoder.classes_)
print("Encoded target classes:", target_encoder.transform(target_encoder.classes_))

print("Part 1 Completed Successfully!")

# ==========================================
# PART 2: Train the Model
# ==========================================

X = df.drop(columns=["Customer Status"])
y = df["Customer Status"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("Part 2 Completed Successfully!")

# ==========================================
# PART 3: Evaluate & Save Model
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=target_encoder.classes_
    )
)

# Save Model
joblib.dump(model, "customer_churn_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump(target_encoder, "target_encoder.pkl")

print("\nModel saved successfully!")
print("Label encoders saved successfully!")
print("Target encoder saved successfully!")

# ==========================================
# PART 4: Download Files (Google Colab)
# ==========================================

from google.colab import files

files.download("customer_churn_model.pkl")
files.download("label_encoders.pkl")
files.download("target_encoder.pkl")
