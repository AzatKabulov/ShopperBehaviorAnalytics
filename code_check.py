import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE

# --- Paths ---
DATA_PATH = "online_shoppers_intention.csv"  # CSV file should be in the same folder
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Load Data ---
df = pd.read_csv(DATA_PATH)
print("CSV loaded successfully!")
print(df.head())

# --- Encode Categorical Columns ---
le = LabelEncoder()
categorical_cols = ['Month', 'VisitorType', 'Weekend']
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print("\nData shape after encoding:", df.shape)

# --- Split Features and Target ---
X = df.drop('Revenue', axis=1)
y = df['Revenue']

# --- Handle Class Imbalance using SMOTE ---
print("\nClass distribution before SMOTE:\n", y.value_counts())
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)
print("\nClass distribution after SMOTE:\n", pd.Series(y_res).value_counts())

# --- Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# --- Models ---
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred)
    })

# --- Save Results ---
results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)
print("\nModel Performance:\n", results_df)

# --- Plot Confusion Matrix for the last model ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"{name} Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.close()

# --- Plot Comparison of Metrics ---
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
results_df.set_index('Model')[metrics].plot(kind='bar', figsize=(10,6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "model_performance.png"))
plt.close()

print("\nAll CSV and plots saved successfully in the 'outputs' folder!")
