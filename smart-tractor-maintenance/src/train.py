import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

print("🚀 Starting training...")

df = pd.read_csv("data/dataset.csv")

df = df.drop(['UDI', 'Product ID'], axis=1)

# Encode categorical
df = pd.get_dummies(df, columns=['Type'])

y = df['Machine failure']
X = df.drop(['Machine failure'], axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=20, max_depth=6)
model.fit(X_train, y_train)

# 🔥 SAVE BOTH MODEL + COLUMNS
with open("models/model.pkl", "wb") as f:
    pickle.dump({
        "model": model,
        "columns": X.columns
    }, f)

print("✅ Model saved with columns!")