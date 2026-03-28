from fastapi import FastAPI
import pickle
import pandas as pd

# ✅ STEP 1: Create app FIRST
app = FastAPI()

# ✅ STEP 2: Load model
model = pickle.load(open("models/model.pkl", "rb"))

# ✅ STEP 3: Routes
@app.get("/")
def home():
    return {"message": "Smart Tractor API Running 🚜"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])

    # Handle categorical column
    df = pd.get_dummies(df)

    # Match training columns
    required_cols = required_cols

    for col in required_cols:
        if col not in df:
            df[col] = 0

    df = df[required_cols]

    prediction = model.predict(df)

    return {
        "prediction": int(prediction[0]),
        "status": "⚠️ Failure likely" if prediction[0] == 1 else "✅ Healthy"
    }