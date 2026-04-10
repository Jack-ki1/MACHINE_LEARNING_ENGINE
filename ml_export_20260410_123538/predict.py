
import joblib, pandas as pd
artifacts = joblib.load("champion_pipeline.joblib")
model, preprocessor = artifacts["model"], artifacts["preprocessor"]

def predict(input_data):
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])
    X = preprocessor.transform(input_data)
    return model.predict(X)
