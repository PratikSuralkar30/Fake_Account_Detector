# main.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Create the FastAPI instance
app = FastAPI(title="Fake Account Detection API")

# Load the trained model
model = joblib.load("model/random_forest_fake_account_detector.joblib")

# Define the data structure for input
class AccountData(BaseModel):
    pos: float
    flg: float
    flr: float
    bl: float
    pic: int
    lin: int
    cl: float
    cz: float
    ni: float
    erl: float
    erc: float
    lt: float
    hc: float
    pr: float
    fo: float
    cs: float
    pi: float

@app.get("/")
def home():
    return {"message": "Fake Account Detection API is running!"}

@app.post("/predict")
def predict(data: AccountData):
    # Convert input data to numpy array
    input_data = np.array([list(data.dict().values())])
    
    # Predict the class
    prediction = model.predict(input_data)[0]

    return {"prediction": str(prediction)}
