import pickle
import numpy as np

model = pickle.load(open("../models/model.pkl", "rb"))

sample = np.array([[300, 310, 1500, 40, 5]])  # Example input

prediction = model.predict(sample)

print("Failure Prediction:", prediction)