import joblib

# Load the trained model
model = joblib.load("models/complaint_model.pkl")

# Take user input
complaint = input("Enter your complaint: ")

# Predict category
prediction = model.predict([complaint])

# Display result
print("Predicted Category:", prediction[0])