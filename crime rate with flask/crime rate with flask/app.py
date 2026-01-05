import numpy as np
import pickle
from flask import Flask, request, render_template

app = Flask(__name__)

# Load the trained machine learning model
with open('model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Convert user input into a NumPy array
        float_features = [float(x) for x in request.form.values()]
        final_features = [np.array(float_features)]
        
        # Make a prediction using the loaded model
        prediction = model.predict(final_features)

        # Define the crime rate message
        if prediction in [2, 5, 7, 8]:  # Check if prediction is in the "high crime" category
            pred = "Crime rate is HIGH"
        else:
            pred = "Congratulations! Crime rate is LOW"

        return render_template('index.html', prediction_text=pred)
    
    except Exception as e:
        return render_template('index.html', prediction_text="Error in prediction. Check inputs.")

if __name__ == "__main__":
    app.run(debug=True)
