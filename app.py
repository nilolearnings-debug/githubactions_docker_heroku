from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
with open('iris_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Iris target names for display
target_names = ['Setosa', 'Versicolor', 'Virginica']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form and convert to float
        features = [float(x) for x in request.form.values()]
        final_features = np.array(features).reshape(1, -1)

        # Prediction
        prediction = model.predict(final_features)[0]
        predicted_class = target_names[prediction]

        return render_template('index.html', 
                               prediction_text=f'Predicted Iris Species: {predicted_class}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {e}')

if __name__ == "__main__":
    app.run(debug=True)
