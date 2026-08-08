from flask import Flask, render_template, request, jsonify
import pickle
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib
import os

app = Flask(__name__)

# Train and save model once
def get_model():
    model_path = "iris_model.pkl"
    
    if not os.path.exists(model_path):
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42
        )
        model = LogisticRegression(max_iter=200)
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)
    
    return joblib.load(model_path)

iris = load_iris()
model = get_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    sample = [[
        float(data['sepal_length']),
        float(data['sepal_width']),
        float(data['petal_length']),
        float(data['petal_width'])
    ]]
    
    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]
    
    return jsonify({
        'species': iris.target_names[prediction],
        'probabilities': {
            iris.target_names[i]: float(probabilities[i])
            for i in range(len(iris.target_names))
        }
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
