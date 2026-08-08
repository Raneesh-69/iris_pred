import random
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)

# Generate random flower entry
sample = [[
    round(random.uniform(4.0, 7.5),2),   # sepal length
    round(random.uniform(2.0, 4.5),2),   # sepal width
    round(random.uniform(1.0, 6.5),2),   # petal length
    round(random.uniform(0.1, 2.5),2)    # petal width
]]

print("Random Sample:", sample)

# Predict species
prediction = model.predict(sample)
print("Predicted Species:", iris.target_names[prediction[0]])