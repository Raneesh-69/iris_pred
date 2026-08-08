import random

import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


st.set_page_config(page_title="Iris Classifier", page_icon="🌸", layout="centered")

# Initialize session state
if "sepal_length" not in st.session_state:
    st.session_state.sepal_length = 5.8
if "sepal_width" not in st.session_state:
    st.session_state.sepal_width = 3.0
if "petal_length" not in st.session_state:
    st.session_state.petal_length = 4.0
if "petal_width" not in st.session_state:
    st.session_state.petal_width = 1.2


@st.cache_resource
def train_model():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target,
    )

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))
    return iris, model, accuracy


def build_sample_from_inputs() -> list[list[float]]:
    return [[
        st.session_state.sepal_length,
        st.session_state.sepal_width,
        st.session_state.petal_length,
        st.session_state.petal_width,
    ]]


iris, model, accuracy = train_model()

st.title("Iris Species Classifier")
st.write("Enter flower measurements to predict the iris species with a simple trained model.")

col1, col2 = st.columns(2)

with col1:
    st.metric("Model accuracy", f"{accuracy:.2%}")

with col2:
    if st.button("Load random sample"):
        st.session_state.sepal_length = round(random.uniform(4.0, 7.5), 2)
        st.session_state.sepal_width = round(random.uniform(2.0, 4.5), 2)
        st.session_state.petal_length = round(random.uniform(1.0, 6.5), 2)
        st.session_state.petal_width = round(random.uniform(0.1, 2.5), 2)

st.slider("Sepal length", 4.0, 8.0, 5.8, 0.1, key="sepal_length")
st.slider("Sepal width", 2.0, 4.5, 3.0, 0.1, key="sepal_width")
st.slider("Petal length", 1.0, 7.0, 4.0, 0.1, key="petal_length")
st.slider("Petal width", 0.1, 2.5, 1.2, 0.1, key="petal_width")

sample = build_sample_from_inputs()
prediction = model.predict(sample)[0]
probabilities = model.predict_proba(sample)[0]

st.subheader("Prediction")
st.success(f"Predicted species: {iris.target_names[prediction].title()}")

st.subheader("Confidence")
confidence_data = {
    iris.target_names[index].title(): float(probabilities[index])
    for index in range(len(iris.target_names))
}
st.bar_chart(confidence_data)

with st.expander("Show entered values"):
    st.write({
        "sepal_length": sample[0][0],
        "sepal_width": sample[0][1],
        "petal_length": sample[0][2],
        "petal_width": sample[0][3],
    })