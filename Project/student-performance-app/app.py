## 🧑‍💻 Deployment Step 2: Write the App (`app.py`)
# Create a new file named **`app.py`** in the project folder and paste this code:
import streamlit as st
import pandas as pd
import pickle

# ---------- Page settings ----------
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")

# ---------- Load the saved model (only once) ----------
@st.cache_resource
def load_model():
    with open("Model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# ---------- Title ----------
st.title("🎓 Student Performance Predictor")
st.write("Enter the student details below and click **Predict**.")

# ---------- Inputs ----------
iq = st.number_input("IQ", min_value=50, max_value=200, value=110, step=1)
cgpa = st.number_input("CGPA (out of 10)", min_value=0.0, max_value=10.0, value=7.5, step=0.01)
marks_10 = st.slider("10th Marks (%)", min_value=0, max_value=100, value=75)
marks_12 = st.slider("12th Marks (%)", min_value=0, max_value=100, value=75)
comm = st.slider("Communication Skills (out of 10)", min_value=0.0, max_value=10.0, value=7.0, step=0.1)

# ---------- Predict ----------
if st.button("Predict"):
    # Column names and ORDER must be the same as in training
    input_df = pd.DataFrame(
        [[iq, cgpa, marks_10, marks_12, comm]],
        columns=["IQ", "CGPA", "10th_Marks", "12th_Marks", "Communication_Skills"],
    )

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.success("✅ Result: 1 (Positive, e.g. likely to be placed)")
    else:
        st.error("❌ Result: 0 (Negative, e.g. less likely to be placed)")

    st.write(f"Confidence for class 1: **{probability * 100:.1f}%**")


# > ✍️ **Change the result text** if your `Target` column means something different from "placed".