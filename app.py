
import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load model and dataset
with open("student_model.pkl", "rb") as file:
    model = pickle.load(file)

df = pd.read_csv("student-mat.csv", sep=";")

# Styling
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
.main-title {
    background: linear-gradient(120deg, #243b55, #456b91);
    padding: 25px;
    border-radius: 14px;
    color: white;
    text-align: center;
}
.main-title h1 { color: white; }
</style>
""", unsafe_allow_html=True)

# Navigation
with st.sidebar:
    st.title("🎓 Student Performance")
    page = st.radio(
        "Navigation",
        ["Home", "Predict Performance", "Data Analysis",
         "Model Evaluation", "About Project"]
    )
    st.divider()
    st.caption("Machine Learning Project")

# Header
st.markdown("""
<div class="main-title">
<h1>Student Performance Prediction System</h1>
<p>Machine Learning Based Mathematics Grade Prediction</p>
</div>
""", unsafe_allow_html=True)

st.write("")

# HOME
if page == "Home":

    st.subheader("Welcome")
    st.write(
        "This application uses Machine Learning to estimate "
        "students' final Mathematics examination grades."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Student Records", "395")
    c2.metric("Input Features", "12")
    c3.metric("Target Subject", "Mathematics")

    st.subheader("Project Overview")
    st.write(
        "The system analyses student academic and background "
        "information to generate an estimated final grade."
    )

    st.info("Navigate using the menu on the left to explore the application.")

# PREDICTION
elif page == "Predict Performance":

    st.subheader("Student Information")
    st.write("Enter the student's details to estimate the final grade.")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 15, 22, 17)
        sex = st.selectbox("Gender", ["F", "M"])
        studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])
        failures = st.number_input("Past Class Failures", 0, 3, 0)
        absences = st.number_input("Number of Absences", 0, 100, 0)

        Medu = st.number_input(
            "Mother's Education Level (0–4)",
            0, 4, 2, step=1,
            help="0=None, 1=Primary, 2=Middle, 3=Secondary, 4=Higher"
        )

    with col2:
        Fedu = st.number_input(
            "Father's Education Level (0–4)",
            0, 4, 2, step=1,
            help="0=None, 1=Primary, 2=Middle, 3=Secondary, 4=Higher"
        )
        schoolsup = st.selectbox("Extra Educational Support", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])
        internet = st.selectbox("Internet Access at Home", ["yes", "no"])
        G1 = st.number_input("First Period Grade (G1)", 0, 20, 10)
        G2 = st.number_input("Second Period Grade (G2)", 0, 20, 10)

    st.divider()

    if st.button("Predict Final Grade", type="primary",
                 use_container_width=True):

        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "studytime": studytime,
            "failures": failures,
            "absences": absences,
            "Medu": Medu,
            "Fedu": Fedu,
            "schoolsup": schoolsup,
            "higher": higher,
            "internet": internet,
            "G1": G1,
            "G2": G2
        }])

        input_data = pd.get_dummies(
            input_data, drop_first=True, dtype=float
        )

        input_data = input_data.reindex(
            columns=model["columns"], fill_value=0
        )

        scaled_data = (
            input_data - model["means"]
        ) / model["stds"]

        final_input = np.column_stack([
            np.ones(1), scaled_data.to_numpy()
        ])

        prediction = float(
            (final_input @ model["coefficients"])[0]
        )

        grade = float(np.clip(prediction, 0, 20))

        st.subheader("Prediction Result")
        st.metric("Predicted Mathematics Grade", f"{grade:.1f} / 20")

        if grade < 10:
            st.warning("Low predicted grade")
        elif grade <= 14:
            st.info("Moderate predicted grade")
        else:
            st.success("High predicted grade")

        st.progress(grade / 20)

        st.caption(
            "This is an estimated result based on the trained model, "
            "not a guaranteed examination result."
        )

# DATA ANALYSIS
elif page == "Data Analysis":

    st.subheader("Dataset Analysis")

    st.write("Explore the student performance dataset.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Students", len(df))
    c2.metric("Total Features", len(df.columns))
    c3.metric("Average Final Grade", round(df["G3"].mean(), 2))

    st.subheader("Final Grade Distribution")
    st.bar_chart(df["G3"].value_counts().sort_index())

    st.subheader("Study Time vs Final Grade")
    study_analysis = df.groupby("studytime")["G3"].mean()
    st.bar_chart(study_analysis)

    st.subheader("Previous Grades and Final Grade")
    st.bar_chart(df[["G1", "G2", "G3"]].mean())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True) 

# MODEL EVALUATION
elif page == "Model Evaluation":

    st.subheader("Machine Learning Model Evaluation")

    st.write(
        "The models were compared using the same 80:20 "
        "train-test split."
    )

    st.subheader("Linear Regression")
    a, b, c = st.columns(3)
    a.metric("MAE", "1.18")
    b.metric("RMSE", "1.99")
    c.metric("R² Score", "0.78")

    st.subheader("Decision Tree Regression")
    a, b, c = st.columns(3)
    a.metric("MAE", "1.08")
    b.metric("RMSE", "2.15")
    c.metric("R² Score", "0.74")

    st.subheader("Five-Split Linear Regression Evaluation")
    a, b, c = st.columns(3)
    a.metric("Average MAE", "1.26")
    b.metric("Average RMSE", "1.97")
    c.metric("Average R²", "0.80")

    st.subheader("Model Comparison")
    comparison = pd.DataFrame({
        "Algorithm": ["Linear Regression", "Decision Tree"],
        "MAE": [1.18, 1.08],
        "RMSE": [1.99, 2.15],
        "R2 Score": [0.78, 0.74]
    })

    st.dataframe(comparison, use_container_width=True)

    st.info(
        "Linear Regression was selected as the primary model "
        "because it achieved better RMSE and R² on the comparison split."
    )

# ABOUT
elif page == "About Project":

    st.subheader("About the Project")

    st.write(
        "Student Performance Prediction System is a Machine Learning "
        "application developed to estimate students' final Mathematics grades."
    )

    st.subheader("Project Objectives")
    st.write("""
    - Analyse student academic and background information.
    - Apply Machine Learning for grade prediction.
    - Evaluate and compare regression algorithms.
    - Present predictions through an interactive web application.
    """)

    st.subheader("Dataset Information")
    st.write("Dataset: UCI Student Performance Dataset")
    st.write("Subject: Mathematics")
    st.write("Records: 395")
    st.write("Target variable: G3")

    st.subheader("Technologies Used")
    st.write("""
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Streamlit
    - Machine Learning
    """)

    st.subheader("Limitations")
    st.write(
        "Predictions are estimates based on historical dataset patterns. "
        "They are not guaranteed examination results."
    )

# Footer
st.divider()
st.caption(
    "Student Performance Prediction System | MSc IT Machine Learning Project"
)
