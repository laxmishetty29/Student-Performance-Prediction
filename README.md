# Student Performance Prediction System

## Project Overview
The Student Performance Prediction System is a machine learning-based web application that predicts a student's final Mathematics grade using academic and personal factors.

## Objectives
- Predict students' final academic performance.
- Understand factors related to student performance.
- Analyse student data through visualisations.
- Compare machine learning regression models.

## Dataset
- Source: UCI Student Performance Dataset
- Records: 395 students
- Target variable: G3 (Final Mathematics Grade)
- Dataset file: `student-mat.csv`

## Technologies Used
- Python
- Pandas
- NumPy
- Streamlit
- Machine Learning
- Matplotlib and Seaborn

## Machine Learning Algorithms
- Linear Regression
- Decision Tree Regression

## Model Evaluation
Linear Regression was selected as the primary model based on its RMSE and R² results in the comparison experiment.

## Application Features
- Home dashboard
- Student performance prediction
- Data analysis and visualisations
- Model evaluation
- Project information

## How to Run the Project

1. Install Python.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
streamlit run app.py
```

## Project Files
- `app.py` – Main web application
- `train_model.py` – Model training
- `evaluate_model.py` – Model stability evaluation
- `compare_models.py` – Model comparison
- `student_model.pkl` – Trained model
- `student-mat.csv` – Dataset

## Limitations
The project uses a Mathematics dataset of secondary-school students from Portugal. Predictions are estimates and should not be treated as guaranteed academic results.