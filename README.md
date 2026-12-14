# student-placement-predictor

# 🎓 Student Performance & Placement Prediction System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://student-placement-predictor-up3qdhwbnjrv7trpdgxnk3.streamlit.app/)

> **🏛️ Jagannath University — Department of Computer Science & Engineering**  
> **Developed by:** Maskoor Ahsan | **Program:** Diploma in CSE (3rd Year — Final Semester Project)

---

## 🌐 Live Web Application
👉 **[Click Here to Launch the Live Placement Predictor App](https://student-placement-predictor-up3qdhwbnjrv7trpdgxnk3.streamlit.app/)**

---

## 📌 Project Overview
The **Student Performance & Placement Prediction System** is an end-to-end Machine Learning web application designed to help students and Training & Placement Officers (TPOs) evaluate campus placement readiness. Instead of acting as a simple binary predictor, this system provides **dual ML predictions** (Placement Status + Expected Salary Package), **real-time benchmark comparisons**, and a **personalized Skill-Gap Action Plan**.

---

## ✨ Key Features

1. **🔮 Dual Machine Learning Engine (Classification + Regression):**
   * **Placement Status Predictor:** Uses a **Random Forest Classifier** to predict whether a student will be `PLACED` or `NOT PLACED` along with exact confidence probability.
   * **Estimated CTC Package Predictor:** Uses a **Random Forest Regressor** (trained exclusively on placed student records to prevent zero-salary bias) to estimate annual salary packages in INR/LPA.

2. **🎯 Live Profile vs. Placed Benchmark Comparison:**
   * Interactive grouped bar chart comparing a student's academic and skill scores (`10th`, `12th/Diploma`, `Current CGPA`, `Aptitude & Coding`, and `Internships`) against the average benchmark of previously placed students.

3. **🛠️ Root-Cause Diagnosis & "What-If" Recovery Simulator:**
   * **For Placed Students:** Highlights top supporting strengths and suggests actionable steps to target higher-tier product packages.
   * **For Unplaced Students:** Identifies exact score deficits and simulates how upgrading key skills (e.g., Coding score & Internships) boosts placement probability and expected CTC.

4. **🤖 Multi-Model Evaluation Dashboard (Viva & Research Ready):**
   * Side-by-side comparison of **Random Forest**, **Logistic Regression**, and **Decision Tree** models across **Accuracy, Precision, Recall, and F1-Score**, accompanied by a visual **Confusion Matrix** and **Feature Importance** ranking.

5. **📂 Batch CSV Predictor & Downloadable Report Card:**
   * Allows placement cells to upload a CSV file of an entire batch for instant bulk predictions, or download an individual **Placement Readiness Report**.

---

## 🛠️ Tech Stack & Libraries Used

| Category | Technologies |
| :--- | :--- |
| **Language** | Python 3 |
| **Frontend & UI** | Streamlit (Custom Glassmorphism & University Theme CSS) |
| **Machine Learning** | Scikit-Learn (`RandomForestClassifier`, `RandomForestRegressor`, `LogisticRegression`, `DecisionTreeClassifier`) |
| **Data Processing** | Pandas, NumPy |
| **Data Visualization** | Matplotlib, Seaborn |
| **Deployment** | GitHub & Streamlit Community Cloud |

---

## 📂 Project Structure

```text
student-placement-predictor/
│
├── app.py                        # Main Streamlit application & ML pipeline
├── requirements.txt              # Python dependencies for cloud deployment
├── Placement_Data_Full_Class.csv # Student placement dataset
└── README.md                     # Project documentation
