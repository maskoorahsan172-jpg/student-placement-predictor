import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Set dark theme for all Matplotlib & Seaborn charts to match the UI
plt.style.use("dark_background")

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Student Placement Predictor | Jagannath University",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- JAGANNATH UNIVERSITY INTERACTIVE THEME (CUSTOM CSS) ----------------
st.markdown("""
<style>
    /* 1. Main Deep Academic Navy Background */
    .stApp {
        background: radial-gradient(circle at 15% 20%, #16325B 0%, #0B192C 45%, #060D17 100%);
        color: #F8FAFC;
    }

    /* 2. Sidebar Styling with Gold Accent Border */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E213D 0%, #081221 100%);
        border-right: 1px solid rgba(245, 158, 11, 0.25);
    }

    /* 3. Interactive Glassmorphism KPI Metric Cards (Prevents Truncation + Hover Glow) */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        border-color: #F59E0B;
        box-shadow: 0 12px 28px rgba(245, 158, 11, 0.25);
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.90rem !important;
        color: #CBD5E1 !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        color: #FBBF24 !important;
        font-weight: 800 !important;
    }

    /* 4. Interactive Primary Button with Gold-Amber Gradient */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #D97706 0%, #F59E0B 100%);
        color: #0B192C !important;
        font-weight: 700 !important;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1rem;
        transition: all 0.25s ease;
        box-shadow: 0 4px 15px rgba(245, 158, 11, 0.3);
    }

    .stButton > button[kind="primary"]:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 22px rgba(245, 158, 11, 0.55);
    }

    /* 5. Interactive Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(255, 255, 255, 0.04);
        padding: 6px;
        border-radius: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #E2E8F0;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    .stTabs [aria-selected="true"] {
        background-color: rgba(245, 158, 11, 0.22) !important;
        color: #FBBF24 !important;
        border-bottom: 2px solid #F59E0B !important;
    }

    /* 6. University Banner Box */
    .uni-banner {
        background: linear-gradient(90deg, rgba(245, 158, 11, 0.16) 0%, rgba(22, 50, 91, 0.45) 100%);
        border-left: 4px solid #F59E0B;
        padding: 14px 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
</style>
""", unsafe_allow_html=True)

# ---------------- DATA LOADING / GENERATION ----------------
@st.cache_data
def load_data():
    np.random.seed(42)
    n = 250
    ssc_p = np.round(np.random.uniform(45, 96, n), 2)
    hsc_p = np.round(np.random.uniform(45, 95, n), 2)
    degree_p = np.round(np.random.uniform(50, 92, n), 2)
    etest_p = np.round(np.random.uniform(40, 98, n), 2)
    internships = np.random.randint(0, 5, n)

    score = (
        0.15 * ssc_p +
        0.15 * hsc_p +
        0.25 * degree_p +
        0.30 * etest_p +
        3.5 * internships +
        np.random.normal(0, 4, n)
    )
    status = np.where(score >= 66, 1, 0)

    salary = np.where(
        status == 1,
        np.round((200000 + (degree_p * 1200) + (etest_p * 1500) + (internships * 25000) + np.random.normal(0, 15000, n)), -3),
        0
    )

    df = pd.DataFrame({
        "ssc_p": ssc_p,
        "hsc_p": hsc_p,
        "degree_p": degree_p,
        "etest_p": etest_p,
        "internships": internships,
        "status": status,
        "salary": salary
    })
    return df

df = load_data()

# ---------------- MODEL TRAINING ----------------
X = df[["ssc_p", "hsc_p", "degree_p", "etest_p", "internships"]]
y = df["status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

model_results = []
trained_models = {}

for name, m in models.items():
    m.fit(X_train, y_train)
    trained_models[name] = m
    preds = m.predict(X_test)
    model_results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
        "Precision (%)": round(precision_score(y_test, preds) * 100, 2),
        "Recall (%)": round(recall_score(y_test, preds) * 100, 2),
        "F1-Score (%)": round(f1_score(y_test, preds) * 100, 2)
    })

results_df = pd.DataFrame(model_results)
best_clf = trained_models["Random Forest"]

placed_df = df[df["status"] == 1]
reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(placed_df[["ssc_p", "hsc_p", "degree_p", "etest_p", "internships"]], placed_df["salary"])

# ---------------- SIDEBAR: INPUTS & DIAGNOSTIC ENGINE ----------------
st.sidebar.header("🔮 Live Placement Predictor")
st.sidebar.write("Enter student academic & skill metrics:")

ssc_input = st.sidebar.slider("10th Percentage (SSC %)", 40.0, 100.0, 75.0)
hsc_input = st.sidebar.slider("12th / Diploma Percentage (HSC %)", 40.0, 100.0, 72.0)
degree_input = st.sidebar.slider("Degree / Current CGPA (%)", 40.0, 100.0, 70.0)
etest_input = st.sidebar.slider("Aptitude & Coding Test Score (%)", 40.0, 100.0, 68.0)
intern_input = st.sidebar.number_input("Number of Internships / Projects", min_value=0, max_value=10, value=2)

input_data = pd.DataFrame({
    "ssc_p": [ssc_input],
    "hsc_p": [hsc_input],
    "degree_p": [degree_input],
    "etest_p": [etest_input],
    "internships": [intern_input]
})

live_pred = best_clf.predict(input_data)[0]
live_prob = best_clf.predict_proba(input_data)[0][1] * 100
live_salary = reg_model.predict(input_data)[0] if live_pred == 1 else 0

if st.sidebar.button("Generate Detailed Diagnostic Report", type="primary", use_container_width=True):
    benchmarks = {
        "Aptitude & Coding": (etest_input, placed_df["etest_p"].mean()),
        "Current CGPA": (degree_input, placed_df["degree_p"].mean()),
        "Internships / Projects": (intern_input, placed_df["internships"].mean()),
        "12th / Diploma (HSC)": (hsc_input, placed_df["hsc_p"].mean()),
        "10th Marks (SSC)": (ssc_input, placed_df["ssc_p"].mean()),
    }

    strong_factors = []
    weak_factors = []

    for feature_name, (student_val, placed_avg) in benchmarks.items():
        if student_val >= placed_avg:
            strong_factors.append((feature_name, student_val, placed_avg))
        else:
            gap = round(placed_avg - student_val, 1)
            weak_factors.append((feature_name, student_val, placed_avg, gap))

    st.sidebar.markdown("---")

    # ================= CASE 1: STUDENT IS PLACED =================
    if live_pred == 1:
        st.sidebar.success(f"🎉 **STATUS: PLACED!** (Confidence: {live_prob:.1f}%)")
        st.sidebar.info(f"💰 **Estimated CTC Package:** ₹{live_salary:,.0f} / year")

        st.sidebar.subheader("🏆 Key Factors Behind Placement")
        if strong_factors:
            for name, val, avg in strong_factors:
                st.sidebar.write(f"✅ **{name}:** `{val}` (Placed Avg: `{avg:.1f}`)")
        else:
            st.sidebar.write("✅ Balanced overall profile across all academic & skill parameters.")

        st.sidebar.subheader("🚀 How to Get a Higher Package?")
        if etest_input < 85:
            st.sidebar.write("• Push **Coding & Aptitude** above **85%** for product-based company shortlists.")
        if intern_input < 3:
            st.sidebar.write("• Complete **1 more real-world internship** to boost CTC by ₹30k–₹50k.")
        st.sidebar.write("• Focus on **System Design, SQL & Mock Interviews** to convert top offers.")

    # ================= CASE 2: STUDENT IS NOT PLACED =================
    else:
        st.sidebar.error(f"⚠️ **STATUS: NOT PLACED** (Chance: {live_prob:.1f}%)")

        st.sidebar.subheader("🔍 Root Cause Analysis")
        if weak_factors:
            for name, val, avg, gap in weak_factors:
                st.sidebar.write(f"❌ **{name}:** `{val}` *(Needs +{gap} to reach Placed Avg `{avg:.1f}`)*")

        st.sidebar.subheader("🛠️ Actionable Roadmap to Get Placed")
        action_steps = []
        if etest_input < 70:
            action_steps.append("1. **Daily DSA & Aptitude:** Practice 2 coding problems + 30 mins quantitative aptitude daily to cross **75%**.")
        if intern_input < 2:
            action_steps.append("2. **Build 2 End-to-End Projects:** Add deployed full-stack or ML projects with GitHub links to compensate for low internships.")
        if degree_input < 68:
            action_steps.append("3. **Clear CGPA Cutoff:** Target **70%+** in upcoming semester exams to pass company eligibility filters.")
        if not action_steps:
            action_steps.append("1. Improve overall test consistency above **75%** and add hands-on project experience.")

        for step in action_steps:
            st.sidebar.write(step)

        # --- WHAT-IF RECOVERY SIMULATOR ---
        st.sidebar.markdown("---")
        st.sidebar.subheader("📈 'What-If' Recovery Simulation")
        sim_data = input_data.copy()
        sim_data["etest_p"] = max(etest_input, 78.0)
        sim_data["internships"] = max(intern_input, 2)
        sim_data["degree_p"] = max(degree_input, 70.0)

        new_prob = best_clf.predict_proba(sim_data)[0][1] * 100
        new_salary = reg_model.predict(sim_data)[0]

        st.sidebar.info(
            f"If you upgrade **Coding to 78%**, **CGPA to 70%**, and **Internships to 2**:\n\n"
            f"• New Placement Chance: **{new_prob:.1f}%** (up from {live_prob:.1f}%)\n"
            f"• Potential Package: **₹{new_salary:,.0f} / year**"
        )

    # -------- DOWNLOADABLE REPORT CARD --------
    report_text = f"""JAGANNATH UNIVERSITY - STUDENT PLACEMENT READINESS REPORT
Developed by: Maskoor Ahsan | Diploma CSE (3rd Year)
------------------------------------------------------------
10th (SSC): {ssc_input}%
12th/Diploma (HSC): {hsc_input}%
Current CGPA: {degree_input}%
Aptitude & Coding Score: {etest_input}%
Internships/Projects: {intern_input}
------------------------------------------------------------
Prediction Status: {'PLACED' if live_pred == 1 else 'NOT PLACED'}
Placement Probability: {live_prob:.1f}%
Estimated CTC Package: {'₹' + f'{live_salary:,.0f}/yr' if live_pred == 1 else 'N/A'}
"""
    st.sidebar.download_button(
        label="📄 Download Readiness Report",
        data=report_text,
        file_name="Placement_Readiness_Report.txt",
        mime="text/plain",
        use_container_width=True
    )

# ---------------- MAIN DASHBOARD: UNIVERSITY HEADER ----------------
st.markdown("""
<div class="uni-banner">
    <span style="color:#FBBF24; font-weight:700; letter-spacing:1px; font-size:0.85rem;">
        🏛️ JAGANNATH UNIVERSITY • DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING
    </span>
    <h1 style="margin:4px 0 6px 0; font-size:2.0rem; color:#FFFFFF;">
        🎓 Student Performance & Placement Prediction System
    </h1>
    <p style="margin:0; color:#CBD5E1; font-size:0.95rem;">
        <b>Developed by:</b> Maskoor Ahsan &nbsp;|&nbsp; <b>Program:</b> Diploma in CSE (3rd Year — Final Semester Project)
    </p>
</div>
""", unsafe_allow_html=True)

# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
placement_rate = (df["status"].mean()) * 100
avg_pkg = placed_df["salary"].mean()
rf_acc = results_df.loc[results_df["Model"] == "Random Forest", "Accuracy (%)"].values[0]

col1.metric("Total Students", f"{len(df)}")
col2.metric("Placement Rate", f"{placement_rate:.1f}%")
col3.metric("Avg Package", f"₹{avg_pkg/100000:.2f} LPA")
col4.metric("Model Accuracy", f"{rf_acc:.1f}%")

st.markdown("---")

# ---------------- LIVE MAIN-SCREEN DIAGNOSTIC & BENCHMARK CHART ----------------
st.subheader("🎯 Live Student Profile vs. Placed Students Benchmark")

diag_col1, diag_col2 = st.columns([1.3, 1])

with diag_col1:
    categories = ["10th (SSC %)", "12th/Dip (HSC %)", "Current CGPA (%)", "Aptitude/Coding (%)", "Internships (x20)"]
    student_scores = [
        ssc_input,
        hsc_input,
        degree_input,
        etest_input,
        intern_input * 20
    ]
    placed_avg_scores = [
        placed_df["ssc_p"].mean(),
        placed_df["hsc_p"].mean(),
        placed_df["degree_p"].mean(),
        placed_df["etest_p"].mean(),
        placed_df["internships"].mean() * 20
    ]

    x = np.arange(len(categories))
    width = 0.36

    fig_bench, ax_bench = plt.subplots(figsize=(7, 4))
    fig_bench.patch.set_alpha(0.0)
    ax_bench.set_facecolor("#0E213D")

    rects1 = ax_bench.bar(x - width/2, student_scores, width, label="Current Student", color="#38BDF8")
    rects2 = ax_bench.bar(x + width/2, placed_avg_scores, width, label="Placed Students Avg", color="#FBBF24")

    ax_bench.set_ylabel("Score / Scaled Value", color="#E2E8F0")
    ax_bench.set_title("Profile Comparison Against Placed Cohort", color="#FFFFFF", fontweight="bold")
    ax_bench.set_xticks(x)
    ax_bench.set_xticklabels(categories, rotation=15, ha="right", color="#CBD5E1")
    ax_bench.set_ylim(0, 115)
    ax_bench.legend(facecolor="#0B192C", edgecolor="#F59E0B")
    ax_bench.grid(axis="y", linestyle="--", alpha=0.25)

    for rect in rects1:
        h = rect.get_height()
        ax_bench.annotate(f"{h:.0f}", xy=(rect.get_x() + rect.get_width()/2, h),
                          xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color="#38BDF8")
    for rect in rects2:
        h = rect.get_height()
        ax_bench.annotate(f"{h:.0f}", xy=(rect.get_x() + rect.get_width()/2, h),
                          xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color="#FBBF24")

    plt.tight_layout()
    st.pyplot(fig_bench)
    st.caption("*Note: Internships are scaled by 20x (e.g., 2 internships = 40) to align visually on a 0–100 scale.*")

with diag_col2:
    st.markdown("#### 📋 Instant Verdict & Key Drivers")
    if live_pred == 1:
        st.success(f"**PLACED** — {live_prob:.1f}% Probability | Est. CTC: **₹{live_salary:,.0f}/yr**")
    else:
        st.error(f"**NOT PLACED** — {live_prob:.1f}% Probability")

    feature_checks = [
        ("Aptitude & Coding", etest_input, placed_df["etest_p"].mean()),
        ("Current CGPA", degree_input, placed_df["degree_p"].mean()),
        ("Internships", intern_input, placed_df["internships"].mean()),
        ("12th / Diploma", hsc_input, placed_df["hsc_p"].mean()),
        ("10th Marks", ssc_input, placed_df["ssc_p"].mean()),
    ]

    strengths = [f"**{name}** ({val:.1f} vs {avg:.1f})" for name, val, avg in feature_checks if val >= avg]
    gaps = [f"**{name}** ({val:.1f} vs {avg:.1f})" for name, val, avg in feature_checks if val < avg]

    if strengths:
        st.markdown("**✅ Strongest Supporting Factors:**")
        for s in strengths:
            st.markdown(f"- {s}")

    if gaps:
        st.markdown("**⚠️ Areas Below Placed Benchmark:**")
        for g in gaps:
            st.markdown(f"- {g}")
    else:
        st.markdown("🌟 **All metrics meet or exceed the placed student benchmark!**")

st.markdown("---")

# ---------------- TABS FOR DEEP ANALYSIS ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Visual Data Analysis",
    "📈 Factor & Feature Importance",
    "🤖 Model Evaluation (Viva)",
    "📂 Batch CSV Predictor"
])

# TAB 1: VISUAL ANALYSIS
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Coding Score vs Placement Status")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig1.patch.set_alpha(0.0)
        ax1.set_facecolor("#0E213D")
        sns.boxplot(x="status", y="etest_p", data=df, palette=["#F87171", "#FBBF24"], ax=ax1)
        ax1.set_xticklabels(["Not Placed (0)", "Placed (1)"])
        ax1.set_ylabel("Aptitude & Coding (%)")
        st.pyplot(fig1)

    with c2:
        st.subheader("Package Distribution (Placed Students)")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_alpha(0.0)
        ax2.set_facecolor("#0E213D")
        sns.histplot(placed_df["salary"] / 100000, bins=15, kde=True, color="#38BDF8", ax=ax2)
        ax2.set_xlabel("Annual Package (in LPA)")
        st.pyplot(fig2)

# TAB 2: CORRELATION & FEATURE IMPORTANCE
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Feature Correlation Heatmap")
        fig3, ax3 = plt.subplots(figsize=(6, 4.5))
        fig3.patch.set_alpha(0.0)
        sns.heatmap(df.corr(), annot=True, cmap="YlGnBu", fmt=".2f", ax=ax3)
        st.pyplot(fig3)

    with c2:
        st.subheader("ML Feature Importance (Impact on Placement)")
        importances = pd.Series(best_clf.feature_importances_, index=X.columns).sort_values()
        fig4, ax4 = plt.subplots(figsize=(6, 4.5))
        fig4.patch.set_alpha(0.0)
        ax4.set_facecolor("#0E213D")
        importances.plot(kind="barh", color="#FBBF24", ax=ax4)
        ax4.set_xlabel("Importance Weightage")
        st.pyplot(fig4)

# TAB 3: MULTI-MODEL COMPARISON
with tab3:
    st.subheader("Algorithm Performance Comparison")
    st.write("Comparison of multiple Machine Learning models trained on the student dataset:")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Accuracy Comparison Chart")
        fig5, ax5 = plt.subplots(figsize=(6, 4))
        fig5.patch.set_alpha(0.0)
        ax5.set_facecolor("#0E213D")
        sns.barplot(x="Model", y="Accuracy (%)", data=results_df, palette=["#FBBF24", "#38BDF8", "#34D399"], ax=ax5)
        ax5.set_ylim(0, 100)
        st.pyplot(fig5)

    with c2:
        st.subheader("Confusion Matrix (Random Forest)")
        y_pred_rf = best_clf.predict(X_test)
        cm = confusion_matrix(y_test, y_pred_rf)
        fig6, ax6 = plt.subplots(figsize=(6, 4))
        fig6.patch.set_alpha(0.0)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Not Placed", "Placed"], yticklabels=["Not Placed", "Placed"], ax=ax6)
        ax6.set_xlabel("Predicted")
        ax6.set_ylabel("Actual")
        st.pyplot(fig6)

# TAB 4: BATCH CSV UPLOAD & EXPLORER
with tab4:
    st.subheader("Upload College Student Data (Batch Prediction)")
    st.write("Upload a CSV file with columns: `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `internships`")

    sample_csv = X.head(10).to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Sample Input CSV Template", data=sample_csv, file_name="sample_students.csv", mime="text/csv")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        required_cols = ["ssc_p", "hsc_p", "degree_p", "etest_p", "internships"]
        if all(col in batch_df.columns for col in required_cols):
            batch_df["Predicted_Status"] = np.where(best_clf.predict(batch_df[required_cols]) == 1, "Placed", "Not Placed")
            batch_df["Placement_Chance (%)"] = np.round(best_clf.predict_proba(batch_df[required_cols])[:, 1] * 100, 1)
            batch_df["Estimated_Package (INR)"] = np.where(
                batch_df["Predicted_Status"] == "Placed",
                np.round(reg_model.predict(batch_df[required_cols]), -3),
                0
            )
            st.success("Batch prediction completed successfully!")
            st.dataframe(batch_df, use_container_width=True)

            out_csv = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Full Prediction Results (CSV)", data=out_csv, file_name="batch_placement_predictions.csv", mime="text/csv")
        else:
            st.error(f"CSV must contain these exact columns: {required_cols}")

    st.markdown("---")
    st.subheader("Training Dataset Explorer")
    st.dataframe(df.head(50), use_container_width=True)