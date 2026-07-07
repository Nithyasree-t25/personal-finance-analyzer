import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Personal Finance Analyzer & Budget Planner", layout="wide")

# ---------------- STYLE ----------------
st.markdown("""
<style>
.stApp {
    background-color: #F5EFE6;
}
.title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #6F4E37;
}
.box {
    background-color: #EADBC8;
    padding: 12px;
    border-radius: 10px;
    color: #4B3621;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("<div class='title'>💰 Personal Finance Analyzer & Budget Planner</div>", unsafe_allow_html=True)

st.markdown("<div class='box'>📊 Upload CSV and get your personalised budget planner</div>", unsafe_allow_html=True)

# ---------------- CATEGORY FUNCTION ----------------
def categorize(desc):
    desc = str(desc).lower()

    if "swiggy" in desc or "zomato" in desc:
        return "Food 🍔"
    elif "uber" in desc:
        return "Transport 🚕"
    elif "amazon" in desc:
        return "Shopping 🛍️"
    elif "salary" in desc:
        return "Income 💼"
    else:
        return "Others 📌"

# ---------------- UPLOAD ----------------
uploaded_file = st.file_uploader("📂 Upload CSV (Date, Description, Amount) in this format", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df["Category"] = df["Description"].apply(categorize)

    # ---------------- MONTH ----------------
    df["Month"] = df["Date"].dt.to_period("M")

    # ---------------- SALARY (LATEST MONTH ONLY) ----------------
    latest_month = df["Month"].max()

    salary_current = df[
        (df["Category"] == "Income 💼") &
        (df["Month"] == latest_month)
    ]["Amount"].sum()

    # ---------------- EXPENSES ----------------
    expense_df = df[df["Amount"] < 0]

    expense_summary = expense_df.groupby("Category")["Amount"].sum().abs()

    total_expense = expense_summary.sum()

    savings = salary_current - total_expense

    highest_category = expense_summary.idxmax()
    highest_amount = expense_summary.max()

    # ---------------- MONTHLY TREND ----------------
    monthly = expense_df.groupby("Month")["Amount"].sum().abs().reset_index()

    # ---------------- LAYOUT ----------------
    left, right = st.columns([1, 3])

    # ================= LEFT PANEL =================
    with left:
        st.subheader("💡 Recommendations")

        st.write(f"📌 Top Category: {highest_category}")
        st.write(f"💸 ₹{highest_amount:,.2f}")

        st.markdown("---")

        for cat in expense_summary.index:
            if "Shopping" in cat:
                st.write("🛍️ Reduce Shopping (20%)")
            elif "Food" in cat:
                st.write("🍔 Control Food spending")
            elif "Transport" in cat:
                st.write("🚕 Optimize Transport")
            else:
                st.write(f"📊 Monitor {cat}")

    # ================= RIGHT PANEL =================
    with right:

        st.subheader("📊 Financial Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric("💼 Salary (Latest Month)", f"₹{salary_current:,.2f}")
        col2.metric("💸 Expense", f"₹{total_expense:,.2f}")
        col3.metric("💰 Savings", f"₹{savings:,.2f}")

        # ---------------- CATEGORY TABLE ----------------
        st.subheader("📂 Category Spending")
        st.dataframe(expense_summary)

        # ---------------- DONUT CHART ----------------
        st.subheader("📊 Expense Distribution")

        fig, ax = plt.subplots(figsize=(2.5, 2.5))

        ax.pie(
            expense_summary,
            labels=expense_summary.index,
            autopct="%1.1f%%",
            startangle=90,
            textprops={'fontsize': 8}
        )

        centre = plt.Circle((0, 0), 0.75, fc="white")
        fig.gca().add_artist(centre)

        ax.axis("equal")

        col1, col2, col3 = st.columns([1, 1, 1])

        with col2:
            st.pyplot(fig, use_container_width=False)

        # ---------------- MONTHLY TREND ----------------
        st.subheader("📈 Monthly Trend")
        st.dataframe(monthly)

        # ---------------- FORECAST ----------------
        st.subheader("📉 Next Month Expense Prediction")

        if len(monthly) >= 2:
            X = np.arange(len(monthly)).reshape(-1, 1)
            y = monthly["Amount"].values

            model = LinearRegression()
            model.fit(X, y)

            pred = model.predict([[len(monthly)]])

            st.metric("📊 Predicted Expense", f"₹{pred[0]:,.2f}")
        else:
            st.info("Need more data for prediction")

        # ---------------- NEXT MONTH BUDGET ----------------
        st.subheader("📅 Budget Recommendation for next month")

        if salary_current > 0:

            recommended = {}

            for cat, amt in expense_summary.items():
                if "Shopping" in cat:
                    recommended[cat] = amt * 0.8
                else:
                    recommended[cat] = amt * 0.9

            savings_next = salary_current - sum(recommended.values())

            budget_table = pd.DataFrame({
                "Category": ["💼 Salary (Latest Month)"] + list(recommended.keys()) + ["💰 Savings"],
                "Next Month Budget (₹)": [salary_current] + list(recommended.values()) + [savings_next]
            })

            st.dataframe(budget_table, use_container_width=True)

        else:
            st.warning("⚠️ Salary not found for latest month")

        # ---------------- DOWNLOAD ----------------
        st.subheader("📥 Download Report")

        csv = df.to_csv(index=False)

        st.download_button(
            "⬇️ Download CSV",
            csv,
            "budget_report.csv",
            "text/csv"
        )
