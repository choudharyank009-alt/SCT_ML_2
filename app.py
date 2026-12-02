"""Interactive Streamlit app for K-means customer segmentation."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "customer_segmentation_pipeline.joblib"
DATA_PATH = ROOT / "data" / "mall_customers.csv"
PROFILE_PATH = ROOT / "reports" / "cluster_profiles.csv"

st.set_page_config(page_title="Customer Segmentation | SCT ML Task 02", page_icon="🛍️", layout="wide")
st.title("🛍️ Mall Customer Segmentation")
st.caption("SkillCraft Technology · Machine Learning · Task 02")
st.write("Explore customer groups created using K-means clustering on annual income and spending score.")

if not MODEL_PATH.exists():
    st.error("The trained model is missing. Run `python src/train.py` from this project folder first.")
    st.stop()

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)
profiles = pd.read_csv(PROFILE_PATH) if PROFILE_PATH.exists() else pd.DataFrame()

a, b, c = st.columns(3)
a.metric("Customers in dataset", f"{len(df):,}")
b.metric("Number of clusters", "5")
if not profiles.empty:
    c.metric("Largest cluster", int(profiles["customer_count"].max()))

st.subheader("Explore existing customer segments")
cluster_values = sorted(df["cluster"].unique()) if "cluster" in df.columns else []
if cluster_values:
    selected = st.selectbox("Select a cluster", cluster_values, format_func=lambda x: f"Cluster {x}")
    st.dataframe(df[df["cluster"] == selected].head(20), use_container_width=True)
    st.caption("The cluster IDs are machine-generated labels. A higher or lower ID does not mean a better customer.")
else:
    st.warning("Cluster results are not available. Run the training script first.")

if not profiles.empty:
    st.subheader("Cluster profiles")
    st.dataframe(profiles, use_container_width=True, hide_index=True)

st.subheader("Assign a new customer to a segment")
with st.form("customer_form"):
    income = st.number_input("Annual income (thousands)", min_value=1.0, max_value=300.0, value=60.0, step=1.0)
    spending = st.slider("Spending score", min_value=1, max_value=100, value=50)
    submitted = st.form_submit_button("Find customer segment", type="primary")
if submitted:
    sample = pd.DataFrame([{"annual_income_k": income, "spending_score": spending}])
    label = int(model.predict(sample)[0])
    st.success(f"The customer belongs to Cluster {label}.")
    if not profiles.empty:
        row = profiles.loc[profiles["cluster"] == label]
        if not row.empty:
            st.write("Typical profile of this cluster:")
            st.dataframe(row, hide_index=True, use_container_width=True)

st.subheader("Model visualizations")
col1, col2 = st.columns(2)
with col1:
    p = ROOT / "reports" / "customer_segments.png"
    if p.exists(): st.image(str(p), caption="Income and spending score by cluster", use_container_width=True)
with col2:
    p = ROOT / "reports" / "elbow_method.png"
    if p.exists(): st.image(str(p), caption="Elbow method", use_container_width=True)

metric_file = ROOT / "reports" / "metrics.json"
if metric_file.exists():
    metrics = json.loads(metric_file.read_text())
    st.caption(f"Silhouette score for K=5: {metrics['silhouette_score']:.3f}. This measures how well-separated the generated groups are.")

st.info("Dataset note: 200 synthetic customer profiles. Spending score is used as a summary proxy for purchase behaviour, not transaction-level purchase records.")
