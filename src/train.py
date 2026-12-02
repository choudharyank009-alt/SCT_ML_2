"""Train and evaluate a K-means customer-segmentation model."""
from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "mall_customers.csv"
MODEL_PATH = ROOT / "models" / "customer_segmentation_pipeline.joblib"
REPORTS = ROOT / "reports"
FEATURES = ["annual_income_k", "spending_score"]
N_CLUSTERS = 5

def main():
    REPORTS.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df.dropna(subset=FEATURES).copy()
    if len(df) <= N_CLUSTERS:
        raise ValueError("The dataset must contain more rows than the selected number of clusters.")

    X = df[FEATURES]
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20)),
    ])
    labels = pipeline.fit_predict(X)
    silhouette = float(silhouette_score(pipeline.named_steps["scaler"].transform(X), labels))
    df["cluster"] = labels
    joblib.dump(pipeline, MODEL_PATH)

    profile = df.groupby("cluster").agg(
        customer_count=("customer_id", "count"),
        average_age=("age", "mean"),
        average_annual_income_k=("annual_income_k", "mean"),
        average_spending_score=("spending_score", "mean"),
    ).round(2).reset_index()
    profile.to_csv(REPORTS / "cluster_profiles.csv", index=False)
    df.to_csv(REPORTS / "clustered_customers.csv", index=False)

    # Compare candidate cluster counts using inertia and silhouette.
    elbow_rows=[]
    for k in range(2, 9):
        candidate = Pipeline([
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, random_state=42, n_init=20)),
        ])
        candidate_labels = candidate.fit_predict(X)
        scaled_X = candidate.named_steps["scaler"].transform(X)
        elbow_rows.append({
            "k": k,
            "inertia": float(candidate.named_steps["kmeans"].inertia_),
            "silhouette_score": float(silhouette_score(scaled_X, candidate_labels)),
        })
    pd.DataFrame(elbow_rows).to_csv(REPORTS / "cluster_count_comparison.csv", index=False)

    metrics = {
        "task": "Retail Customer Segmentation using K-means",
        "dataset_rows": int(len(df)),
        "features_used": FEATURES,
        "number_of_clusters": N_CLUSTERS,
        "silhouette_score": round(silhouette, 4),
        "inertia": round(float(pipeline.named_steps["kmeans"].inertia_), 4),
        "dataset_note": "Synthetic educational customer profiles; spending score is a purchase-behaviour proxy.",
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Income versus spending score cluster plot
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(df[FEATURES[0]], df[FEATURES[1]], c=df["cluster"], cmap="tab10", s=42, alpha=0.82)
    centers_scaled = pipeline.named_steps["kmeans"].cluster_centers_
    centers_original = pipeline.named_steps["scaler"].inverse_transform(centers_scaled)
    ax.scatter(centers_original[:, 0], centers_original[:, 1], marker="X", s=220, c="black", edgecolor="white", label="Centroids")
    ax.set_title("Mall Customer Segments")
    ax.set_xlabel("Annual income (thousands)")
    ax.set_ylabel("Spending score (1–100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "customer_segments.png", dpi=160)
    plt.close(fig)

    # Elbow curve
    comparison = pd.DataFrame(elbow_rows)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(comparison["k"], comparison["inertia"], marker="o")
    ax.set_title("Elbow Method for Choosing K")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Inertia")
    ax.set_xticks(comparison["k"].tolist())
    fig.tight_layout()
    fig.savefig(REPORTS / "elbow_method.png", dpi=160)
    plt.close(fig)

    # Silhouette comparison
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(comparison["k"], comparison["silhouette_score"], marker="o")
    ax.set_title("Silhouette Score by Cluster Count")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Silhouette score")
    ax.set_xticks(comparison["k"].tolist())
    fig.tight_layout()
    fig.savefig(REPORTS / "silhouette_comparison.png", dpi=160)
    plt.close(fig)

    # Cluster size chart
    sizes = df["cluster"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar([f"Cluster {i}" for i in sizes.index], sizes.values)
    ax.set_title("Number of Customers in Each Cluster")
    ax.set_xlabel("Customer cluster")
    ax.set_ylabel("Number of customers")
    fig.tight_layout()
    fig.savefig(REPORTS / "cluster_sizes.png", dpi=160)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved reports: {REPORTS}")

if __name__ == "__main__":
    main()
