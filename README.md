# SCT_ML_2 — Mall Customer Segmentation using K-means

**SkillCraft Technology | Machine Learning Track | Task 02**

A complete machine-learning project that groups mall customers into segments using K-means clustering on annual income and spending score.

## Project features
- CSV dataset included (200 synthetic customer profiles).
- StandardScaler + K-means pipeline with K=5.
- Candidate K comparison (2 through 8) using inertia and silhouette score.
- Cluster profiles and assigned customer records.
- Visualizations: cluster scatter plot, elbow curve, silhouette comparison and cluster sizes.
- Saved trained model (`models/customer_segmentation_pipeline.joblib`).
- Interactive Streamlit app to inspect clusters and assign a new customer.

> **Dataset transparency:** The included dataset is synthetic. It follows the common Mall Customer Segmentation layout. Spending score is a purchase-behaviour summary/proxy, not transaction-level purchase history. The task says using the provided dataset is not compulsory; synthetic data makes the project self-contained and reproducible.

## 1. Project structure
```text
SCT_ML_2/
├── app.py
├── requirements.txt
├── PROJECT_REPORT.md
├── data/
│   ├── mall_customers.csv
│   └── README.md
├── src/
│   └── train.py
├── models/
│   └── customer_segmentation_pipeline.joblib
└── reports/
    ├── metrics.json
    ├── cluster_profiles.csv
    ├── clustered_customers.csv
    ├── cluster_count_comparison.csv
    ├── customer_segments.png
    ├── elbow_method.png
    ├── silhouette_comparison.png
    └── cluster_sizes.png
```

## 2. Requirements
- Python 3.10 or newer
- pip

## 3. Setup
Create a virtual environment:
```bash
python -m venv .venv
```

Activate it:

**macOS/Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

Install packages:
```bash
pip install -r requirements.txt
```

## 4. Train the clustering model
```bash
python src/train.py
```

The trained pipeline is saved in `models/`. Cluster assignments, metrics, profiles and charts are saved in `reports/`.

## 5. Run the web app
```bash
streamlit run app.py
```

The app shows existing customer groups and lets you enter a new customer's annual income and spending score to identify a cluster.

## 6. Features used
- `annual_income_k`: annual income in thousands.
- `spending_score`: spending behaviour score from 1 to 100.

Age and gender are retained in the dataset for descriptive context but are not used to form clusters.

## 7. Skills demonstrated
Python, Pandas, NumPy, data exploration, feature scaling, K-means, unsupervised learning, inertia, silhouette score, Matplotlib and Streamlit.

## 8. Task alignment
This project implements SkillCraft ML Task 02: group retail/mall customers based on purchase-related behaviour using K-means clustering.
