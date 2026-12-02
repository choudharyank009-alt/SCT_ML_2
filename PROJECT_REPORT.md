# Project Report — Retail Customer Segmentation using K-means

## 1. Abstract
This project groups retail customers into segments using the K-means clustering algorithm. Annual income and spending score are used as numerical indicators to identify customers with similar profiles. The project includes data preparation, feature scaling, clustering, cluster comparison, visualizations and an interactive interface for assigning a new customer to a cluster.

## 2. Problem Statement
Retail stores may have customers with different income levels and spending behaviour. Grouping similar customers can help a business understand broad customer types and plan suitable marketing strategies. The task is to apply K-means clustering to mall customer data based on purchase-related behaviour.

## 3. Objectives
- Prepare customer profile data for clustering.
- Apply K-means to group customers.
- Compare candidate cluster counts using inertia and silhouette score.
- Visualize the resulting customer groups.
- Predict the cluster assignment for a new customer's income and spending score.

## 4. Dataset
The included CSV contains 200 synthetic customer profiles. It follows the common Mall Customer Segmentation column layout: customer ID, gender, age, annual income and spending score. Annual income and spending score are the two features used by the model. Spending score is treated as a summarized proxy for purchase behaviour; the file does not contain individual transactions and does not represent real people.

## 5. Methodology
1. Load the customer CSV and check required columns.
2. Use annual income and spending score as model features.
3. Standardize both features so their different numerical scales do not dominate the distance calculation.
4. Fit K-means with K=5, a fixed random state and 20 initializations.
5. Compare K values from 2 to 8 using inertia and silhouette score.
6. Save cluster assignments and a cluster profile summary.
7. Display cluster plots and allow new customer assignments through Streamlit.

## 6. Algorithm
K-means is an unsupervised learning algorithm. It places each record in the cluster whose centroid is closest, then repeatedly updates centroids until the assignments stabilize. The distance calculation is made on standardized feature values.

## 7. Evaluation
Run `python src/train.py`. The script writes the silhouette score and inertia to `reports/metrics.json`, cluster profiles to `reports/cluster_profiles.csv`, and the K comparison to `reports/cluster_count_comparison.csv`.

- **Inertia:** sum of squared distances from each point to its assigned cluster center; lower values generally occur as K increases.
- **Silhouette score:** describes how close points are to their own cluster compared with other clusters; values closer to 1 indicate better-separated clusters.

## 8. Application
The Streamlit application displays cluster profiles and lets a user enter annual income and spending score to see the predicted cluster. Run it with `streamlit run app.py`.

## 9. Limitations
- The dataset is synthetic and contains no real transaction-level purchase history.
- Spending score is a summarized behavioural proxy.
- The number of clusters is set to five for this task; different datasets may require a different K.
- Cluster numbers are arbitrary labels and do not represent ranking.

## 10. Conclusion
The project demonstrates the K-means clustering workflow for mall customer segmentation, including scaling, model fitting, cluster evaluation and visual interpretation. It provides a reproducible example aligned with SkillCraft ML Task 02.
