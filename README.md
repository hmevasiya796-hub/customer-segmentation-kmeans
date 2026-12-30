# Customer Segmentation using K-Means & Streamlit

An unsupervised Machine Learning web application that segments customers using K-Means clustering, feature scaling, Elbow & Silhouette evaluation, cluster profiling, and an interactive Streamlit dashboard.

## Features
- Data cleaning, missing-value imputation, and identifier removal
- Feature scaling (`StandardScaler` / `RobustScaler`) for distance-based clustering
- Optimal cluster selection using Elbow Method and Silhouette Score
- Cluster profiling and business segment labeling
- 2D PCA visualization and interactive Streamlit UI

## Dashboard Preview
![Customer Segmentation Dashboard](dashboard.png)

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
