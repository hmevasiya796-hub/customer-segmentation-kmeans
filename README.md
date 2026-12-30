# Customer Segmentation using K-Means

Unsupervised customer segmentation pipeline built with Python, `scikit-learn`, `pandas`, and `joblib` using RFM-style behavioral features (`recency_days`, `frequency`, `monetary`, `avg_order_value`).

## What the Script Does
1. Loads `customer_segmentation_dataset.csv` and drops `customer_id`.
2. Standardizes features with `StandardScaler`.
3. Plots the Elbow curve for `k = 1` to `10` (`n_init=10`, `random_state=42`).
4. Fits the final `KMeans(n_clusters=4, random_state=42, n_init=10)` model and assigns `Customer_segment`.
5. Evaluates Silhouette Scores on scaled features for `k = 2` to `7` (`n_init=20`).
6. Computes cluster-wise means for `recency_days`, `frequency`, `monetary`, and `avg_order_value`.
7. Maps clusters into `customer_category`:
   - `0`: Exclusive buyer
   - `1`: Premium buyer
   - `2`: normal buyer
   - `3`: reguler buyer
8. Exports `customer_segmentation_cluster.csv`, `customer_segment_model.pkl`, and `scaler.pkl`.

## Dashboard Preview
![Customer Segmentation Dashboard](dashboard.png)

## Project Files
```text
customer-segmentation-kmeans/
├── dashboard.png
├── customer_segmentation_dataset.csv
├── customer_segmentation_cluster.csv
├── customer_segment_model.pkl
├── scaler.pkl
├── train.py
└── README.md
