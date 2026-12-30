import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib
df = pd.read_csv('customer_segmentation_dataset.csv')
# print(df.head())

#scaling data 
sclaer = StandardScaler()
x = df.drop(columns='customer_id')
x_scaled = sclaer.fit_transform(x)

#elbow method
inertia = []
for i in range(1,11):
    model = KMeans(n_clusters=i,random_state=42,n_init=10)
    model.fit(x_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(8,6))
plt.plot(range(1,11),inertia,marker='o')
plt.xlabel('Clusters')
plt.ylabel('inertia')
plt.grid()
plt.tight_layout()
plt.xticks(range(1,11))
plt.show()

#model fit elbow method cluster = 4
model = KMeans(n_clusters=4,random_state=42,n_init=10)
df['Customer_segment'] = model.fit_predict(x_scaled) 

score = {}
for i in range(2,8):
    km = KMeans(n_clusters=i,random_state=42,n_init=20)
    labels = km.fit_predict(x_scaled)
    score[i] = silhouette_score(x_scaled,labels)
    print(f"score of k[{i}] = {score[i]}")

print(df['Customer_segment'].value_counts())

#cluster maping
prof_col = ['recency_days','frequency','monetary','avg_order_value']
cluster_summory = df.groupby('Customer_segment')[prof_col].mean()

print(cluster_summory)

map_label = {
    0:'Exclusive buyer',
    1:'Premium buyer',
    2:'normal buyer',
    3:'reguler buyer'
}

df['customer_category'] = df['Customer_segment'].map(map_label)

df.to_csv('customer_segmentation_cluster.csv',index=False)
joblib.dump(filename='customer_segment_model.pkl',value=model)
joblib.dump(filename='scaler.pkl',value=sclaer)