# Implementation-of-K-Means-Clustering-for-Customer-Segmentation

## AIM:
To write a program to implement the K Means Clustering for Customer Segmentation.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import required libraries

2. Load the dataset (Mall_Customers.csv)

3. Check dataset info,Check for missing values

4. Select features: Annual Income and Spending Score

5. Standardize the selected features

6. Apply Elbow method for k = 1 to 10 and Plot

7. Apply Silhouette Score for k = 2 to 10 and Plot 

8. Fit K-Means model

9. Predict cluster labels and add cluster labels to the dataset

10.Compute cluster centers

11. Visualize clusters using scatter plot

## Program:
```
/*
Program to implement the K Means Clustering for Customer Segmentation.
Developed by: Imesh Karthick P R
RegisterNumber: 212225060092  
*/

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")
df = pd.read_csv("Mall_Customers.csv") 
print("Dataset Loaded Successfully!")
print("Shape:", df.shape)
display(df.head())
print("\nDataset Info:")
display(df.info())
print("\nMissing Values:")
display(df.isnull().sum())
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

print("\nFeatures Used:", features)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
inertia = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(6,4))
plt.plot(K_range, inertia, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia / SSE")
plt.title("Elbow Method")
plt.grid(True)
plt.show()
sil_scores = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil_scores.append(silhouette_score(X_scaled, labels))

plt.figure(figsize=(6,4))
plt.plot(range(2, 11), sil_scores, marker='o', color="orange")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Method")
plt.grid(True)
plt.show()
k_final = 5
kmeans = KMeans(n_clusters=k_final, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)

df["Cluster"] = cluster_labels
print("\nCluster Counts:")
print(df["Cluster"].value_counts())
centers_scaled = kmeans.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)

centers_df = pd.DataFrame(centers_original, columns=features)
centers_df["Cluster"] = range(k_final)

print("\nCluster Centers (Original Values):")
display(centers_df.round(2))
plt.figure(figsize=(8,6))
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="tab10",
    s=70
)
plt.scatter(
    centers_df["Annual Income (k$)"],
    centers_df["Spending Score (1-100)"],
    s=250,
    c="black",
    marker="X",
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means (k=5)")
plt.legend()
plt.grid(True)
plt.show()

```

## Output:
<img width="701" height="680" alt="image" src="https://github.com/user-attachments/assets/46821734-ef1e-4747-88e7-765001fa5912" />
<img width="657" height="425" alt="image" src="https://github.com/user-attachments/assets/8d39881d-c6ee-4fe8-9b28-3aceb4699f2b" />
<img width="616" height="520" alt="image" src="https://github.com/user-attachments/assets/20f9ae1e-5296-4ec2-a600-fad7cd381b77" />
<img width="933" height="708" alt="image" src="https://github.com/user-attachments/assets/55816a22-a640-4a2a-b17c-19e067fb21e6" />



## Result:
Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
