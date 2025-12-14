# kmeans_clustering.py
"""
Customer Segmentation using K-Means Clustering
Project 3: Unsupervised Learning
Author: Ahmad Raza
"""

# -----------------------------
# STEP 1: Import Libraries
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib

# -----------------------------
# STEP 2: Load Dataset
# -----------------------------
data = pd.read_csv('../data/mall_customers.csv')
print("Dataset Loaded Successfully:")
print(data.head())

# -----------------------------
# STEP 3: EDA (Optional)
# -----------------------------
# Age vs Spending Score
sns.scatterplot(x='Age', y='Spending Score (1-100)', data=data, hue='Gender')
plt.title('Age vs Spending Score')
plt.show()

# Annual Income vs Spending Score
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=data, hue='Gender')
plt.title('Income vs Spending Score')
plt.show()

# -----------------------------
# STEP 4: Encode Gender (Optional)
# -----------------------------
# Convert categorical Gender to numerical
data['Gender_Encoded'] = LabelEncoder().fit_transform(data['Gender'])

# -----------------------------
# STEP 5: Feature Selection and Scaling
# -----------------------------
# Select features (including gender if desired)
X = data[['Age','Annual Income (k$)','Spending Score (1-100)','Gender_Encoded']]

# Scale features for K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# STEP 6: Find Optimal K
# -----------------------------
# Elbow Method
wcss = []
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(2, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

# Silhouette Scores
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f'K={k}, Silhouette Score={score:.3f}')

# -----------------------------
# STEP 7: Apply K-Means
# -----------------------------
optimal_k = 5  # Replace with the best K from above analysis
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
data['Cluster'] = clusters

# Visualize clusters using original features
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)',
                hue='Cluster', palette='Set1', data=data)
plt.title('Customer Segments (Original Features)')
plt.show()

# -----------------------------
# STEP 8: PCA for Visualization
# -----------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap='Set1', s=50)
plt.title('Customer Segments (PCA 2D)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.show()

# -----------------------------
# STEP 9: Save Trained K-Means Model
# -----------------------------
joblib.dump(kmeans, '../models/kmeans_model.pkl')
print("Trained K-Means model saved as 'kmeans_model.pkl'")

# -----------------------------
# STEP 10: Business Insights
# -----------------------------
# Analyze each cluster
for i in range(optimal_k):
    print(f"Cluster {i}:")
    print(data[data['Cluster']==i][['Age','Annual Income (k$)','Spending Score (1-100)','Gender']].describe())
    print("\n")

# Save insights to a text file
with open('../reports/cluster_insights.txt', 'w') as f:
    for i in range(optimal_k):
        f.write(f"Cluster {i}:\n")
        f.write(str(data[data['Cluster']==i][['Age','Annual Income (k$)','Spending Score (1-100)','Gender']].describe()))
        f.write("\n\n")
print("Cluster insights saved to 'cluster_insights.txt'")

# -----------------------------
# END OF SCRIPT
# -----------------------------
