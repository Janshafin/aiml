import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv('Mall_Customers.csv')
X = df.iloc[:, [3, 4]].values     # Annual Income, Spending Score

# Elbow method
wcss = []
for k in range(1, 11):
    wcss.append(KMeans(n_clusters=k, random_state=0).fit(X).inertia_)
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel('Number of clusters (k)'); plt.ylabel('WCSS'); plt.title('Elbow Method')
plt.show()

# K-Means with k = 5 (from the elbow)
km = KMeans(n_clusters=5, random_state=0)
labels = km.fit_predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], c='red', marker='X', s=200)
plt.xlabel('Annual Income'); plt.ylabel('Spending Score'); plt.title('K-Means Clusters')
plt.show()
