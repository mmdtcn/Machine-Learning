from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt

# Generate a non-linearly separable dataset
X, y = make_moons(n_samples=50, noise=0.1, random_state=42)

# Perform hierarchical clustering
Z = linkage(X, method='ward')

plt.figure(figsize=(10, 5))
dendrogram(Z)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()