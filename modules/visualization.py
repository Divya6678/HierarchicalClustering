from scipy.cluster.hierarchy import dendrogram
from scipy.cluster.hierarchy import linkage

import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.decomposition import PCA
import pandas as pd


def plot_dendrogram(data):

    linkage_matrix = linkage(
        data,
        method="ward"
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    dendrogram(linkage_matrix)

    ax.set_title(
        "Hierarchical Dendrogram"
    )

    ax.set_xlabel("Customers")
    ax.set_ylabel("Distance")

    return fig


def plot_pca_clusters(data, labels):

    pca = PCA(
        n_components=2
    )

    components = pca.fit_transform(data)

    pca_df = pd.DataFrame({
        "PC1": components[:, 0],
        "PC2": components[:, 1],
        "Cluster": labels.astype(str)
    })

    fig = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        title="Hierarchical Clusters"
    )

    return fig


def plot_cluster_distribution(df):

    cluster_df = (
        df["Cluster"]
        .value_counts()
        .reset_index()
    )

    cluster_df.columns = [
        "Cluster",
        "Count"
    ]

    fig = px.bar(
        cluster_df,
        x="Cluster",
        y="Count",
        color="Cluster",
        title="Cluster Distribution"
    )

    return fig