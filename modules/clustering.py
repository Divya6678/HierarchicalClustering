from sklearn.cluster import AgglomerativeClustering


def train_hierarchical(data, n_clusters):

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    labels = model.fit_predict(data)

    return labels