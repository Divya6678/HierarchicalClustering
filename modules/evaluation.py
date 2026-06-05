from sklearn.metrics import silhouette_score


def calculate_silhouette(data, labels):

    return silhouette_score(
        data,
        labels
    )