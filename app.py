import streamlit as st
import pandas as pd

from modules.data_loader import load_data

from modules.preprocessing import (
    handle_missing_values,
    encode_features,
    scale_features
)

from modules.clustering import (
    train_hierarchical
)

from modules.evaluation import (
    calculate_silhouette
)

from modules.visualization import (
    plot_dendrogram,
    plot_pca_clusters,
    plot_cluster_distribution
)

st.set_page_config(
    page_title="Hierarchical Clustering",
    layout="wide"
)

st.title(
    "Hierarchical Clustering Dashboard"
)

uploaded_file = st.file_uploader(
    "Upload Mall Customers Dataset",
    type=["csv"]
)

if uploaded_file:

    df = load_data(
        uploaded_file
    )

    st.header(
        "Dataset Preview"
    )

    st.dataframe(
        df.head()
    )

    # preprocessing

    df = handle_missing_values(df)

    df = encode_features(df)

    features = st.multiselect(
        "Select Features",
        df.columns,
        default=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    )

    if len(features) >= 2:

        X = df[features]

        X_scaled = scale_features(X)

        st.header(
            "Dendrogram"
        )

        st.pyplot(
            plot_dendrogram(
                X_scaled
            )
        )

        clusters = st.slider(
            "Number of Clusters",
            2,
            10,
            5
        )

        labels = train_hierarchical(
            X_scaled,
            clusters
        )

        df["Cluster"] = labels

        score = calculate_silhouette(
            X_scaled,
            labels
        )

        st.metric(
            "Silhouette Score",
            round(score, 4)
        )

        st.plotly_chart(
            plot_pca_clusters(
                X_scaled,
                labels
            ),
            use_container_width=True
        )

        st.plotly_chart(
            plot_cluster_distribution(
                df
            ),
            use_container_width=True
        )

        st.header(
            "Cluster Profile"
        )

        st.dataframe(
            df.groupby(
                "Cluster"
            ).mean(
                numeric_only=True
            )
        )

        csv = df.to_csv(
            index=False
        ).encode(
            "utf-8"
        )

        st.download_button(
            "Download Results",
            csv,
            "hierarchical_clusters.csv",
            "text/csv"
        )