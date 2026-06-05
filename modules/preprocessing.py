import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


def handle_missing_values(df):

    numeric_cols = df.select_dtypes(
        include=["number"]
    ).columns

    categorical_cols = df.select_dtypes(
        exclude=["number"]
    ).columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].mean())

    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_features(df):

    encoder = LabelEncoder()

    for col in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        df[col] = encoder.fit_transform(df[col])

    return df


def scale_features(df):

    scaler = StandardScaler()

    return scaler.fit_transform(df)