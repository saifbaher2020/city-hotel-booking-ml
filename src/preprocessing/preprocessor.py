"""Shared numerical and categorical preprocessing; no fitting or file I/O at import."""
import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def create_preprocessor(numerical_columns, categorical_columns):
    numerical = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('scaler', StandardScaler()),
    ])
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown', keep_empty_features=True)),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=True)),
    ])
    return ColumnTransformer([
        ('numerical', numerical, numerical_columns),
        ('categorical', categorical, categorical_columns),
    ], sparse_threshold=1.0)


def finite(matrix):
    return np.isfinite(matrix.data if sparse.issparse(matrix) else matrix).all()

