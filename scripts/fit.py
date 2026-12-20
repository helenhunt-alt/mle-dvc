import os

import joblib
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from category_encoders import CatBoostEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def fit_model():
    """Обучает и сохраняет базовый пайплайн классификации."""
    with open('params.yaml', 'r') as fd:
        params = yaml.safe_load(fd)

    data = pd.read_csv('data/initial_data.csv')

    X = data.drop(
        columns=['id', 'begin_date', 'end_date', params['target_col']]
    )
    y = data[params['target_col']]

    cat_features = X.select_dtypes(include='object')
    potential_binary_features = cat_features.nunique() == 2

    binary_cat_features = cat_features.loc[:, potential_binary_features]
    other_cat_features = cat_features.loc[:, ~potential_binary_features]
    num_features = X.select_dtypes(['float'])

    preprocessor = ColumnTransformer(
        [
            (
                'binary',
                OneHotEncoder(drop=params['one_hot_drop']),
                binary_cat_features.columns.tolist()
            ),
            (
                'cat',
                CatBoostEncoder(return_df=False),
                other_cat_features.columns.tolist()
            ),
            (
                'num',
                StandardScaler(),
                num_features.columns.tolist()
            )
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )

    model = CatBoostClassifier(
        auto_class_weights=params['auto_class_weights']
    )

    pipeline = Pipeline(
        [
            ('preprocessor', preprocessor),
            ('model', model)
        ]
    )

    pipeline.fit(X, y)

    os.makedirs('models', exist_ok=True)

    with open('models/fitted_model.pkl', 'wb') as fd:
        joblib.dump(pipeline, fd)


if __name__ == '__main__':
    fit_model()
