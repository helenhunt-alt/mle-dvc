import json
import os

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_validate


def evaluate_model():
    """Оценивает качество модели и сохраняет результаты кросс-валидации."""
    with open('params.yaml', 'r') as fd:
        params = yaml.safe_load(fd)

    data = pd.read_csv('data/initial_data.csv')

    X = data.drop(
        columns=['id', 'begin_date', 'end_date', params['target_col']]
    )
    y = data[params['target_col']]

    with open('models/fitted_model.pkl', 'rb') as fd:
        pipeline = joblib.load(fd)

    cv_strategy = StratifiedKFold(n_splits=params['n_splits'])

    cv_res = cross_validate(
        pipeline,
        X,
        y,
        cv=cv_strategy,
        n_jobs=params['n_jobs'],
        scoring=params['metrics']
    )

    for key, value in cv_res.items():
        cv_res[key] = round(value.mean(), 3)

    os.makedirs('cv_results', exist_ok=True)

    with open('cv_results/cv_res.json', 'w') as fd:
        json.dump(cv_res, fd)


if __name__ == '__main__':
    evaluate_model()
