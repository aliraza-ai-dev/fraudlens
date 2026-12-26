import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from transactions import FIELDS


def candidates():
    return {
        'Logistic': make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        'Forest': RandomForestClassifier(n_estimators=100, min_samples_leaf=6,
                                         random_state=42, n_jobs=2),
        'XGBoost': xgb.XGBClassifier(n_estimators=120, max_depth=3, learning_rate=.08,
                                      random_state=42, n_jobs=2, tree_method='hist')
    }


def rank(frame, scores):
    ordered = frame.assign(score=scores).sort_values(
        ['day','score','tx'], ascending=[True,False,True])
    return ordered.assign(position=ordered.groupby('day').cumcount()+1)


def report(queue, budget=20):
    selected = queue.position <= budget
    hit = selected & queue.fraud.eq(1)
    tp = int(hit.sum())
    return dict(reviewed=int(selected.sum()), caught=tp, false_alerts=int(selected.sum())-tp,
                missed=int(queue.fraud.sum())-tp, precision=tp/max(1,int(selected.sum())),
                recall=tp/max(1,int(queue.fraud.sum())),
                flagged_fraud_amount=round(float(queue.loc[hit,'amount'].sum()),2))


def compare(train, valid):
    models = candidates()
    rows = []
    for name, model in models.items():
        model.fit(train[FIELDS], train.fraud)
        scores = model.predict_proba(valid[FIELDS])[:,1]
        rows.append(dict(model=name, AP=average_precision_score(valid.fraud, scores),
                         **report(rank(valid, scores))))
    board = pd.DataFrame(rows).sort_values(['caught','AP'], ascending=False)
    return board, models


def explain(model, frame):
    matrix = xgb.DMatrix(frame[FIELDS])
    contributions = model.get_booster().predict(matrix, pred_contribs=True)
    return pd.DataFrame(contributions, columns=FIELDS+['base'], index=frame.index)
