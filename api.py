from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator
import pandas as pd
from xgboost import XGBClassifier
from models import explain
from transactions import FIELDS

app = FastAPI(title='FraudLens | offline training demo')
model = XGBClassifier(n_jobs=1)
model.load_model('output/risk.json')


class Payment(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, strict=True)
    amount: float = Field(gt=0, le=1e10)
    prior_mean: float | None = Field(default=None, ge=.01, le=1e10)
    prior_count: int = Field(ge=0)
    new_device: Literal[0, 1]
    new_payee: Literal[0, 1]
    night: Literal[0, 1]

    @model_validator(mode='after')
    def consistent(self):
        if (self.prior_count == 0) != (self.prior_mean is None):
            raise ValueError('Provide prior_mean only for returning wallets')
        return self


@app.post('/score')
def score(p: Payment):
    values = p.model_dump()
    values['ratio'] = p.amount / p.prior_mean if p.prior_mean else 1
    x = pd.DataFrame([values])[FIELDS]
    return {'ranking_score': float(model.predict_proba(x)[0,1]),
            'log_odds_contributions': explain(model, x).iloc[0].to_dict()}
