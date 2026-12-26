"""Synthetic wallet with overlapping legitimate and fraudulent activity."""
import numpy as np
import pandas as pd


def simulate(seed=42, days=60, daily=1000):
    rng = np.random.default_rng(seed)
    n = days * daily
    typical = rng.lognormal(7.5, .7, 1500)
    wallet = rng.integers(len(typical), size=n)
    day = np.repeat(np.arange(1, days + 1), daily)
    fraud = rng.random(n) < .016
    # Some fraud looks ordinary. Some legitimate payments are unusual.
    unusual = rng.random(n) < np.where(fraud, .80, .045)
    new_device = rng.random(n) < np.where(fraud, .63, .055)
    new_payee = rng.random(n) < np.where(fraud, .79, .21)
    night = rng.random(n) < np.where(fraud, .42, .09)
    amount = typical[wallet] * rng.lognormal(1.55 * unusual, .75)
    return pd.DataFrame(dict(tx=np.arange(1, n+1), day=day, wallet=wallet,
        amount=amount.round(2), new_device=new_device.astype(int),
        new_payee=new_payee.astype(int), night=night.astype(int),
        fraud=fraud.astype(int)))


def features(raw):
    data = raw.sort_values(['day', 'tx']).copy()
    history = data.groupby('wallet').amount
    count = history.cumcount()
    data['prior_mean'] = (history.cumsum() - data.amount) / count.replace(0, np.nan)
    data['ratio'] = (data.amount / data.prior_mean).fillna(1)
    data['prior_count'] = count
    return data


FIELDS = ['amount', 'ratio', 'prior_count', 'new_device', 'new_payee', 'night']
