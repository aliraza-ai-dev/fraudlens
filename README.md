# FraudLens | Wallet payment review

[Interactive dashboard](https://alirazaml.me/demos/fraudlens/) · [Portfolio case study](https://alirazaml.me/#/projects/fraudlens)
**Ali Raza** · Applied classification · Synthetic PKR transactions

Which 20 out of 1,000 daily payments should an analyst review? I used a fixed review budget to compare ranking strategies. Simply reviewing the largest payments missed smaller transactions that were unusually large for the sender.

## Explore in two minutes
Open [web/index.html](web/index.html) locally with replay.js beside it. Inspect payment 50060 on day 51. It was 6.36 times the wallet's prior average. Then select day 52, filter to missed fraud and inspect 51016. Move the capacity from 20 to 40 to see the trade-off. The page reads precomputed scores locally. No credentials or network needed.

## Backtest
60,000 generated payments, 1,500 possible wallet IDs, seed 42. Train days 1–40, select on 41–50, evaluate once on 51–60. No retraining on validation. Daily descending scores, ties by transaction ID. Optimize validation fraud count at fixed capacity with average precision as tiebreaker. XGBoost found 92 versus 90 each for random forest and logistic regression. This small difference needs more windows.

| Test policy | Reviews | Fraud found / 170 | False alerts | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Largest payments | 200 | 33 | 167 | 16.5% | 19.4% |
| XGBoost | 200 | 86 | 114 | 43% | 50.6% |
| XGBoost, double capacity (sensitivity only) | 400 | 111 | 289 | 27.75% | 65.3% |

Test average precision 0.4912. The reference policy missed 84 frauds. A second shift added 25 detections for 175 additional legitimate reviews. Captured fraud value is simulated exposure, never realized savings.

## Reproduce
Use Python 3.12 on Linux x86-64. Create a virtual environment and run from this directory. For platforms without a matching xgboost-cpu wheel use xgboost of the same version. The included notebook is self-contained given its Python dependencies.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python train.py
    python -m unittest -v
    python -m uvicorn api:app

Open http://127.0.0.1:8000/docs or POST to /score with this JSON:

    {"amount":6890.69,"prior_mean":1083.21,"prior_count":44,"new_device":1,"new_payee":1,"night":1}

Expected score about 0.9374. Scores are uncalibrated. The six TreeSHAP contributions plus the base margin reproduce the score after sigmoid. The API doesn't assign a batch rank. Omit prior_mean for a first payment. Use only synthetic inputs. Local Docker alternative:

    docker build -t fraudlens .
    docker run --rm -p 127.0.0.1:8000:8000 fraudlens

## Map
- transactions.py generates flags and builds earlier-only averages. Within a day tx defines order. New wallets get ratio 1 and history count 0. Prior labels are never features.
- models.py trains candidates, ranks, evaluates and explains. train.py writes output/ and web/replay.js. Export stops if a different model wins.
- database.py optionally loads output/test.csv into a dedicated PostgreSQL demo database. Set DATABASE_URL outside version control and run python database.py. monitor.sql reports daily outcomes at the reference budget. Use a fresh demo database if changing the generator.
- test_project.py checks history, ties, replay totals, API validation and contribution consistency.

## Limits
The generator samples fraud first and deliberately changes feature distributions given that label. The model learns those assumptions. No customer records or country-specific fraud rates were used. The scenario assumes complete labels, immediate access to earlier payments, and stable patterns. Real pilots would need authorized data, trusted server-side history, delayed-label validation, review of subgroup errors, security controls and monitored shadow deployment. Never use this demo for automatic blocking.

![Review queue and local explanations](preview.png)
