"""Run from repository root. Keep labels out of the model input."""
from pathlib import Path
import json
from transactions import simulate, features, FIELDS
from models import compare, rank, report, explain
from sklearn.metrics import average_precision_score


def run():
    raw = simulate()
    data = features(raw)
    train = data[data.day <= 40]
    valid = data[data.day.between(41, 50)]
    test = data[data.day > 50]
    board, models = compare(train, valid)
    print(board.to_string(index=False))
    if board.iloc[0].model != 'XGBoost':
        raise RuntimeError('Validation winner changed. Review the model export before shipping.')
    model = models['XGBoost']
    scores = model.predict_proba(test[FIELDS])[:, 1]
    queue = rank(test, scores)
    baseline = rank(test, test.amount)
    summary = dict(test_AP=float(average_precision_score(test.fraud, scores)),
                   amount_only=report(baseline), model=report(queue))
    print(summary)
    out = Path('output')
    out.mkdir(exist_ok=True)
    model.save_model(out/'risk.json')
    board.to_csv(out/'validation.csv', index=False)
    (out/'metrics.json').write_text(json.dumps(summary, indent=2))
    queue.to_csv(out/'test.csv', index=False)
    impact = explain(model, queue)
    view = queue[['tx','day','wallet','amount','ratio','prior_count','new_device',
                  'new_payee','night','score','fraud','position']].copy()
    view['impact'] = impact[FIELDS].round(4).values.tolist()
    Path('web/replay.js').write_text('const rows='+view.to_json(orient='records')+';')


if __name__ == '__main__':
    run()
