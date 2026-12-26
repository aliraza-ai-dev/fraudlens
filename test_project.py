import unittest
from fastapi.testclient import TestClient
from api import app
from models import *
from transactions import simulate, features

client = TestClient(app)
sample = dict(amount=6890.69, prior_count=44, prior_mean=1083.21, new_payee=1, new_device=1, night=1)


class Checks(unittest.TestCase):
    def test_first(self):
        d = features(simulate(days=3))
        self.assertTrue((d[d.prior_count==0].ratio==1).all())

    def test_history(self):
        d = simulate(days=4)
        pd.testing.assert_frame_equal(features(d).iloc[:2000], features(d.iloc[:2000]))

    def test_ties(self):
        q = rank(simulate(days=2, daily=3), .2)
        self.assertEqual(q.position.tolist(), [1,2,3,1,2,3])

    def test_no_target(self):
        self.assertTrue(set(FIELDS).isdisjoint({'fraud','wallet','tx','day'}))

    def test_replay(self):
        q = pd.read_csv('output/test.csv')
        self.assertEqual(report(q)['caught'], 86)
        self.assertEqual(report(rank(q,q.amount))['caught'],33)

    def test_score(self):
        s = client.post('/score',json=sample).json()
        z = sum(s['log_odds_contributions'].values())
        self.assertAlmostEqual(1/(1+np.exp(-z)), s['ranking_score'], places=5)
        self.assertAlmostEqual(s['ranking_score'], .937417, places=5)

    def test_validation(self):
        for bad in [dict(amount=-1),dict(prior_mean=None),dict(fraud=1)]:
            self.assertEqual(client.post('/score',json=sample|bad).status_code,422)
