"""Store the labeled backtest for analysis in a dedicated demo database."""
import os
from pathlib import Path
import psycopg


def load(url):
    with psycopg.connect(url) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS fraudlens_demo (
        tx bigint PRIMARY KEY, day int, wallet int, amount numeric(18,2),
        new_device int, new_payee int, night int, fraud int, prior_mean float8,
        ratio float8, prior_count int, score float8, position int)""")
        db.execute('CREATE TEMP TABLE incoming (LIKE fraudlens_demo) ON COMMIT DROP')
        with db.cursor().copy('COPY incoming FROM STDIN WITH CSV HEADER') as copy:
            copy.write(Path('output/test.csv').read_bytes())
        db.execute('''INSERT INTO fraudlens_demo SELECT * FROM incoming
                      ON CONFLICT (tx) DO UPDATE SET score=excluded.score,
                      position=excluded.position''')
        return db.execute(Path('monitor.sql').read_text()).fetchall()


if __name__ == '__main__':
    print(*load(os.environ['DATABASE_URL']), sep='\n')
