-- Replay once outcomes have matured. Each row represents one day.
SELECT day, count(*) AS payments, sum(fraud) AS actual,
       sum(fraud) FILTER (WHERE position <= 20) AS caught,
       avg(fraud) FILTER (WHERE position <= 20) AS precision_at_20,
       avg(score) AS mean_score
FROM fraudlens_demo GROUP BY day ORDER BY day;
