-- Monthly purchase cohort retention.
-- Runnable in DuckDB (local), Databricks SQL and Spark SQL with minor date function changes.
-- Input table: events(event_time TIMESTAMP, event_type VARCHAR, user_id BIGINT, user_session VARCHAR, ...)

WITH first_purchase AS (
    SELECT
        user_id,
        MIN(date_trunc('month', event_time)) AS cohort_month
    FROM events
    WHERE event_type = 'purchase'
    GROUP BY user_id
),
cohort_sizes AS (
    SELECT
        cohort_month,
        COUNT(*) AS cohort_size
    FROM first_purchase
    GROUP BY cohort_month
),
activity AS (
    SELECT
        f.cohort_month,
        date_diff('month', f.cohort_month, date_trunc('month', e.event_time)) AS month_offset,
        COUNT(DISTINCT e.user_id) AS retained_users
    FROM first_purchase AS f
    JOIN events AS e
      ON e.user_id = f.user_id
     AND e.event_type = 'purchase'
    GROUP BY 1, 2
)
SELECT
    a.cohort_month,
    a.month_offset,
    a.retained_users,
    c.cohort_size,
    ROUND(a.retained_users * 1.0 / c.cohort_size, 4) AS retention_rate
FROM activity AS a
JOIN cohort_sizes AS c USING (cohort_month)
ORDER BY a.cohort_month, a.month_offset;
