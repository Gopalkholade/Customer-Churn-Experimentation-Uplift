-- Session funnel: view -> cart -> purchase.
-- Runnable in DuckDB (local), Databricks SQL and Spark SQL with minor syntax changes.
-- Input table: events(event_time TIMESTAMP, event_type VARCHAR, user_id BIGINT, user_session VARCHAR, ...)

WITH sessions AS (
    SELECT
        user_session,
        MAX(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS viewed,
        MAX(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carted,
        MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchased
    FROM events
    WHERE user_session IS NOT NULL
    GROUP BY user_session
),
steps AS (
    SELECT '1_view' AS step, 1 AS step_order, COUNT(*) AS sessions
    FROM sessions
    WHERE viewed = 1

    UNION ALL

    SELECT '2_cart', 2, COUNT(*)
    FROM sessions
    WHERE viewed = 1 AND carted = 1

    UNION ALL

    SELECT '3_purchase', 3, COUNT(*)
    FROM sessions
    WHERE viewed = 1 AND carted = 1 AND purchased = 1
)
SELECT
    step,
    step_order,
    sessions,
    ROUND(
        sessions * 1.0 / FIRST_VALUE(sessions) OVER (ORDER BY step_order),
        4
    ) AS step_conversion,
    ROUND(
        sessions * 1.0 / MAX(CASE WHEN step_order = 1 THEN sessions END) OVER (),
        4
    ) AS overall_conversion
FROM steps
ORDER BY step_order;
