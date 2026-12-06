
-- Q1: Total successful recharge revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM plans p
JOIN subscribers s
    ON p.plan_id = s.plan_id
JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2: Subscribers who never made a successful recharge
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3: Subscriber revenue rankings within each city
WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_revenue_inr
    FROM subscribers s
    JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(r.status) = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked_subscribers AS (
    SELECT
        subscriber_id,
        city,
        total_revenue_inr,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_revenue_inr DESC
        ) AS revenue_rank,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_revenue_inr DESC
        ) AS dense_revenue_rank,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_revenue_inr DESC, subscriber_id
        ) AS row_num
    FROM subscriber_revenue
)
SELECT *
FROM ranked_subscribers
ORDER BY city, revenue_rank, subscriber_id;


-- Q4: Running total of successful recharges for TP00010
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
