{{ config(materialized='table') }}

-- Grain: one row per (event_date, campaign_name) of ad spend, PLUS one row per order.
--
-- Two row types in one table, on purpose. Cost per customer needs total spend and a DISTINCT
-- count of customers over whatever period and grouping the question asks for. A daily mart
-- cannot supply the second: once customers are counted per day, the same person buying on
-- three days is three, and no later step can undo it (docs/AUDIT.md, R11-2). Joining spend to
-- orders fans the spend out. Stacking them does neither:
--
--     sum(spend_usd) / count(distinct customer_id)
--
-- is right at every grain, because spend rows have no customer and order rows have no spend.

select
    'spend'                  as row_type,
    event_date,
    campaign_name,
    channel,
    spend_usd,
    cast(null as varchar)    as transaction_id,
    cast(null as varchar)    as customer_id
from {{ ref('stg_ad_performance') }}

union all

select
    'order'                  as row_type,
    s.event_date,
    s.campaign_name,
    s.channel,
    0.0                      as spend_usd,
    t.transaction_id,
    t.customer_id
from {{ ref('stg_transactions') }} t
join {{ ref('stg_sessions') }} s on s.session_id = t.session_id
