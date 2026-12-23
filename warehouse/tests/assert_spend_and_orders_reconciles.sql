-- spend_and_orders must hold every dollar of spend and every order exactly once, and CAC over
-- CPA must equal orders per customer. That last identity is what the old CAC broke: it added
-- up daily distinct counts, so the ratio came out at 1.00 when orders per customer was 1.41.
with stacked as (
    select
        round(sum(spend_usd), 2)                     as spend,
        count(transaction_id)                        as orders,
        count(distinct customer_id)                  as customers,
        sum(spend_usd) / count(distinct customer_id) as cac
    from {{ ref('spend_and_orders') }}
),
daily as (
    select
        round(sum(spend_usd), 2)           as spend,
        sum(transactions)                  as orders,
        sum(spend_usd) / sum(transactions) as cpa
    from {{ ref('campaign_performance_daily') }}
),
ltv as (select count(*) as customers from {{ ref('customer_ltv') }})
select
    stacked.spend as stacked_spend, daily.spend as daily_spend,
    stacked.orders as stacked_orders, daily.orders as daily_orders,
    stacked.customers as stacked_customers, ltv.customers as ltv_customers,
    stacked.cac, daily.cpa
from stacked cross join daily cross join ltv
where abs(stacked.spend - daily.spend) > 0.01
   or stacked.orders <> daily.orders
   or stacked.customers <> ltv.customers
   or abs(stacked.cac / daily.cpa - stacked.orders * 1.0 / ltv.customers) > 0.000001
