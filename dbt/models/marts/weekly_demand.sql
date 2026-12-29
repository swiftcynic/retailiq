{{ config(alias='WEEKLY_DEMAND') }}

select
    ITEM_ID,
    STORE_ID,
    cast({{ dbt.date_trunc('week', 'SALE_DATE') }} as date) as WEEK_START,
    sum(UNITS_SOLD) as WEEKLY_UNITS
from {{ ref('stg_daily_sales') }}
group by 1, 2, 3
