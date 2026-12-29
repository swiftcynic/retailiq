{{ config(alias='DAILY_SALES') }}

select
    ITEM_ID,
    STORE_ID,
    SALE_DATE,
    sum(UNITS_SOLD) as UNITS_SOLD
from {{ source('raw', 'DAILY_SALES') }}
group by ITEM_ID, STORE_ID, SALE_DATE
