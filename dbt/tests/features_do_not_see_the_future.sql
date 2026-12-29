-- Recalculates the features and the target with plain date joins instead of window functions.
-- Any row returned means a feature used the wrong days or the target overlapped its origin.
with origins as (
    select * from {{ ref('daily_demand_features') }}
),

recalculated as (
    select
        o.ITEM_ID,
        o.STORE_ID,
        o.AS_OF_DATE,
        max(case when s.SALE_DATE = {{ dbt.dateadd('day', -7, 'o.AS_OF_DATE') }} then s.UNITS_SOLD end) as LAG_7,
        avg(case when s.SALE_DATE > {{ dbt.dateadd('day', -7, 'o.AS_OF_DATE') }}
                  and s.SALE_DATE <= o.AS_OF_DATE then s.UNITS_SOLD end) as AVG_7,
        avg(case when s.SALE_DATE <= o.AS_OF_DATE then s.UNITS_SOLD end) as AVG_28,
        sum(case when s.SALE_DATE > o.AS_OF_DATE then s.UNITS_SOLD end) as TARGET_NEXT_7D
    from origins as o
    inner join {{ ref('stg_daily_sales') }} as s
        on s.ITEM_ID = o.ITEM_ID
        and s.STORE_ID = o.STORE_ID
        and s.SALE_DATE > {{ dbt.dateadd('day', -28, 'o.AS_OF_DATE') }}
        and s.SALE_DATE <= {{ dbt.dateadd('day', 7, 'o.AS_OF_DATE') }}
    group by o.ITEM_ID, o.STORE_ID, o.AS_OF_DATE
)

select o.ITEM_ID, o.STORE_ID, o.AS_OF_DATE
from origins as o
inner join recalculated as r
    on r.ITEM_ID = o.ITEM_ID
    and r.STORE_ID = o.STORE_ID
    and r.AS_OF_DATE = o.AS_OF_DATE
where o.LAG_7 <> r.LAG_7
    or abs(o.AVG_7 - r.AVG_7) > 0.001
    or abs(o.AVG_28 - r.AVG_28) > 0.001
    or (o.LABEL_AVAILABLE and o.TARGET_NEXT_7D <> r.TARGET_NEXT_7D)
