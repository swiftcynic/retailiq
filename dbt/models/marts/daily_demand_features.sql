{{ config(alias='DAILY_DEMAND_FEATURES') }}

-- Every row is a forecast origin, meaning the end of a completed sales day.
-- Features look only at that day and earlier. The target looks only at the next seven days.
{% set series = 'partition by ITEM_ID, STORE_ID order by SALE_DATE' %}
{% set last_7 = series ~ ' rows between 6 preceding and current row' %}
{% set last_28 = series ~ ' rows between 27 preceding and current row' %}
{% set next_7 = series ~ ' rows between 1 following and 7 following' %}

with ordered as (
    select
        ITEM_ID,
        STORE_ID,
        SALE_DATE as AS_OF_DATE,
        UNITS_SOLD,
        count(*) over ({{ last_28 }}) as HIST_DAYS_28,
        min(SALE_DATE) over ({{ last_28 }}) as HIST_START_DATE,
        {% for days in [1, 7, 14, 28] -%}
        lag(UNITS_SOLD, {{ days }}) over ({{ series }}) as LAG_{{ days }},
        {% endfor -%}
        avg(UNITS_SOLD) over ({{ last_7 }}) as AVG_7,
        avg(UNITS_SOLD) over ({{ last_28 }}) as AVG_28,
        stddev_samp(UNITS_SOLD) over ({{ last_28 }}) as STDDEV_28,
        count(*) over ({{ next_7 }}) as FUTURE_DAYS_7,
        max(SALE_DATE) over ({{ next_7 }}) as TARGET_END_DATE,
        sum(UNITS_SOLD) over ({{ next_7 }}) as TARGET_NEXT_7D
    from {{ ref('stg_daily_sales') }}
)

select
    ITEM_ID,
    STORE_ID,
    AS_OF_DATE,
    UNITS_SOLD,
    LAG_1,
    LAG_7,
    LAG_14,
    LAG_28,
    AVG_7,
    AVG_28,
    STDDEV_28,
    {{ iso_day_of_week('AS_OF_DATE') }} as DAY_OF_WEEK,
    extract(month from AS_OF_DATE) as MONTH_OF_YEAR,
    TARGET_NEXT_7D,
    coalesce(
        FUTURE_DAYS_7 = 7
        and {{ dbt.datediff('AS_OF_DATE', 'TARGET_END_DATE', 'day') }} = 7,
        false
    ) as LABEL_AVAILABLE
from ordered
-- A gap in the calendar would make "7 days ago" mean something else, so those origins are dropped.
where HIST_DAYS_28 = 28
    and {{ dbt.datediff('HIST_START_DATE', 'AS_OF_DATE', 'day') }} = 27
