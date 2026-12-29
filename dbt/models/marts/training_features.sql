{{ config(alias='TRAINING_FEATURES') }}

-- Only origins whose next seven days have all been observed can be used for training.
select *
from {{ ref('daily_demand_features') }}
where LABEL_AVAILABLE
