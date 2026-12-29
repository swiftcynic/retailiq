{% test unique_key(model, columns) %}
select {{ columns | join(', ') }}, count(*) as ROWS_FOUND
from {{ model }}
group by {{ columns | join(', ') }}
having count(*) > 1
{% endtest %}
