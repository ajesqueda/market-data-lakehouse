select ticker, trade_date, count(*) as n
from {{ ref('stg_prices') }}
group by all
having count(*) > 1
