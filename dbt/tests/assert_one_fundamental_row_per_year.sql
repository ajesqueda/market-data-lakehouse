select ticker, fiscal_year, count(*) as n
from {{ ref('gold_fundamentals_annual') }}
group by all
having count(*) > 1
