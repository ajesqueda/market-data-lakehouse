select ticker, concept, unit, period_start, period_end, value, filed
from {{ source('lake', 'fundamentals') }}
