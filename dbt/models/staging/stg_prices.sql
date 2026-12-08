-- One row per ticker and trading day. adj_close falls back to close for the rare day only
-- the backup source (unadjusted) has.
select
    ticker,
    trade_date,
    close,
    coalesce(adj_close, close) as adj_close,
    volume,
    coalesce(dividend, 0) as dividend,
    source
from {{ source('lake', 'prices_daily') }}
where close is not null and close > 0
