-- Rule-based Buy / Hold / Trim signal for every ticker and trading day, with the reason.
--   trim : price below its 200-day average, or more than `trim_drawdown` below its 1-year high
--   buy  : 50-day average above the 200-day (uptrend) and a positive 3-month return
--   hold : anything else (keep what you have, add nothing)
-- A signal uses only that day's close and earlier, so a backtest can act on it the next day.
with features as (
    select
        *,
        adj_close / lag(adj_close, 63) over by_day - 1 as return_3m,
        adj_close / max(adj_close) over (partition by ticker order by trade_date
                                         rows between 251 preceding and current row) - 1
            as drawdown_1y
    from {{ ref('gold_price_features') }}
    window by_day as (partition by ticker order by trade_date)
)

select
    ticker,
    trade_date,
    adj_close,
    sma_50,
    sma_200,
    return_3m,
    drawdown_1y,
    case
        when sma_200 is null or return_3m is null then 'no signal'
        when adj_close < sma_200 or drawdown_1y < {{ var('trim_drawdown') }} then 'trim'
        when sma_50 > sma_200 and return_3m > 0 then 'buy'
        else 'hold'
    end as signal,
    case
        when sma_200 is null or return_3m is null then 'not enough history'
        when adj_close < sma_200 then 'price below 200-day average'
        when drawdown_1y < {{ var('trim_drawdown') }} then 'deep fall from 1-year high'
        when sma_50 > sma_200 and return_3m > 0 then 'uptrend with 3-month momentum'
        when sma_50 <= sma_200 then 'above 200-day but 50-day not yet above it'
        else '3-month return not positive'
    end as reason
from features
