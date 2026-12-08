-- Daily features per ticker: return, moving averages, volatility and drawdown.
-- Windows count rows (trading days), and a feature stays null until it has a full window.
with prices as (
    select ticker, trade_date, close, adj_close, volume
    from {{ ref('stg_prices') }}
),

returns as (
    select
        *,
        adj_close / lag(adj_close) over by_day - 1 as daily_return,
        row_number() over by_day as day_number
    from prices
    window by_day as (partition by ticker order by trade_date)
)

select
    ticker,
    trade_date,
    close,
    adj_close,
    volume,
    daily_return,
    case when day_number >= 50 then avg(adj_close) over last_50 end as sma_50,
    case when day_number >= 200 then avg(adj_close) over last_200 end as sma_200,
    case when day_number >= 21
        then stddev_samp(daily_return) over last_20 * sqrt(252) end as volatility_20d,
    max(adj_close) over to_date as peak_adj_close,
    adj_close / max(adj_close) over to_date - 1 as drawdown
from returns
window
    last_20 as (partition by ticker order by trade_date rows between 19 preceding and current row),
    last_50 as (partition by ticker order by trade_date rows between 49 preceding and current row),
    last_200 as (partition by ticker order by trade_date rows between 199 preceding and current row),
    to_date as (partition by ticker order by trade_date rows between unbounded preceding and current row)
