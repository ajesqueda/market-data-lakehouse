-- Latest picture of every ticker: trailing returns, trend, risk, and the 1-year return
-- against the benchmark (var `benchmark`, SPY by default).
with features as (
    select
        *,
        adj_close / lag(adj_close, 21) over by_day - 1 as return_1m,
        adj_close / lag(adj_close, 63) over by_day - 1 as return_3m,
        adj_close / lag(adj_close, 252) over by_day - 1 as return_1y,
        min(drawdown) over (partition by ticker order by trade_date
                            rows between 251 preceding and current row) as max_drawdown_1y,
        row_number() over (partition by ticker order by trade_date desc) as recency
    from {{ ref('gold_price_features') }}
    window by_day as (partition by ticker order by trade_date)
),

latest as (
    select * from features where recency = 1
),

benchmark as (
    select return_1y as benchmark_return_1y from latest where ticker = '{{ var("benchmark") }}'
)

select
    latest.ticker,
    latest.trade_date as as_of,
    latest.close,
    latest.return_1m,
    latest.return_3m,
    latest.return_1y,
    latest.return_1y - benchmark.benchmark_return_1y as excess_return_1y,
    latest.volatility_20d,
    latest.drawdown,
    latest.max_drawdown_1y,
    latest.sma_50,
    latest.sma_200,
    case
        when latest.sma_200 is null then 'not enough history'
        when latest.adj_close > latest.sma_200 and latest.sma_50 > latest.sma_200 then 'uptrend'
        when latest.adj_close < latest.sma_200 and latest.sma_50 < latest.sma_200 then 'downtrend'
        else 'mixed'
    end as trend
from latest
left join benchmark on true
