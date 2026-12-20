-- One row per ticker and day: what a model may know that evening, and what happened next.
-- Features use only that day's close and earlier. Macro values come from the month
-- BEFORE, because monthly numbers are published after the month ends.
-- Label: did the ticker beat the benchmark over the next `ml_horizon` trading days?
-- It stays null for the most recent days, whose future isn't known yet.
with px as (
    select
        ticker,
        trade_date,
        adj_close,
        sma_50,
        sma_200,
        volatility_20d,
        ln(adj_close / lag(adj_close, 5) over by_day) as log_ret_5d,
        ln(adj_close / lag(adj_close, 21) over by_day) as log_ret_21d,
        ln(adj_close / lag(adj_close, 63) over by_day) as log_ret_63d,
        ln(adj_close / lag(adj_close, 252) over by_day) as log_ret_252d,
        adj_close / max(adj_close) over (partition by ticker order by trade_date
                                         rows between 251 preceding and current row) - 1
            as drawdown_1y,
        ln(lead(adj_close, {{ var('ml_horizon') }}) over by_day / adj_close) as fwd_log_ret
    from {{ ref('gold_price_features') }}
    window by_day as (partition by ticker order by trade_date)
),

bench as (
    select trade_date, log_ret_63d as bench_log_ret_63d, fwd_log_ret as bench_fwd_log_ret
    from px where ticker = '{{ var("benchmark") }}'
),

macro as (
    select month + interval 1 month as usable_from, spread_10y_2y, vix, fed_funds_rate
    from {{ ref('gold_macro_monthly') }}
)

select
    px.ticker,
    px.trade_date,
    px.log_ret_5d,
    px.log_ret_21d,
    px.log_ret_63d,
    px.log_ret_252d,
    px.log_ret_63d - bench.bench_log_ret_63d as rel_log_ret_63d,
    px.adj_close / px.sma_50 - 1 as dist_sma_50,
    px.adj_close / px.sma_200 - 1 as dist_sma_200,
    px.volatility_20d,
    px.drawdown_1y,
    macro.spread_10y_2y,
    macro.vix,
    macro.fed_funds_rate,
    px.fwd_log_ret - bench.bench_fwd_log_ret as fwd_excess_log_ret,
    case when px.fwd_log_ret is not null and bench.bench_fwd_log_ret is not null
        then px.fwd_log_ret > bench.bench_fwd_log_ret end as beat_benchmark
from px
left join bench using (trade_date)
left join macro on macro.usable_from = date_trunc('month', px.trade_date)
where px.ticker <> '{{ var("benchmark") }}'
