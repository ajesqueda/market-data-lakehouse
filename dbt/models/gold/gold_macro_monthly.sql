-- One row per month with the macro backdrop: policy rate, inflation, jobs, the yield curve.
with monthly as (
    select
        date_trunc('month', obs_date)::date as month,
        series_id,
        avg(value) as value
    from {{ ref('stg_macro') }}
    group by all
),

wide as (
    select
        month,
        max(value) filter (where series_id = 'FEDFUNDS') as fed_funds_rate,
        max(value) filter (where series_id = 'CPIAUCSL') as cpi_index,
        max(value) filter (where series_id = 'UNRATE') as unemployment_rate,
        max(value) filter (where series_id = 'DGS3MO') as treasury_3m,
        max(value) filter (where series_id = 'DGS2') as treasury_2y,
        max(value) filter (where series_id = 'DGS10') as treasury_10y,
        max(value) filter (where series_id = 'T10Y2Y') as spread_10y_2y,
        max(value) filter (where series_id = 'VIXCLS') as vix,
        max(value) filter (where series_id = 'UMCSENT') as consumer_sentiment
    from monthly
    group by month
)

select
    wide.*,
    -- Year-over-year only when the month exactly 12 months earlier exists.
    wide.cpi_index / year_ago.cpi_index - 1 as cpi_yoy,
    wide.treasury_10y < wide.treasury_3m as curve_inverted_10y_3m
from wide
left join wide as year_ago
    on year_ago.month = wide.month - interval 12 month
order by wide.month
