-- Annual financials per company from 10-K filings, with growth and margins.
-- Companies tag revenue differently, so the first concept present wins.
with facts as (
    select ticker, concept, period_end, value
    from {{ ref('stg_fundamentals') }}
    where unit in ('USD', 'USD/shares')
),

yearly as (
    select
        ticker,
        year(period_end) as fiscal_year,
        max(period_end) as period_end,
        coalesce(
            max(value) filter (where concept = 'Revenues'),
            max(value) filter (where concept = 'RevenueFromContractWithCustomerExcludingAssessedTax')
        ) as revenue,
        max(value) filter (where concept = 'NetIncomeLoss') as net_income,
        max(value) filter (where concept = 'EarningsPerShareDiluted') as eps_diluted,
        max(value) filter (where concept = 'StockholdersEquity') as stockholders_equity
    from facts
    group by ticker, year(period_end)
)

select
    y.*,
    y.revenue / nullif(prior.revenue, 0) - 1 as revenue_growth,
    y.net_income / nullif(y.revenue, 0) as net_margin,
    y.net_income / nullif(y.stockholders_equity, 0) as return_on_equity
from yearly as y
left join yearly as prior
    on prior.ticker = y.ticker and prior.fiscal_year = y.fiscal_year - 1
