-- A drawdown is a fall from a running peak: always between -100% and 0.
select * from {{ ref('gold_price_features') }}
where drawdown > 1e-12 or drawdown < -1
