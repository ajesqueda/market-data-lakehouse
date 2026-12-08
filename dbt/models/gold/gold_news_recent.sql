-- The last 30 days of headlines, newest first: input for the weekly AI brief later.
select feed, published_at, title, link, summary
from {{ ref('stg_news') }}
where published_at >= now() - interval 30 day
order by published_at desc
