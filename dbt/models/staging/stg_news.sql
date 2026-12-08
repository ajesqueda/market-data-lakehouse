select headline_id, feed, title, link, published_at, summary
from {{ source('lake', 'news_headlines') }}
