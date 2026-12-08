select series_id, obs_date, value
from {{ source('lake', 'macro_observations') }}
