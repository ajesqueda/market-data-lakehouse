"""One module per data source. Each has fetch_* (API -> payload) and parse (payload -> rows).

Parsers are pure functions over the stored payload, so silver can be rebuilt from bronze
without calling any API, and tests run on saved payloads.
"""
