# Data API (FastAPI on Lambda), version 1

Service layer over the collected data on S3. DuckDB queries the Parquet files in place; nothing is loaded wholesale
into memory, and nothing is written to the collected data (analysis jobs write one JSON each under `api/jobs/`).
Interactive docs are at `/docs`.

Access, in the `X-API-Key` header:
- **none**: `GET /api/v1/health`;
- **the API key** (`ApiKey`): everything else.

The collectors run only on their schedules (EventBridge Scheduler -> Lambda); the API reads their state and never
starts, stops or reconfigures them.

## Endpoints (all under `/api/v1`)

| Group | Method and path | What | Access |
|---|---|---|---|
| Collection | `GET /sources` | sources and their configuration (S3 location, cadence, freshness limit, collector) | key |
| | `GET /collectors` | every collector: its schedule (on/off, interval), function, freshness of its data (read only) | key |
| | `POST /normalization/runs` | normalize now (`incremental`) or rebuild one source for chosen days (`reprocess`, max 7); returns a job | key |
| System state | `GET /health` | the service answers | none |
| | `GET /sources/{id}/health?start=&end=&calls=` | files, coverage, gaps, longest gap, freshness now; with `calls=true` the logged calls to the source (max 7 days) | key |
| Indicators | `GET /indicators` | list of indicators, cities, buckets | key |
| | `GET /indicators/{indicator}?city=&start=&end=&bucket=minute` | values per minute (or 15min, hour, day) for a city | key |
| | `GET /zones/{indicator}?city=&start=&end=` | values per 1 km zone, GeoJSON | key |
| | `GET /availability` | local days with collected data, per collector folder and per day with its indicators (cached 10 min) | key |
| Analysis | `POST /analysis/peak-ratio` | peak (Mon-Fri 07-10, 15-18 local) / off-peak mean | key |
| | `POST /analysis/correlation` | Pearson r between indicators, aligned buckets, optional lag | key |
| | `POST /analysis/spatial` | global and local Moran's I per city (queen contiguity, permutations) | key |
| | `GET /predictions/arrival_delay?datasource=&line_ref=&trip_id=&horizons=300,900,1800` | delay at the upcoming stops 5, 15 and 30 min ahead, Entur's estimate and the model's | key |
| | `GET /jobs/{id}` | state and result of an analysis or normalization job | key |
| Data | `GET /bikes/availability`, `/weather/observations`, `/flights/delays`, `/transit/delays`, `/siri/journeys/latest`, `/siri/journeys/{trip_id}/stops`, `/siri/delays`, `/results`, `/results/{name}` | as in version 0.2 | key |

Indicators: `transit_activity`, `transit_delay` (the city's main operator, stops in the city box), `bikes_available`,
`docks_available` (Oslo), `air_temperature`, `road_temperature`, `precipitation`, `travel_time_ratio`, `flight_delay`.
Cities and zones are those of the paper: Oslo, Bergen, Trondheim, Stavanger, Kristiansand, Tromsø; 1 km cells, public
transport zones with at least 15 stops.

Limits: public transport indicators 24 h per request and 7 days in a job; other indicators 31 days; source health 7 days.

**Analysis jobs.** A POST under `/analysis` returns 202 and a job (`{"id", "status": "queued", "url"}`); poll
`GET /api/v1/jobs/{id}` until `status` is `done` (with `result`) or `failed` (with `error`). On Lambda the job runs in
another invocation of the same function; locally in a thread. `?wait=true` runs it within the request instead.
Normalization runs are jobs of the normalizer function, which writes the same job record.

**Live prediction** uses the model in use (`prediction/champion.json`, promoted by the nightly job) and builds the
features with the same SQL as the training table (`prediction/live.py` reuses `prediction/build_dataset.py`).

The version 0.2 paths without `/api/v1` (`/health`, `/sources`, `/siri/...`, ...) still answer for existing clients
such as `prediction/api_loadtest.py`, but are not in the docs.

## Browser client (`/app`)

`GET /app` (no key) serves `api/static/dashboard.html`, the client application for monitoring: source health,
indicators of the chosen city and period, the activity zones and the LISA delay hotspots, and the three analysis jobs.
The *Предвиђено кашњење* panel calls `GET /predictions/arrival_delay` for the city's operator (at most every 2 min,
live periods only): the mean predicted and Entur delay of the running journeys 5, 15 and 30 min ahead, a line filter,
the ten largest predictions and the model's holdout error. Every indicator card has an (i) explanation.
The two zone maps are Leaflet maps over OpenStreetMap tiles (greyed, so the zone colours stay readable) and pan and
zoom together; Leaflet comes from unpkg and the tiles from tile.openstreetmap.org, so the browser needs internet access.
The page asks for the API key once and keeps it in the browser (localStorage); every request it sends carries the key
in `X-API-Key`. City, period, step and refresh interval are in the URL (`/app#city=bergen&h=6&bucket=minute&refresh=60`).
Besides the last 1, 6 or 24 hours, *Изабрани интервал* picks a day in a calendar built from `GET /availability`
(days with public transport data dark, days with only the other sources light, days without data disabled), a start
hour and 1, 6 or 24 hours (`#day=2026-12-10&from=7&h=6`). In such an interval the source cards show how much of the
whole interval has files, since the health `coverage` counts only between the first and the last file. When the newest
public transport data is older than today, the page opens on the last day with data instead of the empty last hours.
The newest 10 min of the public transport indicators (5 min for bikes) are drawn dashed as provisional, because late
stop calls can still change them.

The same file also works when opened from disk or another host: the API sends CORS headers for the origins in
`CORS_ORIGINS` (comma separated, default `*`; the key is a header, not a cookie). Empty turns CORS off.

## Run locally (uses the AWS credentials from `.env`)

```
pip install -r api/requirements.txt
uvicorn api.main:app --reload
```

Tests (no AWS): `PYTHONPATH=. .venv/bin/python tests/test_api_v1.py` and `tests/test_api_swagger_auth.py`.

## Deploy

See `DEPLOYMENT.md`, section 3 (API). Call it with `curl -H "X-API-Key: ..." "<ApiUrl>/api/v1/sources"`.
