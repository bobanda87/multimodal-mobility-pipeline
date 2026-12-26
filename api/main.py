"""
FastAPI service layer over the collected data. Runs on AWS Lambda through Mangum.

Everything is under /api/v1. GET /api/v1/health needs no key; everything else needs the API key in X-API-Key.
The collectors run only on their schedules; the API reads their state. The unversioned paths of version 0.2
(/siri/..., /transit/..., ...) still answer, for existing clients, but are no longer documented.
"""
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from mangum import Mangum

from . import config, jobs
from .deps import require_api_key
from .routers import analysis, bikes, flights, indicators, meta, predictions, results, siri, system, transit, weather

TAGS = [
    {"name": "system", "description": "Health, the collected sources and their reliability, analysis jobs."},
    {"name": "normalization", "description": "Run the normalization now or rebuild chosen days."},
    {"name": "indicators", "description": "Indicators per minute (or 15 min, hour, day) and city, and per 1 km zone (GeoJSON)."},
    {"name": "analysis", "description": "Peak / off-peak ratio, correlation and spatial autocorrelation, run as jobs."},
    {"name": "prediction", "description": "Short-term delay prediction for the journeys running now."},
    {"name": "micromobility", "description": "Oslo Bysykkel station status."},
    {"name": "infrastructure", "description": "Statens vegvesen road weather."},
    {"name": "aviation", "description": "Avinor flights and delays."},
    {"name": "public transport", "description": "Entur SIRI ET delays collected per operator (normalized)."},
    {"name": "public transport (SIRI ET, all operators)",
     "description": "Entur SIRI ET for every operator once a minute: journey state and how a delay develops stop by stop."},
    {"name": "analysis results", "description": "Precomputed result tables."},
]

app = FastAPI(
    title="Smart traffic data API",
    description=(
        "Multimodal traffic data collected from Entur, Statens vegvesen, Avinor and Oslo Bysykkel, the indicators and "
        "analyses computed from it, and a short-term delay prediction.\n\n"
        "Every request except `/api/v1/health` needs the `X-API-Key` header: press **Authorize** and enter the key once. Times are UTC."
    ),
    version=config.VERSION,
    openapi_tags=TAGS,
)

read = [Depends(require_api_key)]
v1 = APIRouter(prefix=config.API_PREFIX)
v1.include_router(system.public_router)
v1.include_router(system.read_router, dependencies=read)
v1.include_router(system.normalization_router, dependencies=read)
for module in (indicators, analysis, predictions, bikes, weather, flights, transit, siri, results):
    v1.include_router(module.router, dependencies=read)
app.include_router(v1)

# the browser client (client app for monitoring): a static page that calls /api/v1 with the key its user enters
DASHBOARD = Path(__file__).parent / "static" / "dashboard.html"


@app.get("/app", include_in_schema=False)
def dashboard():
    return FileResponse(DASHBOARD, media_type="text/html")


# the page may also be opened from elsewhere (a file, another host); the key travels in a header, not a cookie
if config.CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["X-API-Key", "Content-Type"], max_age=3600)

# version 0.2 paths, kept for existing clients (load test scripts)
app.add_api_route("/health", system.health, methods=["GET"], include_in_schema=False)
for module in (meta, bikes, weather, flights, transit, siri, results):
    app.include_router(module.router, dependencies=read, include_in_schema=False)

_http = Mangum(app, lifespan="off")


def handler(event, context):
    """HTTP requests through Mangum; {"phd_job": id} is an analysis job this function started for itself."""
    if isinstance(event, dict) and "phd_job" in event:
        return {"status": jobs.execute(event["phd_job"])["status"]}
    return _http(event, context)
