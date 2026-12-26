from fastapi import APIRouter, HTTPException, Query

from .. import aws, config, db
from ..deps import retry_once_on_missing_file

router = APIRouter(tags=["prediction"])

INDICATORS = {"arrival_delay": "arrival delay at the upcoming stops of a journey, seconds"}
_champion = None


def champion():
    global _champion
    if _champion is None:
        from prediction.live import Champion
        _champion = Champion(aws.client("s3"), config.BUCKET)
    return _champion


@router.get("/predictions/{indicator}")
@retry_once_on_missing_file
def predictions(
    indicator: str,
    datasource: str = Query(..., description="Operator, e.g. RUT"),
    line_ref: str | None = Query(None, description="e.g. RUT:Line:31"),
    trip_id: str | None = Query(None),
    horizons: str = Query("300,900,1800", description="seconds ahead, comma separated (60 to 3600)"),
    limit: int = Query(2000, ge=1, le=20000),
):
    """
    Short-term prediction of the arrival delay at the upcoming stops, 5, 15 and 30 minutes ahead, for the journeys of
    one operator (optionally one line or journey) running now. For each journey and horizon: the stop whose aimed
    arrival is closest to now + horizon, Entur's own estimate, and the model's prediction (the champion of the
    nightly training: Entur's estimate + a learned correction from the journey's progress, calendar, network,
    weather, traffic and bikes).
    """
    if indicator not in INDICATORS:
        raise HTTPException(status_code=404, detail=f"unknown indicator; known: {', '.join(INDICATORS)}")
    try:
        hs = tuple(sorted({int(h) for h in horizons.split(",") if h.strip()}))
    except ValueError:
        raise HTTPException(status_code=422, detail="horizons must be integers")
    if not hs or len(hs) > 6 or any(h < 60 or h > 3600 for h in hs):
        raise HTTPException(status_code=422, detail="1 to 6 horizons between 60 and 3600 s")
    from prediction import live
    try:
        model = champion()
        model.get()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"no model available: {type(e).__name__}")
    cur = db.cursor()
    try:
        out = live.run(cur, model, datasource, line_ref, trip_id, horizons=hs, limit=limit)
    finally:
        cur.close()
    return {"indicator": indicator, "description": INDICATORS[indicator], "datasource": datasource.upper(), **out}
