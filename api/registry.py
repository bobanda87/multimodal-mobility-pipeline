"""
The collectors and the data sources they write, as the system endpoints see them.

Source definitions (folder, file prefix, cadence, stale limit) come from the data monitor (monitor/checks.py), so the
API and the monitor judge freshness the same way. A collector is one Lambda function of the collectors stack with
one schedule. Collectors run only on their schedules; the API reads their state and does not change them.
"""
from dataclasses import dataclass

from monitor import checks

SOURCES = {s.name: s for s in checks.SOURCES if not s.normalized}

SOURCE_DESCRIPTIONS = {
    "bysykkel_station_status": "Oslo Bysykkel: bikes and free docks per station (GBFS station_status)",
    "entur_vehicle_positions": "Entur national GTFS-RT vehicle positions",
    "entur_siri_journeys": "Entur SIRI ET, every operator in Norway: journeys and stop calls (one pass per minute)",
    "avinor_osl": "Avinor flights, Oslo Gardermoen (OSL)",
    "avinor_bgo": "Avinor flights, Bergen Flesland (BGO); the collector covers every active airport",
    "vegvesen_weather": "Statens vegvesen road weather stations (DATEX)",
    "vegvesen_travel_times": "Statens vegvesen measured travel times on monitored road segments (DATEX)",
    "vegvesen_situations": "Statens vegvesen traffic situations: roadworks, accidents, closures (DATEX)",
}


@dataclass(frozen=True)
class Collector:
    id: str
    description: str
    function: str           # logical id in the collectors stack
    schedule: str           # logical id of its schedule (SAM: <function><event id>)
    log_group: str          # logical id of its log group
    sources: tuple[str, ...]


COLLECTORS = {c.id: c for c in [
    Collector("avinor", "Avinor flight data for the active airports", "AvinorFunction", "AvinorFunctionSchedule",
              "AvinorLogGroup", ("avinor_osl", "avinor_bgo")),
    Collector("oslobysykkel", "Oslo Bysykkel station status, every 15 s", "OsloBysykkelFunction",
              "OsloBysykkelFunctionSchedule", "OsloBysykkelLogGroup", ("bysykkel_station_status",)),
    Collector("entur_national", "Entur national GTFS-RT vehicle positions", "EnturNationalFunction",
              "EnturNationalFunctionSchedule", "EnturNationalLogGroup", ("entur_vehicle_positions",)),
    Collector("entur_siri_national", "Entur SIRI ET for every operator, one pass a minute", "EnturSiriNationalFunction",
              "EnturSiriNationalFunctionSchedule", "EnturSiriNationalLogGroup", ("entur_siri_journeys",)),
    Collector("vegvesen", "Statens vegvesen weather, travel times and traffic situations", "VegvesenFunction",
              "VegvesenFunctionSchedule", "VegvesenLogGroup",
              ("vegvesen_weather", "vegvesen_travel_times", "vegvesen_situations")),
]}

COLLECTOR_OF_SOURCE = {s: c.id for c in COLLECTORS.values() for s in c.sources}
