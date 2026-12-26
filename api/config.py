"""API settings, read from the environment (same variable names as the collectors)."""
import os
from pathlib import Path

try:  # local development only; Lambda gets its configuration from the environment
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

BUCKET = os.getenv("S3_BUCKET_NAME", "")
PARQUET_PATH = os.getenv("S3_PARQUET_PATH", "data/parquet").strip("/")
RESULTS_PREFIX = os.getenv("RESULTS_PREFIX", "results/").strip("/") + "/"
REGION = os.getenv("AWS_REGION", "eu-north-1")
API_KEY = os.getenv("API_KEY", "")  # empty = no key required (local development)
# Origins allowed to call the API from a browser (comma separated); "*" by default, empty = no CORS headers
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
DUCKDB_EXT_DIR = os.getenv("DUCKDB_EXTENSION_DIR", "/tmp/duckdb_extensions")
API_PREFIX = "/api/v1"
VERSION = "1.0.0"

# Analysis jobs: one JSON per job, outside the collected data
JOBS_PREFIX = os.getenv("JOBS_PREFIX", "api/jobs/").strip("/") + "/"
# Stacks whose state the system endpoints read and whose normalizer they start (physical names from CloudFormation)
COLLECTORS_STACK = os.getenv("COLLECTORS_STACK", "phd-collectors")
NORMALIZER_STACK = os.getenv("NORMALIZER_STACK", "phd-normalizer")
REFERENCE_DIR = Path(os.getenv("REFERENCE_DIR", str(Path(__file__).parent.parent / "prediction" / "reference")))

# Longest time range a single request may cover; keeps queries cheap and responses small.
MAX_RANGE_DAYS = 31
# SIRI calls hold one file per pass and minute: synchronous queries over them stop at 24 h (48 h and more timed out
# in the load test), analysis jobs at 7 days
MAX_SIRI_HOURS = 24
MAX_JOB_SIRI_HOURS = 7 * 24
MAX_HEALTH_DAYS = 7
