"""
Normalization runs started from the API: the job JSON moves queued -> running -> done/failed, a duplicate delivery
does nothing, a busy lock is waited for, and a long reprocessing continues in a new invocation without losing a day.
"""
import io
import json
import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import os

os.environ.setdefault("S3_BUCKET_NAME", "test-bucket")
from normalizer import handler as h

store = {}


class FakeS3:
    def put_object(self, Bucket, Key, Body, **kw):
        store[Key] = Body if isinstance(Body, bytes) else Body.encode()

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(store[Key])}


h.s3_client = FakeS3()
h.time.sleep = lambda s: None
ran, invoked = [], []
fake_renorm = types.ModuleType("analysis.renormalize_day")
busy = {"n": 0}


def fake_run(source, day, apply):
    if busy["n"] > 0:
        busy["n"] -= 1
        raise SystemExit("the normalization is running right now; try again in a minute")
    if day == "bad":
        raise SystemExit("cannot read s3://x")
    ran.append((source, day, apply))


fake_renorm.run = fake_run
sys.modules["analysis.renormalize_day"] = fake_renorm
import analysis

analysis.renormalize_day = fake_renorm
import boto3

boto3.client = lambda name: types.SimpleNamespace(invoke=lambda **kw: invoked.append(json.loads(kw["Payload"])))


class Ctx:
    function_name = "phd-normalizer-NormalizeFunction-X"

    def __init__(self, left_s):
        self.left = left_s

    def get_remaining_time_in_millis(self):
        return self.left * 1000


def job(jid, request, status="queued"):
    store[f"api/jobs/{jid}.json"] = json.dumps({"id": jid, "kind": "normalization", "status": status, "request": request}).encode()


def read(jid):
    return json.loads(store[f"api/jobs/{jid}.json"])


# reprocess two days; the lock is busy twice first
job("a" * 32, {"mode": "reprocess", "source": "avinor", "days": ["2026-12-01", "2026-12-02"]})
busy["n"] = 2
assert h.normalize_handler({"phd_job": "a" * 32, "jobs_prefix": "api/jobs/"}, Ctx(900))["status"] == "done"
j = read("a" * 32)
assert j["status"] == "done" and j["result"]["days"] == ["2026-12-01", "2026-12-02"] and len(ran) == 2
assert h.normalize_handler({"phd_job": "a" * 32, "jobs_prefix": "api/jobs/"}, Ctx(900))["status"] == "done" and len(ran) == 2  # duplicate
print("reprocess ok")

# little time left after the first day: the rest goes to a new invocation of the same job
ran.clear()
job("b" * 32, {"mode": "reprocess", "source": "vegvesen", "days": ["d1", "d2", "d3"]})
assert h.normalize_handler({"phd_job": "b" * 32, "jobs_prefix": "api/jobs/"}, Ctx(100))["status"] == "continued"
assert ran == [("vegvesen", "d1", True)] and read("b" * 32)["status"] == "running" and read("b" * 32)["result"]["days"] == ["d1"]
assert invoked[-1] == {"phd_job": "b" * 32, "jobs_prefix": "api/jobs/", "continue": True}
assert h.normalize_handler(invoked[-1], Ctx(900))["status"] == "done"
assert [d for _, d, _ in ran] == ["d1", "d2", "d3"] and read("b" * 32)["result"]["days"] == ["d1", "d2", "d3"]
print("continuation ok")

# an error fails the job and keeps the error
job("c" * 32, {"mode": "reprocess", "source": "avinor", "days": ["bad"]})
assert h.normalize_handler({"phd_job": "c" * 32}, Ctx(900))["status"] == "failed"
assert "cannot read" in read("c" * 32)["error"]

# incremental: the normal run under the lock
h.acquire_lock = lambda name, ttl: True
h.release_lock = lambda name: None
h.normalize_data = types.SimpleNamespace(run_normalization=lambda only_today: ran.append(("incremental", only_today)))
job("d" * 32, {"mode": "incremental"})
assert h.normalize_handler({"phd_job": "d" * 32}, Ctx(900))["status"] == "done" and ran[-1] == ("incremental", True)
print("normalizer job tests passed")
