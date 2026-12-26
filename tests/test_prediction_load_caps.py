"""A group of days above its row cap is thinned by whole trips; a group below the cap is read whole; the same
timetabled journey (same trip_id) is kept on some days and not on others, so a long window sees most journeys."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from prediction import train

d = Path(tempfile.mkdtemp())
for day in ("2027-01-01", "2027-01-02"):
    # the same 2000 journeys run on both days, as in the timetable
    rows = pd.DataFrame({"trip_id": [f"t{i}" for i in range(2000) for _ in range(5)], "data_frame_ref": day,
                         "aimed": np.arange(10000.0)})
    rows.to_parquet(d / f"features_{day}.parquet")

whole = train.load(str(d))
assert len(whole) == 20000
capped = train.load(str(d), [(["2027-01-01"], 5000), (["2027-01-02"], 100000)])
first = capped[capped["data_frame_ref"] == "2027-01-01"]
assert len(capped[capped["data_frame_ref"] == "2027-01-02"]) == 10000  # under its cap: whole
assert 3000 < len(first) < 7000, len(first)  # about half of 10000 rows
assert (first.groupby("trip_id").size() == 5).all()  # trips are kept whole

both = train.load(str(d), [(["2027-01-01", "2027-01-02"], 10000)])  # half of each day
kept = {day: set(g["trip_id"]) for day, g in both.groupby("data_frame_ref")}
overlap = len(kept["2027-01-01"] & kept["2027-01-02"]) / len(kept["2027-01-01"])
assert overlap < 0.7, overlap  # about 0.5 if independent per day; 1.0 was the old bug (hash of trip_id alone)
assert len(kept["2027-01-01"] | kept["2027-01-02"]) > 1300  # about 1500 of the 2000 journeys over two days
print("prediction load caps tests passed")
