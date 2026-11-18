"""A group of days above its row cap is thinned by whole trips; a group below the cap is read whole."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from prediction import train

d = Path(tempfile.mkdtemp())
for day in ("2027-01-01", "2027-01-02"):
    rows = pd.DataFrame({"trip_id": [f"{day}t{i}" for i in range(2000) for _ in range(5)], "aimed": np.arange(10000.0)})
    rows.to_parquet(d / f"features_{day}.parquet")

whole = train.load(str(d))
assert len(whole) == 20000
capped = train.load(str(d), [(["2027-01-01"], 5000), (["2027-01-02"], 100000)])
first = capped[capped["trip_id"].str.startswith("2027-01-01")]
assert len(capped[capped["trip_id"].str.startswith("2027-01-02")]) == 10000  # under its cap: whole
assert 3000 < len(first) < 7000, len(first)  # about half of 10000 rows
assert (first.groupby("trip_id").size() == 5).all()  # trips are kept whole
print("prediction load caps tests passed")
