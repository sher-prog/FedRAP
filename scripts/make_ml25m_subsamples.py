"""Build FedRAP-format subsamples of MovieLens-25M for the scaling test.

Usage:  python make_ml25m_subsamples.py <path to ml-25m/ratings.csv> <output folder>

The preprocessing matches our ML-1M pipeline which keeps the ratings >= the global mean rating
("likes"). Output rows are  user,item,1,timestamp  with no header, like ml-1m.dat.
FedRAP re-indexes ids and drops users with fewer than 10 likes on its own.
"""

import sys
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]

df = pd.read_csv(src, dtype={"userId": "int32", "movieId": "int32",
                             "rating": "float32", "timestamp": "int64"})
