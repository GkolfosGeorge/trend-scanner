"""Trend Scanner v2."""
import pandas as pd

# numexpr (2.14.1, numpy 2.5.2, pandas 3.0.5 on this machine) returned wrong
# results on large tables: uncomputed cells came back as 0.0 instead of NaN, in
# about 1 of 6 repetitions, which changed the RS percentile and the S1 score.
# pandas must never use it here.
pd.set_option("compute.use_numexpr", False)
