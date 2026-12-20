import numpy as np
import pandas as pd
import xarray as xr

with xr.open_dataset(input('Full path to roms_his.nc: ')) as ds:
  t = pd.DatetimeIndex(ds.ocean_time.values)
  print('Records:', len(t), 'Missing:', t.isna().sum())
  print('Duplicate timestamps:', t[t.duplicated(keep=False)][:20].tolist())
  bad = np.flatnonzero((~t[1:].isna()) & (~t[:-1].isna()) & (t[1:] < t[:-1]))
  print('Out-of-order pairs:', [(str(t[i]), str(t[i+1])) for i in bad[:10]])
  print('Most common intervals:', pd.Series(t).diff().value_counts().head(5).to_dict())


