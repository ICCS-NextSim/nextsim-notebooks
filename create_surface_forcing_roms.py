from roms_tools import Grid, SurfaceForcing
from datetime import datetime
import matplotlib.pyplot as plt
from sys import exit
plt.ion()
plt.close('all')

years=[2013,2014,201]
years=range(2013,2014,1)

for year in years:

  start_time = datetime(year,1,1,12,00,00)
  end_time = datetime(year+1,1,1,12,00,00)

  date_str = start_time.strftime("%Y-%m-%d")
  date_end = end_time.strftime("%Y-%m-%d")

  print('Initial year')
  print(date_str)
  print('Final year')
  print(date_end)

  grid_path='/oscar/data/deeps/private/chorvat/santanarc/n/southern/roms_sim/input/'
  grid_file="roms_etopo_grid_26km.nc"
  
  frc_path='/oscar/data/deeps/private/chorvat/santanarc/n/southern/roms_sim/input/boundary_26km/'
  frc_file=f'frc_era5_roms_etopo_grid_26km_{date_str}_{date_end}.nc'
  frc_file=frc_path+frc_file
  print(frc_file)
  
  grid = Grid.from_file(grid_path+grid_file)
  
  #era5_path = f'/oscar/data/deeps/private/chorvat/nextsim/ERA5/ERA5_*{year}.nc'
  era5_path = f'/oscar/data/deeps/private/chorvat/data/ERA5/proc/ERA5_*{year}.nc'
  #era5_path='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
  #era5_path='gs://gcp-public-data-arco-era5/ar/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr' # 1959-2022-1h-360x181_equiangular_with_poles_conservative.zarr'

  
  surface_forcing = SurfaceForcing(
      grid=grid,
      start_time=start_time,
      end_time=end_time,
      type="physics",
      model_reference_date=datetime(2013, 1, 1), # this is the default
      wind_dropoff=True, # False,
      correct_radiation=True,  # default is True
      coarse_grid_mode="always",  # default is "auto", options: always, never
      source={"name": "ERA5", "path": era5_path},
      use_dask=True,
  )


  exit()
  
  surface_forcing.save(frc_file, group=True)

