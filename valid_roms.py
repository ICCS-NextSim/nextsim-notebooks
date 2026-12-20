"""Compare ROMS experiments and GLORYS using the settings below.

Select GLORYS with runs=[12, 34] (indices are one-based). Any of the output
flags can be enabled, including multiple outputs in one run. Maps compare all
selected runs; their difference is first minus second, on the ROMS grid.
Map and section comparison animations require two distinct experiments.
Sections retain each model's vertical grid; section animation differences use
the first grid, with the second interpolated in depth without extrapolation.
Animation time series use unweighted shared finite points (within the displayed
depth range for sections). GLORYS comparisons show root mean square deviation;
ROMS-only comparisons show mean difference. Difference fields remain signed.
Combined plots use only runs[1], for both map and section.

map_rmsd and section_rmsd plot each selected ROMS experiment against GLORYS,
using each pair's full overlapping period, independently of animation settings.
Map RMSD covers wet points south of plot_max_lat; section RMSD covers shared
finite points on each ROMS grid within the displayed section depth. Both are
unweighted spatial RMS deviations of the window-averaged fields. Output goes
in the folder of the last selected run. BSOSE and WOA23 are not yet supported.

With GLORYS, averaging_period=None means daily averages, not daily snapshots.
Use '3D' or '5D' for longer means. All experiments use the same origin and
complete [start, end) windows. ROMS means are arithmetic means of regularly
spaced history records; GLORYS records already represent daily means.
For repeated ROMS timestamps, the later record in the file is retained.
animation_time_delta controls frame spacing, independently of averaging.
ROMS-only comparisons retain native records unless averaging_period is set.

GLORYS provides temp (thetao), salt (so), u/v (uo/vo) and zeta (zos).
It does not provide shflux, rho, w, omega, wind stress, or barotropic currents.
No conversion to Absolute Salinity is applied. BSOSE still needs a grid/variable
adapter and verified interval bounds; the time reader accepts five-day means.
Keep roms_comparison.py alongside this script when running on the cluster.
"""

from time import perf_counter

script_start_time = perf_counter()

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import xarray as xr
from sys import exit
import os
import numpy as np
import pandas as pd
import cmocean
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.animation import FuncAnimation
from matplotlib import animation, rc
from roms_comparison import (
    ModelFrames, common_frame_times, comparison_statistic, glorys_section,
    interpolate_glorys, prepare_glorys, prepare_roms,
)
import importlib
import roms_expt_list

# Do not silently use a same-named module cached from another directory.
expected_expt_file = os.path.realpath(os.path.join(os.path.dirname(__file__), 'roms_expt_list.py'))
loaded_expt_file = os.path.realpath(roms_expt_list.__file__)
if loaded_expt_file != expected_expt_file:
    raise ImportError(f"Loaded experiment list from {loaded_expt_file}, expected {expected_expt_file}. "
                      "Restart IPython in the script directory and use the matching files.")
importlib.reload(roms_expt_list)

plt.close('all')
plt.ion()

# figure or video goes in the folder of the last expt
# select the expt based on roms_expt_list.py
runs, expts = roms_expt_list.roms_expt_list()
print(f"Experiment list: {roms_expt_list.__file__}")
print(f"Selected runs: {[(run, expts[run - 1]) for run in runs]}")

runs = np.array(runs) - 1

# Output settings
map_rmsd = False # surface RMSD time series against GLORYS
create_animation = True # maps animation
create_snapshot = False

section_rmsd = False # section RMSD time series against GLORYS
create_section_animation = True # section animation
create_section_snapshot = False

create_combined_map_section_snapshot = False
create_combined_map_section_animation = False

# Select target date/time (containing mean window, or closest native ROMS record)
# Format: 'YYYY-MM-DD HH:MM:SS'
selected_date = '2018-08-29 00:00:00'

# None keeps native ROMS records. Selecting GLORYS automatically uses '1D'.
# Fixed durations only, e.g. '1D', '3D', '5D'; not a frame-skipping setting.
# Windows are [start, end), labelled by their start; selected_date selects its window.
# Incomplete windows and missing shared windows are not plotted.
averaging_period = '1D'
averaging_origin = '2018-01-01 00:00:00'
# GLORYS daily timestamps identify the calendar day represented by each mean.
# Shift them first if a different product labels means at the END of the interval.
glorys_time_shift = '0h'

# Experiment for combined map-section plot
# Uses the second element of 'runs': runs[1]
# Examples:
#   runs=[12,12]  -> both map and section use experiment 12
#   runs=[12,18]  -> both map and section use experiment 18

# Animation time period (None = use full overlapping range)
# Format: 'YYYY-MM-DD HH:MM:SS' or None
animation_start = '2018-01-02 00:00:00' # None
animation_end   = '2018-01-10 00:00:00' # None
animation_start = None
animation_end   = None
# Time step between frames: None = every available time step
# Examples: '1D' (daily), '6h' (6-hourly), '3D' (every 3 days)
animation_time_delta = '3D' # '3D' #'6h'

# Maps - Select variable to plot: 'temp', 'salt', or 'shflux'
plot_var = 'temp'
# Velocity type to plot: 'uv' (3D u,v at selected layer), 'ubar' (depth-averaged), or 'both'
velocity_type = 'uv'  # 'uv', 'ubar', or 'both'
# Layer to plot for velocity_type='uv' (0=bottom, 74=surface for 75 vertical levels)
velocity_layer = 74
# Physical GLORYS current depth (m, positive down), independent of ROMS layer index.
glorys_velocity_depth = 0.0
# quiver stride: plot one arrow every N grid points
quiver_stride = 10
# quiver stride for ERA5 wind vectors
wind_quiver_stride = 15
# Maximum latitude of the plot (degrees, e.g. -45 to cut off at 45°S)
plot_max_lat = -55 # -45 # -55

# Animation settings
animation_fps = 5  # frames per second
animation_interval = 200  # milliseconds between frames

# Plot currents (u, v vectors) as arrows
plot_currents = False
# Plot ERA5 10m wind vectors as black arrows
plot_winds = False
# Plot ROMS wind stress (sustr/svstr) as red arrows
plot_wind_stress = False
# Plot neXtSIM forcing wind stress as green arrows
plot_nextsim_stress = False
# Plot ERA5 mean sea level pressure as solid black contour lines (hPa)
plot_msl = False
# MSL contour interval in hPa (None = automatic ~10 levels)
msl_contour_interval = 10

# Plot contour lines of the plotted variable (plot_var) on top of the pcolormesh
plot_var_contours = False
# Contour level(s) for plot_var: single value, list/array of values, or None for automatic levels
var_contour_levels = [-1,0,1]
# Color of the plot_var contour lines
var_contour_color = 'w'
# Add inline value labels to the plot_var contours
var_contour_labels = True

# Method to draw the plot_var/diff fields: 'pcolormesh' (continuous) or 'contourf' (filled, binned) -
# useful to check whether apparent artifacts (e.g. many contour rings) reflect real small-scale structure
plot_style = 'pcolormesh'  # 'pcolormesh' or 'contourf'
# Number of fill levels when plot_style='contourf'
contourf_levels = 20

# Cross-section settings (longitude in degrees east, latitudes in degrees north)
section_var = 'temp'  # e.g. 'temp', 'salt', 'rho', 'w', or 'omega'
section_longitude = 179.0
section_lat_min = -80.0
section_lat_max = -55.0
section_points = 250
section_max_depth = 500.0  # metres, or None for the full water column

# Variable-specific settings
var_settings = {
    'temp': {
        'long_name': 'Temperature',
        'units': '°C',
        'cmap': cmocean.cm.balance,
        'vmin': -2,
        'vmax': 2,
        'dmin': -2,
        'dmax': 2,
    },
    'salt': {
        'long_name': 'Salinity',
        'units': 'PSU',
        'cmap': cmocean.cm.haline,
        'vmin': None,
        'vmax': None,
        'dmin': None,
        'dmax': None,
    },
    'rho': {
        'long_name': 'Density anomaly',
        'units': 'kg m$^{-3}$',
        'cmap': cmocean.cm.dense,
        'vmin': None,
        'vmax': None,
        'dmin': None,
        'dmax': None,
    },
    'w': {
        'long_name': 'Vertical velocity',
        'units': 'm s$^{-1}$',
        'cmap': cmocean.cm.balance,
        'vmin': None,
        'vmax': None,
        'dmin': None,
        'dmax': None,
    },
    'omega': {
        'long_name': 'S-coordinate vertical velocity',
        'units': 'm s$^{-1}$',
        'cmap': cmocean.cm.balance,
        'vmin': None,
        'vmax': None,
        'dmin': None,
        'dmax': None,
    },
    'shflux': {
        'long_name': 'Net Heat Flux (positive downward)',
        'units': 'W m$^{-2}$',
        'cmap': cmocean.cm.balance,
        'vmin': -100,
        'vmax': 100,
        'dmin': -100,
        'dmax': 100,
    },
}

###########################################################################################################
# Paths
path_roms_sim = '/oscar/data/deeps/private/chorvat/santanarc/n/southern/roms_sim/'
path_fig = '/oscar/data/deeps/private/chorvat/santanarc/n/southern/figures/'

path_nextsim_frc='/oscar/data/deeps/private/chorvat/santanarc/n/southern/roms_sim/input/forcing_26km/'
#u file roms_frc_ustr_nextsim_2018.nc, variable sustr
#v file roms_frc_vstr_nextsim_2018.nc, variable svstr
unextsimprefix='roms_frc_ustr_nextsim_'
vnextsimprefix='roms_frc_vstr_nextsim_'

path_era5='/oscar/data/deeps/private/chorvat/data/ERA5/proc/'
# file ERA5_u10_y2019.nc
uera5prefix='ERA5_u10_y'
vera5prefix='ERA5_v10_y'
# file ERA5_msl_y2019.nc, variable msl (Pa)
mslera5prefix='ERA5_msl_y'

path_glorys='/oscar/data/deeps/private/chorvat/data/GLORYS/3D-southern-ocean/'
file_glorys = 'cmems_mod_glo_phy_my_0.083deg_P1D-m_multi-vars_180.00W-179.92E_80.00S-20.00S_0.49-5727.92m_2018-01-01-2019-01-01.nc'



def get_frame_field(dataset, variable, time_idx, **indexers):
    return model_frames[dataset_names[id(dataset)]].read(variable, time_idx, **indexers)


def get_surface_field(dataset, time_idx, variable=None, comparison_grid=True):
    variable = plot_var if variable is None else variable
    field = dataset[variable]
    indexers = {}
    if 's_rho' in field.dims:
        indexers['s_rho'] = -1
    elif 's_w' in field.dims:
        indexers['s_w'] = -1
    elif 'depth' in field.dims:
        indexers['depth'] = 0
    field = get_frame_field(dataset, variable, time_idx, **indexers)
    if 'depth' in dataset.dims and comparison_grid and map_grid is not None:
        field = interpolate_glorys(field, *map_grid)
        field = field.where(map_mask)
    field = field.load()
    if not np.isfinite(field.values).any():
        raise ValueError(f"No finite surface {variable} values for "
                         f"{dataset_names[id(dataset)]} at frame {time_idx}")
    return field


def interp_to_rho(u_raw, v_raw):
    """Interpolate u/v from staggered grids to rho grid."""
    u_int = 0.5 * (u_raw[:, :-1] + u_raw[:, 1:])
    u = np.pad(u_int, ((0, 0), (1, 1)), mode='edge')
    v_int = 0.5 * (v_raw[:-1, :] + v_raw[1:, :])
    v = np.pad(v_int, ((1, 1), (0, 0)), mode='edge')
    return u, v

if not any((create_animation, create_snapshot, map_rmsd, create_section_animation,
            create_section_snapshot, section_rmsd,
            create_combined_map_section_snapshot, create_combined_map_section_animation)):
    print("No output selected.")
    print(f"Elapsed time: {(perf_counter() - script_start_time) / 60:.2f} minutes")
    exit()

# load ROMS output for all experiments
var_dict = {}
time_idx_dict = {}
sustr_dict = {}
svstr_dict = {}
closest_time_dict = {}
roms_datasets = {}
model_frames = {}
dataset_names = {}
selected_experiments = list(dict.fromkeys(expts[ex] for ex in runs))
use_rms_deviation = bool({'GLORYS', 'BSOSE', 'WOA23'} & set(selected_experiments))
if 'BSOSE' in selected_experiments:
    raise NotImplementedError(
        "BSOSE input needs a variable/grid adapter and time bounds before it can be compared. "
        "ModelFrames supports five-day means with a matching averaging_origin.")
if 'WOA23' in selected_experiments:
    raise NotImplementedError("WOA23 input is not yet supported")
if map_rmsd or section_rmsd:
    if 'GLORYS' not in selected_experiments:
        raise ValueError("RMSD time series require GLORYS and at least one ROMS experiment")
    rmsd_experiments = [expt for expt in selected_experiments if expt != 'GLORYS']
    if not rmsd_experiments:
        raise ValueError("RMSD time series require GLORYS and at least one ROMS experiment")
if 'GLORYS' in selected_experiments:
    averaging_period = '1D' if averaging_period is None else averaging_period
    if pd.Timedelta(averaging_period) < pd.Timedelta('1D'):
        raise ValueError("GLORYS comparisons require averages of one day or more")
    if pd.Timedelta(averaging_period).value % pd.Timedelta('1D').value:
        raise ValueError("GLORYS averaging_period must be a whole number of days")
    if pd.Timestamp(averaging_origin) != pd.Timestamp(averaging_origin).normalize():
        raise ValueError("GLORYS averaging_origin must be midnight for calendar-day means")
time_description = 'native'
if averaging_period is not None:
    time_description = f"mean{pd.Timedelta(averaging_period).value // 10**9}s"

for expt in selected_experiments:

    # define the path to the ROMS output file
    roms_file = (os.path.join(path_glorys, file_glorys) if expt == 'GLORYS'
                 else f"{path_roms_sim}{expt}/output/roms_his.nc")
    
    # check if the file exists
    if not os.path.isfile(roms_file):
        raise FileNotFoundError(f"Model output file not found for {expt}: {roms_file}")
    
    # load the ROMS output using xarray
    roms_data = xr.open_dataset(roms_file, decode_times=True)
    if expt == 'GLORYS':
        roms_data = prepare_glorys(roms_data)
        roms_data = roms_data.assign_coords(
            ocean_time=pd.DatetimeIndex(roms_data.ocean_time.values)
            + pd.Timedelta(glorys_time_shift))
    else:
        roms_data = prepare_roms(roms_data, expt)
    roms_datasets[expt] = roms_data
    dataset_names[id(roms_data)] = expt
    model_frames[expt] = ModelFrames(
        roms_data, averaging_period, averaging_origin,
        native_period='1D' if expt == 'GLORYS' else None)
    print(f"{expt}: Available frames: {model_frames[expt].times[0]} "
          f"to {model_frames[expt].times[-1]} ({time_description})")
    needed = set()
    if create_snapshot or create_animation or map_rmsd:
        needed.add(plot_var)
    if (create_section_snapshot or create_section_animation or section_rmsd
            or ((create_combined_map_section_snapshot or create_combined_map_section_animation)
                and len(runs) >= 2 and expt == expts[runs[1]])):
        needed.add(section_var)
    if plot_currents and (create_snapshot or create_animation):
        needed.update(('ubar', 'vbar') if velocity_type == 'ubar' else ('u', 'v'))
    if plot_wind_stress and (create_snapshot or create_animation):
        needed.update(('sustr', 'svstr'))
    missing = needed.difference(roms_data.variables)
    if missing:
        raise ValueError(f"{expt} does not provide {sorted(missing)}; "
                         "GLORYS supports temp/salt and 3D u/v, not ROMS fluxes or ubar/vbar")

# Use a ROMS comparison grid regardless of selection order.
reference = next((data for name, data in roms_datasets.items() if name != 'GLORYS'), None)
map_grid = None
map_mask = None
if reference is not None:
    map_grid = (reference.lon_rho.values, reference.lat_rho.values)
    map_mask = reference.mask_rho > 0
    var_dict['lon_rho'], var_dict['lat_rho'] = map_grid
    for expt, dataset in roms_datasets.items():
        if (create_snapshot or create_animation) and expt != 'GLORYS' and (
                dataset.lon_rho.shape != reference.lon_rho.shape
                or not np.allclose(dataset.lon_rho, reference.lon_rho)
                or not np.allclose(dataset.lat_rho, reference.lat_rho)):
            raise ValueError("ROMS map comparisons require the same horizontal grid")
else:
    var_dict['lon_rho'], var_dict['lat_rho'] = np.meshgrid(
        roms_datasets['GLORYS'].longitude.values, roms_datasets['GLORYS'].latitude.values)

for expt, roms_data in roms_datasets.items():
    if create_snapshot:
        # find the time index closest to selected_date
        time_values = model_frames[expt].times
        time_idx = model_frames[expt].index(selected_date)
        closest_time = time_values[time_idx]
        
        print(f"{expt}: {model_frames[expt].label(time_idx)}")
        
        # extract surface variable at closest time (s_rho=74 is surface, s_rho=0 is bottom)
        var_dict[expt] = get_surface_field(roms_data, time_idx)
        closest_time_dict[expt] = closest_time
        time_idx_dict[expt] = time_idx
        # extract wind stress (staggered grids, same layout as u/v)
        if plot_wind_stress:
            sustr_raw = get_frame_field(roms_data, 'sustr', time_idx).values
            svstr_raw = get_frame_field(roms_data, 'svstr', time_idx).values
            sustr_dict[expt], svstr_dict[expt] = interp_to_rho(sustr_raw, svstr_raw)

# For animation: find overlapping time range
if create_animation:
    if len(model_frames) != 2:
        raise ValueError("Map comparison animations require exactly two distinct experiments")
    common_times = common_frame_times(
        model_frames, animation_start, animation_end, animation_time_delta)
    time_indices = {
        expt: np.array([model.index(time) for time in common_times])
        for expt, model in model_frames.items()
    }

overlay_years = set()
if create_snapshot or create_animation:
    output_times = list(common_times) if create_animation else []
    if create_snapshot:
        output_times.append(model_frames[selected_experiments[0]].times[
            model_frames[selected_experiments[0]].index(selected_date)])
    end_time = max(output_times)
    if averaging_period is not None:
        end_time += pd.Timedelta(averaging_period) - pd.Timedelta('1ns')
    overlay_years.update(range(min(output_times).year, end_time.year + 1))


def auxiliary_frames(dataset, time_dim):
    return ModelFrames(dataset.rename({time_dim: 'ocean_time'}),
                       averaging_period, averaging_origin)


# Load ERA5 wind data for the selected date (or animation period)
era5_wind = {}
if plot_winds:
    years_needed = overlay_years
    era5_u_list, era5_v_list = [], []
    for yr in sorted(years_needed):
        uf = f"{path_era5}{uera5prefix}{yr}.nc"
        vf = f"{path_era5}{vera5prefix}{yr}.nc"
        if os.path.isfile(uf) and os.path.isfile(vf):
            era5_u_list.append(xr.open_dataset(uf, decode_times=True))
            era5_v_list.append(xr.open_dataset(vf, decode_times=True))
        else:
            print(f"ERA5 wind files not found for year {yr}, disabling wind plot")
            plot_winds = False
            break
    if plot_winds and era5_u_list:
        era5_u_ds = xr.concat(era5_u_list, dim='time') if len(era5_u_list) > 1 else era5_u_list[0]
        era5_v_ds = xr.concat(era5_v_list, dim='time') if len(era5_v_list) > 1 else era5_v_list[0]
        era5_lon2d, era5_lat2d = np.meshgrid(era5_u_ds['longitude'].values, era5_u_ds['latitude'].values)
        era5_u_frames = auxiliary_frames(era5_u_ds, 'time')
        era5_v_frames = auxiliary_frames(era5_v_ds, 'time')
        era5_times = era5_u_frames.times
        if not era5_times.equals(era5_v_frames.times):
            raise ValueError("ERA5 u10 and v10 time windows differ")
        era5_wind['lon2d'] = era5_lon2d
        era5_wind['lat2d'] = era5_lat2d
        era5_wind['u_ds'] = era5_u_ds
        era5_wind['v_ds'] = era5_v_ds
        era5_wind['times'] = era5_times
        if create_snapshot:
            era5_tidx = era5_u_frames.index(selected_date)
            era5_wind['u10'] = era5_u_frames.read('u10', era5_tidx).values
            era5_wind['v10'] = era5_v_frames.read('v10', era5_tidx).values

# Load neXtSIM forcing wind stress
nextsim_stress = {}
if plot_nextsim_stress:
    if overlay_years and map_grid is None:
        raise ValueError("neXtSIM forcing stress overlays need a selected ROMS grid")
    years_needed = overlay_years
    nxt_u_list, nxt_v_list = [], []
    for yr in sorted(years_needed):
        uf = f"{path_nextsim_frc}{unextsimprefix}{yr}.nc"
        vf = f"{path_nextsim_frc}{vnextsimprefix}{yr}.nc"
        if os.path.isfile(uf) and os.path.isfile(vf):
            nxt_u_list.append(xr.open_dataset(uf, decode_times=True))
            nxt_v_list.append(xr.open_dataset(vf, decode_times=True))
        else:
            print(f"neXtSIM stress files not found for year {yr}, disabling nextsim stress plot")
            plot_nextsim_stress = False
            break
    if plot_nextsim_stress and nxt_u_list:
        nxt_u_ds = xr.concat(nxt_u_list, dim='sms_time') if len(nxt_u_list) > 1 else nxt_u_list[0]
        nxt_v_ds = xr.concat(nxt_v_list, dim='sms_time') if len(nxt_v_list) > 1 else nxt_v_list[0]
        nxt_u_frames = auxiliary_frames(nxt_u_ds, 'sms_time')
        nxt_v_frames = auxiliary_frames(nxt_v_ds, 'sms_time')
        nxt_times = nxt_u_frames.times
        if not nxt_times.equals(nxt_v_frames.times):
            raise ValueError("neXtSIM u/v stress time windows differ")
        nextsim_stress['u_ds'] = nxt_u_ds
        nextsim_stress['v_ds'] = nxt_v_ds
        nextsim_stress['times'] = nxt_times
        if create_snapshot:
            nxt_tidx = nxt_u_frames.index(selected_date)
            su_raw = nxt_u_frames.read('sustr', nxt_tidx).values
            sv_raw = nxt_v_frames.read('svstr', nxt_tidx).values
            nextsim_stress['sustr'], nextsim_stress['svstr'] = interp_to_rho(su_raw, sv_raw)

# Load ERA5 mean sea level pressure (same time selection as wind vectors)
era5_msl = {}
if plot_msl:
    years_needed = overlay_years
    msl_list = []
    for yr in sorted(years_needed):
        mf = f"{path_era5}{mslera5prefix}{yr}.nc"
        if os.path.isfile(mf):
            msl_list.append(xr.open_dataset(mf, decode_times=True))
        else:
            print(f"ERA5 msl file not found for year {yr}, disabling msl plot")
            plot_msl = False
            break
    if plot_msl and msl_list:
        era5_msl_ds = xr.concat(msl_list, dim='time') if len(msl_list) > 1 else msl_list[0]
        msl_lon2d, msl_lat2d = np.meshgrid(era5_msl_ds['longitude'].values, era5_msl_ds['latitude'].values)
        msl_frames = auxiliary_frames(era5_msl_ds, 'time')
        msl_times = msl_frames.times
        era5_msl['lon2d'] = msl_lon2d
        era5_msl['lat2d'] = msl_lat2d
        era5_msl['ds'] = era5_msl_ds
        era5_msl['times'] = msl_times
        if create_snapshot:
            msl_tidx = msl_frames.index(selected_date)
            era5_msl['msl'] = msl_frames.read('msl', msl_tidx).values / 100.0

settings = var_settings[plot_var]
vmin = settings['vmin']
vmax = settings['vmax']
dmin = settings['dmin']
dmax = settings['dmax']

# Generate velocity suffix for filenames
if velocity_type == 'ubar':
    velocity_suffix = 'velbar'
else:  # 'uv' or 'both'
    velocity_suffix = f'vel{velocity_layer}'
velocity_suffix += f'_{time_description}'


def get_velocity_vectors(expt, time_idx):
    dataset = roms_datasets[expt]
    if expt == 'GLORYS':
        level = int(np.argmin(np.abs(dataset.depth.values - glorys_velocity_depth)))
        fields = [get_frame_field(dataset, name, time_idx, depth=level) for name in ('u', 'v')]
        if map_grid is not None:
            fields = [interpolate_glorys(field, *map_grid).where(map_mask) for field in fields]
        return tuple(field.values for field in fields)
    if velocity_type == 'ubar':
        fields = [get_frame_field(dataset, name, time_idx).values for name in ('ubar', 'vbar')]
    else:
        fields = [get_frame_field(dataset, name, time_idx, s_rho=velocity_layer).values
                  for name in ('u', 'v')]
    u, v = interp_to_rho(*fields)
    if 'angle' in dataset:
        angle = dataset.angle.values
        u, v = u * np.cos(angle) - v * np.sin(angle), u * np.sin(angle) + v * np.cos(angle)
    return u, v

# Helper function to plot velocity vectors
def plot_velocity_vectors(ax, lon, lat, expt, quiver_stride_val):
    """Plot velocity vectors based on velocity_type setting"""
    s = quiver_stride_val
    t_idx = time_idx_dict[expt]
    u_plot, v_plot = get_velocity_vectors(expt, t_idx)
    q = ax.quiver(lon[::s, ::s], lat[::s, ::s],
                  u_plot[::s, ::s], v_plot[::s, ::s],
                  transform=ccrs.PlateCarree(), zorder=2,
                  scale=50, width=0.003, color='white', alpha=0.6)
    ax.quiverkey(q, 0.5, -0.95, 1.0, '1 m/s', labelpos='E', coordinates='axes', color='black')
    return q

# Helper function to plot mean sea level pressure as solid contour lines (hPa)
def plot_msl_contours(ax, msl_data, lon2d, lat2d, levels=None, label=True):
    """Plot MSL contours on ax; returns (ContourSet, label texts) so callers can remove them."""
    if levels is None:
        if msl_contour_interval is not None:
            lo = np.floor(np.nanmin(msl_data) / msl_contour_interval) * msl_contour_interval
            hi = np.ceil(np.nanmax(msl_data) / msl_contour_interval) * msl_contour_interval
            levels = np.arange(lo, hi + msl_contour_interval, msl_contour_interval)
        else:
            levels = 10
    cs = ax.contour(lon2d, lat2d, msl_data, levels=levels, colors='k',
                     linewidths=0.8, transform=ccrs.PlateCarree(), zorder=5)
    clabels = ax.clabel(cs, inline=True, fontsize=7, fmt='%d') if label else []
    return cs, clabels

# Helper function to plot contour lines of the plotted variable (plot_var)
def plot_var_contour_lines(ax, data, lon2d, lat2d):
    """Plot plot_var contours on ax; returns (ContourSet, label texts) so callers can remove them."""
    cs = ax.contour(lon2d, lat2d, data, levels=var_contour_levels, colors=var_contour_color,
                     linewidths=0.8, transform=ccrs.PlateCarree(), zorder=5)
    clabels = ax.clabel(cs, inline=True, fontsize=7, fmt='%d') if var_contour_labels else []
    return cs, clabels

# Helper function to draw a field as pcolormesh or contourf, per plot_style
def plot_field(ax, lon, lat, data, cmap, vmin, vmax, shading='auto', zorder=1):
    """Draw data on ax; returns the mappable (QuadMesh or QuadContourSet) for colorbar use."""
    if plot_style == 'contourf':
        levels = np.linspace(vmin, vmax, contourf_levels + 1)
        return ax.contourf(lon, lat, data, levels=levels, cmap=cmap, extend='both',
                            transform=ccrs.PlateCarree(), zorder=zorder)
    return ax.pcolormesh(lon, lat, data, cmap=cmap, vmin=vmin, vmax=vmax,
                          transform=ccrs.PlateCarree(), shading=shading, zorder=zorder)

# Static plot (single frame)

if create_snapshot:
    # plot comparison if we have experiments loaded
    expt_list = [k for k in var_dict.keys() if k not in ('lon_rho', 'lat_rho', 'lon_u', 'lat_u', 'lon_v', 'lat_v')]
    lon_rho = var_dict.get('lon_rho')
    lat_rho = var_dict.get('lat_rho')

    if len(expt_list) > 0:
        # compute shared range across all experiments
        def get_values(data):
            return data.values if hasattr(data, 'values') else data
        
        if vmin is None:
            vmin = min(get_values(var_dict[expt])[~np.isnan(get_values(var_dict[expt]))].min() for expt in expt_list)
        if vmax is None:
            vmax = max(get_values(var_dict[expt])[~np.isnan(get_values(var_dict[expt]))].max() for expt in expt_list)

        projection = ccrs.SouthPolarStereo()
        n_plots = len(expt_list) + (1 if len(expt_list) > 1 else 0)
        fig, axs = plt.subplots(1, n_plots, figsize=(6*n_plots, 6),
                                subplot_kw={'projection': projection})
        if n_plots == 1:
            axs = [axs]

        def add_features(ax):
            ax.set_extent([-180, 180, -90, plot_max_lat], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, zorder=3, facecolor='lightgray')
            ax.add_feature(cfeature.NaturalEarthFeature(
                'physical', 'antarctic_ice_shelves_polys', '10m'),
                zorder=3, facecolor='white', edgecolor='black', linewidth=0.5)
            ax.coastlines(resolution='10m', zorder=4, linewidth=0.8)
            ax.gridlines(draw_labels=False, linewidth=0.5, linestyle='--', color='gray', alpha=0.5)

        # Plot individual experiments with shared color range
        s = quiver_stride
        for i, expt in enumerate(expt_list):
            data = get_values(var_dict[expt])
            im = plot_field(axs[i], lon_rho, lat_rho, data, settings['cmap'], vmin, vmax)

            if plot_var_contours:
                plot_var_contour_lines(axs[i], data, lon_rho, lat_rho)

            add_features(axs[i])
            if plot_currents:
                plot_velocity_vectors(axs[i], lon_rho, lat_rho, expt, quiver_stride)
            if plot_winds and era5_wind:
                ws = wind_quiver_stride
                qw = axs[i].quiver(
                    era5_wind['lon2d'][::ws, ::ws], era5_wind['lat2d'][::ws, ::ws],
                    era5_wind['u10'][::ws, ::ws], era5_wind['v10'][::ws, ::ws],
                    transform=ccrs.PlateCarree(), zorder=3,
                    scale=200, width=0.002, color='black', alpha=0.7)
                if i == 0:
                    axs[i].quiverkey(qw, 0.85, -0.1, 10, '10 m/s wind',
                                     labelpos='E', coordinates='axes', color='black')
            if plot_msl and era5_msl:
                plot_msl_contours(axs[i], era5_msl['msl'], era5_msl['lon2d'], era5_msl['lat2d'])
            if plot_wind_stress and expt in sustr_dict:
                qs = axs[i].quiver(
                    lon_rho[::s, ::s], lat_rho[::s, ::s],
                    sustr_dict[expt][::s, ::s], svstr_dict[expt][::s, ::s],
                    transform=ccrs.PlateCarree(), zorder=4,
                    scale=10, width=0.003, color='red', alpha=0.7)
                if i == 0:
                    axs[i].quiverkey(qs, 0.85, -0.2, 0.1, r'0.1 N m$^{-2}$ stress',
                                     labelpos='E', coordinates='axes', color='red')
            if plot_nextsim_stress and nextsim_stress:
                qn = axs[i].quiver(
                    lon_rho[::s, ::s], lat_rho[::s, ::s],
                    nextsim_stress['sustr'][::s, ::s], nextsim_stress['svstr'][::s, ::s],
                    transform=ccrs.PlateCarree(), zorder=4,
                    scale=10, width=0.003, color='green', alpha=0.7)
                if i == 0:
                    axs[i].quiverkey(qn, 0.85, -0.3, 0.1, r'0.1 N m$^{-2}$ neXtSIM',
                                     labelpos='E', coordinates='axes', color='green')
            plt.colorbar(im, ax=axs[i], label=f"{settings['long_name']} ({settings['units']})",
                         orientation='horizontal', pad=0.05, shrink=0.8)
            vel_label = f"Layer {velocity_layer}" if velocity_type == 'uv' else velocity_type.upper()
            if expt == 'GLORYS':
                depths = roms_datasets[expt].depth.values
                level = np.argmin(np.abs(depths - glorys_velocity_depth))
                vel_label = f"Depth {depths[level]:g} m"
            axs[i].set_title(f"Surface {settings['long_name']} - {expt}\n({vel_label})" if plot_currents else f"Surface {settings['long_name']} - {expt}")

        # Plot difference if we have at least 2 experiments
        var_diff = None
        if len(expt_list) >= 2:
            var_diff = var_dict[expt_list[0]] - var_dict[expt_list[1]]
            var_diff_values = get_values(var_diff)
            diff_max = np.nanmax(np.abs(var_diff_values))
            dmin = -diff_max if dmin is None else dmin
            dmax = diff_max if dmax is None else dmax
            im_diff = plot_field(axs[len(expt_list)], lon_rho, lat_rho, var_diff_values,
                                 cmocean.cm.balance, dmin, dmax)
            add_features(axs[len(expt_list)])
            if plot_currents:
                # plot difference vectors (u2-u1, v2-v1)
                u1, v1 = get_velocity_vectors(expt_list[1], time_idx_dict[expt_list[1]])
                u0, v0 = get_velocity_vectors(expt_list[0], time_idx_dict[expt_list[0]])
                du = (u0 - u1)[::s, ::s]
                dv = (v0 - v1)[::s, ::s]
                q_diff = axs[len(expt_list)].quiver(lon_rho[::s, ::s], lat_rho[::s, ::s], 
                                           du, dv,
                                           transform=ccrs.PlateCarree(), zorder=2,
                                           scale=50, width=0.003, color='white', alpha=0.6)
                axs[len(expt_list)].quiverkey(q_diff, 0.5, 0.5, 1.0, '1 m/s', labelpos='E', coordinates='axes', color='black')
            if plot_winds and era5_wind:
                ws = wind_quiver_stride
                axs[len(expt_list)].quiver(
                    era5_wind['lon2d'][::ws, ::ws], era5_wind['lat2d'][::ws, ::ws],
                    era5_wind['u10'][::ws, ::ws], era5_wind['v10'][::ws, ::ws],
                    transform=ccrs.PlateCarree(), zorder=3,
                    scale=200, width=0.002, color='black', alpha=0.7)
            if plot_msl and era5_msl:
                plot_msl_contours(axs[len(expt_list)], era5_msl['msl'], era5_msl['lon2d'], era5_msl['lat2d'])
            if plot_wind_stress and expt_list[1] in sustr_dict and expt_list[0] in sustr_dict:
                dsu = (sustr_dict[expt_list[1]] - sustr_dict[expt_list[0]])[::s, ::s]
                dsv = (svstr_dict[expt_list[1]] - svstr_dict[expt_list[0]])[::s, ::s]
                axs[len(expt_list)].quiver(
                    lon_rho[::s, ::s], lat_rho[::s, ::s], dsu, dsv,
                    transform=ccrs.PlateCarree(), zorder=4,
                    scale=10, width=0.003, color='red', alpha=0.7)
            if plot_nextsim_stress and nextsim_stress:
                axs[len(expt_list)].quiver(
                    lon_rho[::s, ::s], lat_rho[::s, ::s],
                    nextsim_stress['sustr'][::s, ::s], nextsim_stress['svstr'][::s, ::s],
                    transform=ccrs.PlateCarree(), zorder=4,
                    scale=10, width=0.003, color='green', alpha=0.7)
            plt.colorbar(im_diff, ax=axs[len(expt_list)],
                         label=f"{settings['long_name']} Difference ({settings['units']})",
                         orientation='horizontal', pad=0.05, shrink=0.8)
            axs[len(expt_list)].set_title(
                f"Net {settings['long_name']} Difference\n({expt_list[0]} - {expt_list[1]})"
            )

        # compute mean difference and include in suptitle
        mean_diff_str = ""
        if var_diff is not None:
            net_value = np.nanmean(get_values(var_diff))
            mean_diff_str = f" | Mean Difference: {net_value:.2f} {settings['units']}"

        frame_label = model_frames[expt_list[0]].label(time_idx_dict[expt_list[0]])
        fig.suptitle(f"Surface {settings['long_name']} Comparison - {frame_label}{mean_diff_str}", y=1.02)
        plt.tight_layout()
        #plt.show()
        # save figure in a subfolder named after the last experiment
        out_dir = os.path.join(path_fig, expt_list[-1])
        os.makedirs(out_dir, exist_ok=True)
        # display save path and filename
        date_str = pd.Timestamp(closest_time_dict[expt_list[0]]).strftime('%Y%m%d_%H%M')
        filename = f'surface_{plot_var}_{velocity_suffix}_{expt_list[0]}_comparison_{date_str}.png'
        print(f"Saving figure to: {os.path.join(out_dir, filename)}")
        fig.savefig(os.path.join(out_dir, filename), dpi=300, bbox_inches='tight')
    else:
        print("Error: Could not load any experiments.")

# Animation mode
if create_animation:
    vmin = settings['vmin']
    vmax = settings['vmax']
    dmin = settings['dmin']
    dmax = settings['dmax']
    expt_list_full = list(time_indices.keys())
    lon_rho = var_dict['lon_rho']
    lat_rho = var_dict['lat_rho']
    
    # Pre-compute vmin/vmax across all time steps
    vmin_global = float('inf')
    vmax_global = float('-inf')
    diff_max_global = 0
    
    for expt in expt_list_full:
        for index in time_indices[expt]:
            values = get_surface_field(roms_datasets[expt], index).values
            vmin_global = min(vmin_global, float(np.nanmin(values)))
            vmax_global = max(vmax_global, float(np.nanmax(values)))
    
    # Compute the spatial comparison statistic for all time steps.
    time_series_diff = []
    for t_idx in range(len(common_times)):
        # Get indices for this time in both datasets
        idx0 = time_indices[expt_list_full[0]][t_idx]
        idx1 = time_indices[expt_list_full[1]][t_idx]
        
        data0 = get_surface_field(roms_datasets[expt_list_full[0]], idx0).values
        data1 = get_surface_field(roms_datasets[expt_list_full[1]], idx1).values
        #diff = data1 - data0
        diff = data0 - data1
        time_series_diff.append(comparison_statistic(diff, use_rms_deviation))
        diff_max_global = max(diff_max_global, float(np.nanmax(np.abs(diff))))
    
    time_series_diff = np.array(time_series_diff)
    diff_max_global = max(diff_max_global, np.finfo(float).eps)
    vmin_global = vmin_global if vmin is None else vmin
    vmax_global = vmax_global if vmax is None else vmax
    dmin = -diff_max_global if dmin is None else dmin
    dmax = diff_max_global if dmax is None else dmax
    
    # Create figure with maps and time series
    plt.rcParams['animation.ffmpeg_path'] = 'ffmpeg'
    projection = ccrs.SouthPolarStereo()

    fig = plt.figure(figsize=(18, 8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.35], hspace=0.35, wspace=0.15)

    ax1   = fig.add_subplot(gs[0, 0], projection=projection)
    ax2   = fig.add_subplot(gs[0, 1], projection=projection)
    ax3   = fig.add_subplot(gs[0, 2], projection=projection)
    ax_ts = fig.add_subplot(gs[1, :])

    def add_features(ax):
        ax.set_extent([-180, 180, -90, plot_max_lat], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, zorder=3, facecolor='lightgray')
        ax.add_feature(cfeature.NaturalEarthFeature(
            'physical', 'antarctic_ice_shelves_polys', '10m'),
            zorder=3, facecolor='white', edgecolor='black', linewidth=0.5)
        ax.coastlines(resolution='10m', zorder=4, linewidth=0.8)
        ax.gridlines(draw_labels=False, linewidth=0.5, linestyle='--', color='gray', alpha=0.5)

    def to_display_vectors(lon, lat, u, v):
        """Rotate geographic (east/north) vectors into the map projection; set_UVC bypasses the automatic transform ax.quiver() applies on creation."""
        return projection.transform_vectors(ccrs.PlateCarree(), lon, lat, u, v)

    s = quiver_stride

    # --- Draw initial frame (frame 0) once, including colorbars ---
    idx0_init = time_indices[expt_list_full[0]][0]
    idx1_init = time_indices[expt_list_full[1]][0]
    data0_init = get_surface_field(roms_datasets[expt_list_full[0]], idx0_init).values
    data1_init = get_surface_field(roms_datasets[expt_list_full[1]], idx1_init).values
    diff_init  = data0_init - data1_init

    if plot_currents:
        u0_init, v0_init = get_velocity_vectors(expt_list_full[0], idx0_init)
        u1_init, v1_init = get_velocity_vectors(expt_list_full[1], idx1_init)

    im1 = plot_field(ax1, lon_rho, lat_rho, data0_init, settings['cmap'], vmin_global, vmax_global, shading='nearest')
    add_features(ax1)
    ax1.set_title(f"{expt_list_full[0]}")
    plt.colorbar(im1, ax=ax1, label=f"{settings['long_name']} ({settings['units']})",
                 orientation='vertical', pad=0.05, shrink=0.8)

    im2 = plot_field(ax2, lon_rho, lat_rho, data1_init, settings['cmap'], vmin_global, vmax_global, shading='nearest')
    add_features(ax2)
    ax2.set_title(f"{expt_list_full[1]}")
    plt.colorbar(im2, ax=ax2, label=f"{settings['long_name']} ({settings['units']})",
                 orientation='vertical', pad=0.05, shrink=0.8)

    if plot_var_contours:
        var_contours = {
            'ax1': plot_var_contour_lines(ax1, data0_init, lon_rho, lat_rho),
            'ax2': plot_var_contour_lines(ax2, data1_init, lon_rho, lat_rho),
        }

    im3 = plot_field(ax3, lon_rho, lat_rho, diff_init, cmocean.cm.balance,
                     dmin, dmax, shading='nearest')
    add_features(ax3)
    ax3.set_title(f"Diff.\n({expt_list_full[0]}\n- {expt_list_full[1]})", fontsize=8)
    plt.colorbar(im3, ax=ax3, label=f"Difference ({settings['units']})",
                 orientation='vertical', pad=0.05, shrink=0.8)

    # mutable handles so animate() can replace contourf artists (they can't be updated in place)
    im_handles = {'im1': im1, 'im2': im2, 'im3': im3}

    if plot_currents:
        q1 = ax1.quiver(lon_rho[::s, ::s], lat_rho[::s, ::s],
                        u0_init[::s, ::s], v0_init[::s, ::s],
                        transform=ccrs.PlateCarree(), zorder=2,
                        scale=50, width=0.003, color='white', alpha=0.6)
        q2 = ax2.quiver(lon_rho[::s, ::s], lat_rho[::s, ::s],
                        u1_init[::s, ::s], v1_init[::s, ::s],
                        transform=ccrs.PlateCarree(), zorder=2,
                        scale=50, width=0.003, color='white', alpha=0.6)
        q3 = ax3.quiver(lon_rho[::s, ::s], lat_rho[::s, ::s],
                        (u0_init - u1_init)[::s, ::s], (v0_init - v1_init)[::s, ::s],
                        transform=ccrs.PlateCarree(), zorder=2,
                        scale=50, width=0.003, color='white', alpha=0.6)

    if plot_wind_stress:
        sustr0_init, svstr0_init = interp_to_rho(
            get_frame_field(roms_datasets[expt_list_full[0]], 'sustr', idx0_init).values,
            get_frame_field(roms_datasets[expt_list_full[0]], 'svstr', idx0_init).values)
        sustr1_init, svstr1_init = interp_to_rho(
            get_frame_field(roms_datasets[expt_list_full[1]], 'sustr', idx1_init).values,
            get_frame_field(roms_datasets[expt_list_full[1]], 'svstr', idx1_init).values)
        qs1 = ax1.quiver(lon_rho[::s, ::s], lat_rho[::s, ::s],
                         sustr0_init[::s, ::s], svstr0_init[::s, ::s],
                         transform=ccrs.PlateCarree(), zorder=4,
                         scale=10, width=0.003, color='red', alpha=0.7)
        qs2 = ax2.quiver(lon_rho[::s, ::s], lat_rho[::s, ::s],
                         sustr1_init[::s, ::s], svstr1_init[::s, ::s],
                         transform=ccrs.PlateCarree(), zorder=4,
                         scale=10, width=0.003, color='red', alpha=0.7)
        ax1.quiverkey(qs1, 0.85, -0.2, 0.1, r'0.1 N m$^{-2}$ stress',
                      labelpos='E', coordinates='axes', color='red')

    if plot_nextsim_stress and nextsim_stress:
        nxt_frame_tidx = np.array([
            nxt_u_frames.index(t)
            for t in common_times
        ])
        nxt_tidx0 = int(nxt_frame_tidx[0])
        su_init, sv_init = interp_to_rho(
            nxt_u_frames.read('sustr', nxt_tidx0).values,
            nxt_v_frames.read('svstr', nxt_tidx0).values)
        qn1 = ax1.quiver(lon_rho[::s, ::s], lat_rho[::s, ::s],
                         su_init[::s, ::s], sv_init[::s, ::s],
                         transform=ccrs.PlateCarree(), zorder=4,
                         scale=10, width=0.003, color='green', alpha=0.7)
        qn2 = ax2.quiver(lon_rho[::s, ::s], lat_rho[::s, ::s],
                         su_init[::s, ::s], sv_init[::s, ::s],
                         transform=ccrs.PlateCarree(), zorder=4,
                         scale=10, width=0.003, color='green', alpha=0.7)
        ax1.quiverkey(qn1, 0.85, -0.3, 0.1, r'0.1 N m$^{-2}$ neXtSIM',
                      labelpos='E', coordinates='axes', color='green')

    if plot_winds and era5_wind:
        era5_frame_tidx = np.array([
            era5_u_frames.index(t)
            for t in common_times
        ])
        ws = wind_quiver_stride
        u10_init = era5_u_frames.read('u10', int(era5_frame_tidx[0])).values
        v10_init = era5_v_frames.read('v10', int(era5_frame_tidx[0])).values
        qw1 = ax1.quiver(era5_wind['lon2d'][::ws, ::ws], era5_wind['lat2d'][::ws, ::ws],
                         u10_init[::ws, ::ws], v10_init[::ws, ::ws],
                         transform=ccrs.PlateCarree(), zorder=3,
                         scale=200, width=0.002, color='black', alpha=0.7)
        qw2 = ax2.quiver(era5_wind['lon2d'][::ws, ::ws], era5_wind['lat2d'][::ws, ::ws],
                         u10_init[::ws, ::ws], v10_init[::ws, ::ws],
                         transform=ccrs.PlateCarree(), zorder=3,
                         scale=200, width=0.002, color='black', alpha=0.7)
        ax1.quiverkey(qw1, 0.85, -0.1, 10, '10 m/s wind', labelpos='E',
                      coordinates='axes', color='black')

    if plot_msl and era5_msl:
        msl_frame_tidx = np.array([
            msl_frames.index(t)
            for t in common_times
        ])
        msl_all_init = np.array([
            msl_frames.read('msl', int(index)).values / 100.0 for index in msl_frame_tidx
        ])
        if msl_contour_interval is not None:
            _msl_lo = np.floor(np.nanmin(msl_all_init) / msl_contour_interval) * msl_contour_interval
            _msl_hi = np.ceil(np.nanmax(msl_all_init) / msl_contour_interval) * msl_contour_interval
            msl_levels = np.arange(_msl_lo, _msl_hi + msl_contour_interval, msl_contour_interval)
        else:
            msl_levels = 10
        msl_contours = {
            'ax1': plot_msl_contours(ax1, msl_all_init[0], era5_msl['lon2d'], era5_msl['lat2d'], levels=msl_levels),
            'ax2': plot_msl_contours(ax2, msl_all_init[0], era5_msl['lon2d'], era5_msl['lat2d'], levels=msl_levels),
        }

    # Time series: drawn once, only the dot is updated each frame
    statistic_label = 'Root mean square deviation' if use_rms_deviation else 'Mean Difference'
    ax_ts.plot(common_times, time_series_diff, 'b-', linewidth=2, label=statistic_label)
    ax_ts.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ts_dot, = ax_ts.plot([common_times[0]], [time_series_diff[0]], 'ro', ms=10, zorder=5,
                         label='Current Frame')
    ax_ts.set_xlabel('Time')
    ax_ts.set_ylabel(
        f'{statistic_label} ({settings["units"]})' if use_rms_deviation
        else f'Mean {settings["long_name"]} Difference ({settings["units"]})')
    ax_ts.grid(True, alpha=0.3)
    ax_ts.legend(loc='upper left')

    anim_title = fig.suptitle(
        f"Surface {settings['long_name']} - "
        f"{model_frames[expt_list_full[0]].label(idx0_init)}", fontsize=14)

    # --- Animate: only update data, never recreate artists or colorbars ---
    def animate(frame):
        idx0 = time_indices[expt_list_full[0]][frame]
        idx1 = time_indices[expt_list_full[1]][frame]

        data0 = get_surface_field(roms_datasets[expt_list_full[0]], idx0).values
        data1 = get_surface_field(roms_datasets[expt_list_full[1]], idx1).values
        #diff  = data1 - data0
        diff  = data0 - data1

        if plot_style == 'contourf':
            # contourf artists have no set_array equivalent, so remove and redraw each frame
            im_handles['im1'].remove()
            im_handles['im2'].remove()
            im_handles['im3'].remove()
            im_handles['im1'] = plot_field(ax1, lon_rho, lat_rho, data0, settings['cmap'], vmin_global, vmax_global)
            im_handles['im2'] = plot_field(ax2, lon_rho, lat_rho, data1, settings['cmap'], vmin_global, vmax_global)
            im_handles['im3'] = plot_field(ax3, lon_rho, lat_rho, diff, cmocean.cm.balance,
                                           dmin, dmax)
        else:
            im_handles['im1'].set_array(data0.ravel())
            im_handles['im2'].set_array(data1.ravel())
            im_handles['im3'].set_array(diff.ravel())

        if plot_var_contours:
            for key, ax_m, data_now in (('ax1', ax1, data0), ('ax2', ax2, data1)):
                cs_old, _ = var_contours[key]
                cs_old.remove()  # also removes its clabel texts internally
                var_contours[key] = plot_var_contour_lines(ax_m, data_now, lon_rho, lat_rho)

        if plot_currents:
            u0, v0 = get_velocity_vectors(expt_list_full[0], idx0)
            u1, v1 = get_velocity_vectors(expt_list_full[1], idx1)
            u0d, v0d = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], u0[::s, ::s], v0[::s, ::s])
            u1d, v1d = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], u1[::s, ::s], v1[::s, ::s])
            dud, dvd = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], (u0 - u1)[::s, ::s], (v0 - v1)[::s, ::s])
            q1.set_UVC(u0d, v0d)
            q2.set_UVC(u1d, v1d)
            q3.set_UVC(dud, dvd)

        if plot_winds and era5_wind:
            et = int(era5_frame_tidx[frame])
            u10 = era5_u_frames.read('u10', et).values
            v10 = era5_v_frames.read('v10', et).values
            u10d, v10d = to_display_vectors(era5_wind['lon2d'][::ws, ::ws], era5_wind['lat2d'][::ws, ::ws],
                                             u10[::ws, ::ws], v10[::ws, ::ws])
            qw1.set_UVC(u10d, v10d)
            qw2.set_UVC(u10d, v10d)

        if plot_msl and era5_msl:
            mt = int(msl_frame_tidx[frame])
            msl_frame = msl_frames.read('msl', mt).values / 100.0
            for key, ax_m in (('ax1', ax1), ('ax2', ax2)):
                cs_old, _ = msl_contours[key]
                cs_old.remove()  # also removes its clabel texts internally
                msl_contours[key] = plot_msl_contours(ax_m, msl_frame, era5_msl['lon2d'], era5_msl['lat2d'], levels=msl_levels)

        if plot_wind_stress:
            su0, sv0 = interp_to_rho(
                get_frame_field(roms_datasets[expt_list_full[0]], 'sustr', idx0).values,
                get_frame_field(roms_datasets[expt_list_full[0]], 'svstr', idx0).values)
            su1, sv1 = interp_to_rho(
                get_frame_field(roms_datasets[expt_list_full[1]], 'sustr', idx1).values,
                get_frame_field(roms_datasets[expt_list_full[1]], 'svstr', idx1).values)
            su0d, sv0d = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], su0[::s, ::s], sv0[::s, ::s])
            su1d, sv1d = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], su1[::s, ::s], sv1[::s, ::s])
            qs1.set_UVC(su0d, sv0d)
            qs2.set_UVC(su1d, sv1d)

        if plot_nextsim_stress and nextsim_stress:
            nt = int(nxt_frame_tidx[frame])
            snu, snv = interp_to_rho(
                nxt_u_frames.read('sustr', nt).values,
                nxt_v_frames.read('svstr', nt).values)
            snud, snvd = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], snu[::s, ::s], snv[::s, ::s])
            qn1.set_UVC(snud, snvd)
            qn2.set_UVC(snud, snvd)

        ts_dot.set_data([common_times[frame]], [time_series_diff[frame]])
        anim_title.set_text(
            f"Surface {settings['long_name']} - {model_frames[expt_list_full[0]].label(idx0)}")

        return list(im_handles.values()) + [ts_dot]

    anim = FuncAnimation(fig, animate, frames=len(common_times),
                         interval=animation_interval, blit=False, repeat=True)
    
    # Save animation
    out_dir = os.path.join(path_fig, expt_list_full[-1])
    os.makedirs(out_dir, exist_ok=True)
    
    date_start = pd.Timestamp(common_times[0]).strftime('%Y%m%d')
    date_end   = pd.Timestamp(common_times[-1]).strftime('%Y%m%d')
    figname = os.path.join(out_dir, f"surface_{plot_var}_{velocity_suffix}_{expt_list_full[0]}_animation_{date_start}_{date_end}.mp4")
    print(f"Creating animation: {figname}")
    FFwriter = animation.FFMpegWriter(fps=animation_fps)
    anim.save(figname, writer=FFwriter, dpi=150)
    print(f"Animation saved to: {figname}")

if map_rmsd or section_rmsd:
    rmsd_out_dir = os.path.join(path_fig, expts[runs[-1]])
    os.makedirs(rmsd_out_dir, exist_ok=True)

    def rmsd_pair_times(expt):
        return common_frame_times({expt: model_frames[expt],
                                   'GLORYS': model_frames['GLORYS']})

    def save_rmsd_plot(series, name, title, units):
        fig, ax = plt.subplots(figsize=(12, 5), layout='constrained')
        for index, (expt, (times, values)) in enumerate(series.items()):
            color = plt.get_cmap('turbo_r')((index + 0.5) / len(series))
            ax.plot(times, values, label=expt, color=color)
        ax.set_xlabel('Time')
        ax.set_ylabel(f"Root mean square deviation ({units})" if units
                      else "Root mean square deviation")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        filename = os.path.join(rmsd_out_dir, f"{name}_GLORYS_{time_description}.png")
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved RMSD time series: {filename}")

if map_rmsd:
    print("Plotting map RMSD time series...", flush=True)
    map_rmsd_series = {}
    for expt in rmsd_experiments:
        dataset = roms_datasets[expt]
        grid = (dataset.lon_rho.values, dataset.lat_rho.values)
        visible = (np.asarray(dataset.mask_rho.values) > 0) & (grid[1] <= plot_max_lat)
        times = rmsd_pair_times(expt)
        values = []
        for time in times:
            roms_field = get_surface_field(dataset, model_frames[expt].index(time),
                                           comparison_grid=False).values
            glorys_field = get_surface_field(
                roms_datasets['GLORYS'], model_frames['GLORYS'].index(time),
                comparison_grid=False)
            reference_field = interpolate_glorys(glorys_field, *grid).values
            values.append(comparison_statistic((roms_field - reference_field)[visible], True))
        map_rmsd_series[expt] = (times, values)
    save_rmsd_plot(map_rmsd_series, f"map_rmsd_{plot_var}",
                   f"Surface {settings['long_name']} RMS deviation vs GLORYS "
                   f"(latitude <= {plot_max_lat:g} degrees)",
                   settings['units'])

if any((create_section_snapshot, create_section_animation, section_rmsd,
        create_combined_map_section_snapshot, create_combined_map_section_animation)):
    if not roms_datasets:
        raise ValueError("Cannot create a cross-section: no experiments were loaded")
    if not (-90 <= section_lat_min < section_lat_max <= 90) or section_points < 2:
        raise ValueError("Choose increasing section latitudes between -90 and 90 and at least two points")
    if section_max_depth is not None and section_max_depth <= 0:
        raise ValueError("section_max_depth must be positive or None")

    section_settings = var_settings.get(section_var, {})
    section_cmap = section_settings.get('cmap', cmocean.cm.balance)
    section_vmin = section_settings.get('vmin')
    section_vmax = section_settings.get('vmax')
    section_latitudes = np.linspace(section_lat_min, section_lat_max, section_points)
    section_projection = ccrs.SouthPolarStereo()
    section_target = section_projection.transform_points(
        ccrs.PlateCarree(), np.full(section_points, section_longitude), section_latitudes)
    if create_section_snapshot or create_section_animation or section_rmsd:
        section_experiments = list(roms_datasets)
        if create_section_animation and len(section_experiments) != 2:
            raise ValueError("Section comparison animations require exactly two distinct experiments")
    else:
        if len(runs) < 2:
            raise ValueError("Combined map-section plots require two elements in runs")
        section_experiments = [expts[runs[1]]]
    section_times = {expt: model_frames[expt].times
                     for expt in section_experiments}

    def prepare_section_grid(dataset):
        if 'depth' in dataset.dims:
            if 'depth' not in dataset[section_var].dims:
                raise ValueError(f"{section_var} must have a depth dimension for a section")
            return None
        field = dataset[section_var]
        vertical_dims = [dim for dim in ('s_rho', 's_w') if dim in field.dims]
        if len(vertical_dims) != 1 or set(field.dims) != {
                'ocean_time', vertical_dims[0], 'eta_rho', 'xi_rho'}:
            raise ValueError(f"{section_var} must be a time-dependent 3D variable on the rho horizontal grid")
        vertical_dim = vertical_dims[0]
        lon = dataset['lon_rho'].values
        lat = dataset['lat_rho'].values
        projected = section_projection.transform_points(ccrs.PlateCarree(), lon, lat)
        x = projected[..., 0].ravel()
        y = projected[..., 1].ravel()
        rows, cols = lon.shape
        corners = np.arange(rows * cols).reshape(rows, cols)
        lower_left = corners[:-1, :-1].ravel()
        lower_right = corners[:-1, 1:].ravel()
        upper_left = corners[1:, :-1].ravel()
        upper_right = corners[1:, 1:].ravel()
        triangles = np.concatenate((
            np.column_stack((lower_left, lower_right, upper_right)),
            np.column_stack((lower_left, upper_right, upper_left))))
        wet = (np.asarray(dataset['mask_rho'].values).ravel() > 0)
        wet &= np.isfinite(dataset['h'].values.ravel()) & (dataset['h'].values.ravel() > 0)
        triangulation = mtri.Triangulation(x, y, triangles, mask=~wet[triangles].all(axis=1))
        triangle_indices = triangulation.get_trifinder()(section_target[:, 0], section_target[:, 1])
        valid = triangle_indices >= 0
        if not valid.any():
            raise ValueError(f"The section does not intersect the wet ROMS grid at longitude {section_longitude}")
        vertices = triangles[triangle_indices[valid]]
        px = section_target[valid, 0]
        py = section_target[valid, 1]
        x0, x1, x2 = (x[vertices[:, index]] for index in range(3))
        y0, y1, y2 = (y[vertices[:, index]] for index in range(3))
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        weight0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denominator
        weight1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denominator
        weights = np.column_stack((weight0, weight1, 1 - weight0 - weight1))
        return vertical_dim, valid, vertices, weights

    section_grids = {expt: prepare_section_grid(roms_datasets[expt])
                     for expt in section_experiments}

    def interpolate_section(values, grid):
        _, valid, vertices, weights = grid
        values = np.asarray(values, dtype=float)
        flattened = values.reshape(values.shape[:-2] + (-1,))
        result = np.full(values.shape[:-2] + (section_points,), np.nan)
        result[..., valid] = np.sum(flattened[..., vertices] * weights, axis=-1)
        return result

    def read_section(expt, time_index):
        dataset = roms_datasets[expt]
        if expt == 'GLORYS':
            return glorys_section(model_frames[expt], section_var, time_index,
                                  section_longitude, section_latitudes, section_max_depth)
        grid = section_grids[expt]
        vertical_dim = grid[0]
        stretching = 'Cs_r' if vertical_dim == 's_rho' else 'Cs_w'
        values = get_frame_field(dataset, section_var, time_index).transpose(
            vertical_dim, 'eta_rho', 'xi_rho').values
        section_values = interpolate_section(values, grid)
        depth = interpolate_section(dataset['h'].values, grid)
        surface = interpolate_section(get_frame_field(dataset, 'zeta', time_index).values, grid)
        s = dataset[vertical_dim].values[:, None]
        curve = dataset[stretching].values[:, None]
        hc = float(dataset['hc'].values)
        transform = int(dataset['Vtransform'].values)
        if transform == 1:
            z0 = hc * s + (depth - hc) * curve
            z = z0 + surface * (1 + z0 / depth)
        elif transform == 2:
            z0 = (hc * s + depth * curve) / (hc + depth)
            z = surface + (surface + depth) * z0
        else:
            raise ValueError(f"Unsupported ROMS Vtransform: {transform}")
        return section_values, z

    def draw_section(ax, values, depths, norm, cmap, title):
        invalid = ~np.isfinite(values) | ~np.isfinite(depths)
        if invalid.all():
            raise ValueError(f"No finite {section_var} section values for {title}")
        plot_depths = np.where(np.isfinite(depths), depths, 0.0)
        ax.clear()
        plot_latitudes = np.broadcast_to(section_latitudes, plot_depths.shape)
        ax.contourf(plot_latitudes, plot_depths, np.ma.masked_where(invalid, values),
                    levels=np.linspace(norm.vmin, norm.vmax, contourf_levels + 1),
                    cmap=cmap, norm=norm, extend='both')
        ax.set_xlim(section_lat_min, section_lat_max)
        if section_max_depth is not None:
            ax.set_ylim(-section_max_depth, 0)
        ax.set_xlabel('Latitude (degrees north)')
        ax.set_ylabel('Depth (m)')
        ax.set_title(title)

    def read_section_difference(frame_time, experiments=None):
        first, second = section_experiments if experiments is None else experiments
        values0, depths0 = read_section(first, model_frames[first].index(frame_time))
        values1, depths1 = read_section(second, model_frames[second].index(frame_time))
        interpolated = np.full(values0.shape, np.nan)
        for column in range(section_points):
            valid_depth = np.isfinite(depths1[:, column])
            if not valid_depth.any():
                continue
            z = depths1[valid_depth, column]
            values = values1[valid_depth, column]
            order = np.argsort(z)
            # Retain missing values to avoid interpolating across masked layers.
            interpolated[:, column] = np.interp(
                depths0[:, column], z[order], values[order], left=np.nan, right=np.nan)
        difference = values0 - interpolated
        difference[~np.isfinite(depths0)] = np.nan
        return difference, depths0

    def plot_section_frame(fig, axes, frame_time, norm, experiments=None):
        experiments = section_experiments if experiments is None else experiments
        for ax, expt in zip(axes, experiments):
            time_index = model_frames[expt].index(frame_time)
            values, depths = read_section(expt, time_index)
            draw_section(ax, values, depths, norm, section_cmap,
                         f"{expt}\n{model_frames[expt].label(time_index)}")
        fig.suptitle(f"{section_var} cross-section at {section_longitude:g} degrees east")

    def make_section_figure(frame_time, range_times=None, comparison=False):
        initial = [read_section(expt, model_frames[expt].index(frame_time))[0]
                   for expt in section_experiments]
        if range_times is not None and (section_vmin is None or section_vmax is None):
            for time in range_times:
                initial.extend(read_section(expt, model_frames[expt].index(time))[0]
                               for expt in section_experiments)
        finite = np.concatenate([values[np.isfinite(values)] for values in initial])
        if finite.size == 0:
            raise ValueError(f"No finite {section_var} values found along the section")
        lower = float(np.min(finite)) if section_vmin is None else section_vmin
        upper = float(np.max(finite)) if section_vmax is None else section_vmax
        if lower == upper and section_vmin is None and section_vmax is None:
            padding = max(abs(lower) * 0.01, 1e-12)
            lower, upper = lower - padding, upper + padding
        if lower >= upper:
            raise ValueError(f"var_settings[{section_var!r}]['vmin'] must be less than 'vmax'")
        norm = Normalize(vmin=lower, vmax=upper)
        if comparison:
            fig = plt.figure(figsize=(21, 9), layout='constrained')
            grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.35])
            axes = [fig.add_subplot(grid[0, column]) for column in range(3)]
            axes.append(fig.add_subplot(grid[1, :]))
        else:
            fig, axes = plt.subplots(1, len(section_experiments), squeeze=False,
                                     figsize=(7 * len(section_experiments), 6), layout='constrained')
            axes = axes[0]
        metadata = roms_datasets[section_experiments[0]][section_var].attrs
        label = section_settings.get('long_name', metadata.get('long_name', section_var))
        units = section_settings.get('units', metadata.get('units'))
        if units:
            label += f" ({units})"
        fig.colorbar(ScalarMappable(norm=norm, cmap=section_cmap),
                     ax=list(axes[:len(section_experiments)]), label=label)
        plot_section_frame(fig, axes, frame_time, norm)
        return fig, axes, norm

    section_out_dir = os.path.join(path_fig, section_experiments[-1])
    os.makedirs(section_out_dir, exist_ok=True)
    depth_suffix = f"_maxdepth{section_max_depth:g}" if section_max_depth is not None else "_fulldepth"
    section_name = (f"section_{section_var}_lon{section_longitude:g}{depth_suffix}_"
                    f"{section_experiments[0]}_{time_description}")

    if create_section_snapshot:
        snapshot_time = pd.to_datetime(selected_date)
        section_fig, _, _ = make_section_figure(snapshot_time)
        actual_time = section_times[section_experiments[0]][
            model_frames[section_experiments[0]].index(snapshot_time)]
        section_path = os.path.join(section_out_dir, f"{section_name}_{actual_time:%Y%m%d_%H%M}.png")
        print(f"Saving cross-section: {section_path}")
        section_fig.savefig(section_path, dpi=300, bbox_inches='tight')
        plt.close(section_fig)

    if create_section_animation:
        frames = common_frame_times(
            model_frames, animation_start, animation_end, animation_time_delta)
        section_statistics = []
        section_difference_max = 0.0
        for frame_time in frames:
            difference, depths = read_section_difference(frame_time)
            visible = np.isfinite(difference) & np.isfinite(depths) & (depths <= 0)
            if section_max_depth is not None:
                visible &= depths >= -section_max_depth
            if not visible.any():
                raise ValueError(f"No shared finite {section_var} section values within "
                                 f"the displayed depth range at {frame_time}")
            section_statistics.append(comparison_statistic(difference[visible], use_rms_deviation))
            section_difference_max = max(
                section_difference_max, float(np.max(np.abs(difference[visible]))))
        section_difference_max = max(section_difference_max, np.finfo(float).eps)
        section_diff_norm = Normalize(
            vmin=section_settings.get('dmin') if section_settings.get('dmin') is not None
            else -section_difference_max,
            vmax=section_settings.get('dmax') if section_settings.get('dmax') is not None
            else section_difference_max)
        if section_diff_norm.vmin >= section_diff_norm.vmax:
            raise ValueError(f"var_settings[{section_var!r}]['dmin'] must be less than 'dmax'")
        section_fig, section_axes, section_norm = make_section_figure(
            frames[0], frames[1:], comparison=True)
        section_units = section_settings.get(
            'units', roms_datasets[section_experiments[0]][section_var].attrs.get('units'))
        difference_label = f"Difference ({section_units})" if section_units else "Difference"
        section_fig.colorbar(ScalarMappable(norm=section_diff_norm, cmap=cmocean.cm.balance),
                             ax=section_axes[2], label=difference_label)
        section_ts_ax = section_axes[3]
        section_ts_ax.plot(frames, section_statistics, color='black')
        section_ts_ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        section_time_marker = section_ts_ax.axvline(frames[0], color='red', linestyle='--')
        section_statistic_marker, = section_ts_ax.plot(
            [frames[0]], [section_statistics[0]], 'ro')
        section_ts_ax.set_xlabel('Time')
        section_statistic_label = ('Root mean square deviation' if use_rms_deviation
                                   else 'Mean difference')
        section_ts_ax.set_ylabel(
            f"{section_statistic_label} ({section_units})" if section_units
            else section_statistic_label)
        section_ts_ax.set_title(
            f"{section_statistic_label}: {section_experiments[0]} - {section_experiments[1]}")
        section_ts_ax.grid(alpha=0.3)

        def animate_section(frame):
            plot_section_frame(section_fig, section_axes, frames[frame], section_norm)
            difference, depths = read_section_difference(frames[frame])
            draw_section(section_axes[2], difference, depths, section_diff_norm, cmocean.cm.balance,
                         f"Difference: {section_experiments[0]} - {section_experiments[1]}\n"
                         f"{section_statistic_label}: {section_statistics[frame]:.3g}"
                         f"{' ' + section_units if section_units else ''}")
            section_time_marker.set_xdata([frames[frame], frames[frame]])
            section_statistic_marker.set_data([frames[frame]], [section_statistics[frame]])

        animate_section(0)
        section_anim = FuncAnimation(section_fig, animate_section, frames=len(frames),
                                     interval=animation_interval, blit=False, repeat=True)
        section_path = os.path.join(
            section_out_dir, f"{section_name}_{frames[0]:%Y%m%d}_{frames[-1]:%Y%m%d}.mp4")
        print(f"Creating cross-section animation: {section_path}")
        section_anim.save(section_path, writer=animation.FFMpegWriter(fps=animation_fps), dpi=150)
        plt.close(section_fig)
        print(f"Cross-section animation saved to: {section_path}")

    if section_rmsd:
        print("Plotting section RMSD time series...", flush=True)
        section_rmsd_series = {}
        for expt in rmsd_experiments:
            times = rmsd_pair_times(expt)
            values = []
            for time in times:
                difference, depths = read_section_difference(time, (expt, 'GLORYS'))
                visible = np.isfinite(depths) & (depths <= 0)
                if section_max_depth is not None:
                    visible &= depths >= -section_max_depth
                values.append(comparison_statistic(difference[visible], True))
            section_rmsd_series[expt] = (times, values)
        section_units = section_settings.get(
            'units', roms_datasets[rmsd_experiments[0]][section_var].attrs.get('units'))
        save_rmsd_plot(
            section_rmsd_series,
            f"section_rmsd_{section_var}_lon{section_longitude:g}{depth_suffix}",
            f"{section_var} section RMS deviation vs GLORYS "
            f"({section_longitude:g} degrees east)", section_units)

# Combined output keeps the second selected experiment, sharing the section reader.
if create_combined_map_section_snapshot or create_combined_map_section_animation:
    if len(runs) < 2:
        raise ValueError("Combined map-section plots require runs=[map_expt, section_expt]")
    combined_expt = expts[runs[1]]
    combined_dataset = roms_datasets[combined_expt]
    combined_model = model_frames[combined_expt]
    combined_settings = var_settings[section_var]
    combined_out_dir = os.path.join(path_fig, combined_expt)
    os.makedirs(combined_out_dir, exist_ok=True)
    combined_name = (f"map_section_{section_var}_lon{section_longitude:g}"
                     f"{depth_suffix}_{combined_expt}_{time_description}")
    if combined_expt == 'GLORYS':
        combined_lon, combined_lat = np.meshgrid(
            combined_dataset.longitude.values, combined_dataset.latitude.values)
    else:
        combined_lon = combined_dataset.lon_rho.values
        combined_lat = combined_dataset.lat_rho.values

    def make_combined_figure(frame_times):
        finite_min, finite_max = np.inf, -np.inf
        for time in frame_times:
            index = combined_model.index(time)
            for values in (read_section(combined_expt, index)[0],
                           get_surface_field(combined_dataset, index, section_var,
                                             comparison_grid=False).values):
                finite = values[np.isfinite(values)]
                if finite.size:
                    finite_min = min(finite_min, float(finite.min()))
                    finite_max = max(finite_max, float(finite.max()))
        if not np.isfinite(finite_min):
            raise ValueError(f"No finite {section_var} data for the combined plot")
        lower = combined_settings['vmin'] if combined_settings['vmin'] is not None else finite_min
        upper = combined_settings['vmax'] if combined_settings['vmax'] is not None else finite_max
        if lower == upper:
            lower, upper = lower - 1e-12, upper + 1e-12
        norm = Normalize(lower, upper)
        fig = plt.figure(figsize=(16, 6), layout='constrained')
        map_ax = fig.add_subplot(121, projection=ccrs.SouthPolarStereo())
        section_ax = fig.add_subplot(122)
        label = f"{combined_settings['long_name']} ({combined_settings['units']})"
        fig.colorbar(ScalarMappable(norm=norm, cmap=section_cmap),
                     ax=[map_ax, section_ax], label=label)

        def draw(frame):
            index = combined_model.index(frame_times[frame])
            map_ax.clear()
            map_ax.set_extent([-180, 180, -90, plot_max_lat], crs=ccrs.PlateCarree())
            map_ax.add_feature(cfeature.LAND, zorder=3, facecolor='lightgray')
            map_ax.coastlines(resolution='10m', zorder=4, linewidth=0.8)
            surface = get_surface_field(combined_dataset, index, section_var,
                                        comparison_grid=False).values
            plot_field(map_ax, combined_lon, combined_lat, surface,
                       section_cmap, lower, upper)
            map_ax.plot(np.full(section_points, section_longitude), section_latitudes,
                        'k-', transform=ccrs.PlateCarree(), zorder=5)
            map_ax.set_title(f"Surface {combined_settings['long_name']}")
            # The same interpolation and ROMS Vtransform as standalone sections.
            plot_section_frame(fig, [section_ax], frame_times[frame], norm,
                               experiments=[combined_expt])
            fig.suptitle(f"{combined_expt}: {combined_model.label(index)}")

        draw(0)
        return fig, draw

    if create_combined_map_section_snapshot:
        frame_time = combined_model.times[combined_model.index(selected_date)]
        combined_fig, _ = make_combined_figure([frame_time])
        filename = os.path.join(combined_out_dir, f"{combined_name}_{frame_time:%Y%m%d_%H%M}.png")
        combined_fig.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close(combined_fig)
        print(f"Saved: {filename}")

    if create_combined_map_section_animation:
        combined_frames = common_frame_times(
            {combined_expt: combined_model}, animation_start, animation_end, animation_time_delta)
        combined_fig, draw_combined = make_combined_figure(combined_frames)
        combined_anim = FuncAnimation(combined_fig, draw_combined, frames=len(combined_frames),
                                      interval=animation_interval, blit=False)
        filename = os.path.join(
            combined_out_dir, f"{combined_name}_{combined_frames[0]:%Y%m%d}_"
            f"{combined_frames[-1]:%Y%m%d}.mp4")
        combined_anim.save(filename, writer=animation.FFMpegWriter(fps=animation_fps), dpi=100)
        plt.close(combined_fig)
        print(f"Saved: {filename}")

for dataset in roms_datasets.values():
    dataset.close()


plt.close('all')
print(f"Elapsed time: {(perf_counter() - script_start_time) / 60:.2f} minutes")
