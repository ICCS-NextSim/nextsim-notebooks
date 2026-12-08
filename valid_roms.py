# script to validate roms against observations and ROMS simulations themselves
# using xarray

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

plt.close('all')

runs=[1,10] # index of experiments to compare (1-based index)
runs=[8,9] # ice vs no ice heat
runs=[5,11]
runs=[12,18]
#runs=[10,12]
runs=[12,31]
#runs=[33,33]

# figure or video goes in the folder of the last expt

expts = [
'26km_romsIce_20130102','26km_romsBBM_20130102','26km_netDiff_20130102','26km_netTNUDG_5.0'     ,'26km_netNewWinds',       # 5 
'26km_netQCorrection'  ,'26km_netNonIce'       ,'26km_netQCorrEra5'    ,'26km_nNonIceQCorr'     ,'26km_bulkD2m'    ,       # 10
'26km_netD2mNonSol'    ,'26km_netD2mQCorrEra5' ,'26km_nD2mNonIce'      ,'26km_nD2mNonIceQC'     ,'26km_nNosFixedM40',      # 15
'26km_nNosFixed0'      ,'26km_nNosFixedM200'   ,'26km_nNosExchange'    ,'26km_nNosExNoQC'       ,'26km_nNosExCsens5e4',    # 20
'26km_nNosExCsens1e2'  ,'26km_nNosExCsens1e5'  ,'26km_nNosExCsens1e4'  ,'26km_nQC_20180801'     ,'26km_nEx_20180801',      # 25
'26km_nNLFlxCooling'   ,'26km_nEx_20180401'    ,'26km_queue_test'      ,'26km_nFixA400_20180401','26km_nFixA1000_20180401', # 30  26km_queue_test=26km_nFixA200_20180401
'26km_nF1000HSIMT'     ,'26km_nbbm52km'        ,'26km_nQCE5timeStep'
]

runs=np.array(runs)-1

# Output settings
create_animation = False # maps animation
create_snapshot = False
create_section_animation = True
create_section_snapshot = False
create_combined_map_section_snapshot = False
create_combined_map_section_animation = False

# Select target date and time (closest record will be plotted)
# Format: 'YYYY-MM-DD HH:MM:SS'
selected_date = '2018-08-29 00:00:00'

# Experiment for combined map-section plot
# Uses the second element of 'runs': runs[1]
# Examples:
#   runs=[12,12]  -> both map and section use experiment 12
#   runs=[12,18]  -> map uses 12, section uses 18

# Animation time period (None = use full overlapping range)
# Format: 'YYYY-MM-DD HH:MM:SS' or None
animation_start = '2018-04-01 00:00:00' # None
animation_end   = '2018-04-10 00:00:00' # None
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
        'units': 'g/kg',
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


def get_surface_field(dataset, time_idx=None):
    field = dataset[plot_var]
    if 's_rho' in field.dims:
        field = field.isel(s_rho=-1)
    if time_idx is not None:
        field = field.isel(ocean_time=time_idx)
    return field


def interp_to_rho(u_raw, v_raw):
    """Interpolate u/v from staggered grids to rho grid."""
    u_int = 0.5 * (u_raw[:, :-1] + u_raw[:, 1:])
    u = np.pad(u_int, ((0, 0), (1, 1)), mode='edge')
    v_int = 0.5 * (v_raw[:-1, :] + v_raw[1:, :])
    v = np.pad(v_int, ((1, 1), (0, 0)), mode='edge')
    return u, v

if not any((create_animation, create_snapshot, create_section_animation, create_section_snapshot, 
            create_combined_map_section_snapshot, create_combined_map_section_animation)):
    print("No output selected.")
    exit()

# load ROMS output for all experiments
var_dict = {}
time_idx_dict = {}
ubar_dict = {}
vbar_dict = {}
sustr_dict = {}
svstr_dict = {}
closest_time_dict = {}
roms_datasets = {}

for ex in runs:
    expt=expts[ex]

    # define the path to the ROMS output file
    roms_file = f"{path_roms_sim}{expt}/output/roms_his.nc"
    
    # check if the file exists
    if not os.path.isfile(roms_file):
        print(f"ROMS output file not found for experiment: {expt}")
        continue
    
    # load the ROMS output using xarray
    roms_data = xr.open_dataset(roms_file, decode_times=True)
    roms_datasets[expt] = roms_data
    
    if create_animation:
        # For animation, we need all time steps, so store the full dataset
        time_values = pd.to_datetime(roms_data["ocean_time"].values)
        print(f"{expt}: Available time range: {time_values[0]} to {time_values[-1]}")
    if create_snapshot:
        # find the time index closest to selected_date
        time_values = pd.to_datetime(roms_data["ocean_time"].values)
        target_time = pd.to_datetime(selected_date)
        time_idx = np.abs((time_values - target_time).total_seconds()).argmin()
        closest_time = time_values[time_idx]
        
        print(f"{expt}: Selected {selected_date}, closest time is {closest_time}")
        
        # extract surface variable at closest time (s_rho=74 is surface, s_rho=0 is bottom)
        var_dict[expt] = get_surface_field(roms_data, time_idx)
        closest_time_dict[expt] = closest_time
        time_idx_dict[expt] = time_idx
        # store lon/lat from first loaded experiment
        if 'lon_rho' not in var_dict:
            var_dict['lon_rho'] = roms_data['lon_rho'].values
            var_dict['lat_rho'] = roms_data['lat_rho'].values
        
        # extract ubar and vbar (depth-averaged velocities)
        if 'ubar' in roms_data.data_vars and 'vbar' in roms_data.data_vars:
            ubar_raw = roms_data['ubar'].isel(ocean_time=time_idx).values  # (eta_u, xi_u)
            vbar_raw = roms_data['vbar'].isel(ocean_time=time_idx).values  # (eta_v, xi_v)
            ubar_dict[expt], vbar_dict[expt] = interp_to_rho(ubar_raw, vbar_raw)

        # extract wind stress (staggered grids, same layout as u/v)
        if 'sustr' in roms_data.data_vars and 'svstr' in roms_data.data_vars:
            sustr_raw = roms_data['sustr'].isel(ocean_time=time_idx).values
            svstr_raw = roms_data['svstr'].isel(ocean_time=time_idx).values
            sustr_dict[expt], svstr_dict[expt] = interp_to_rho(sustr_raw, svstr_raw)

# For animation: find overlapping time range
if create_animation:
    time_arrays = {}
    for expt in [expts[ex] for ex in runs]:
        if expt in roms_datasets:
            time_arrays[expt] = pd.to_datetime(roms_datasets[expt]["ocean_time"].values)
    
    if len(time_arrays) >= 2:
        expt_list_full = list(time_arrays.keys())
        # Find overlapping time range
        time_min = max(t[0] for t in time_arrays.values())
        time_max = min(t[-1] for t in time_arrays.values())
        # Apply user-specified time period if provided
        if animation_start is not None:
            time_min = max(time_min, pd.to_datetime(animation_start))
        if animation_end is not None:
            time_max = min(time_max, pd.to_datetime(animation_end))
        print(f"Animation time range: {time_min} to {time_max}")
        
        # Get indices for selected period
        time_indices = {}
        for expt in expt_list_full:
            mask = (time_arrays[expt] >= time_min) & (time_arrays[expt] <= time_max)
            time_indices[expt] = np.where(mask)[0]
        
        # Apply time delta: subsample to one frame per animation_time_delta
#        if animation_time_delta is not None:
#            ref_times = time_arrays[expt_list_full[0]][time_indices[expt_list_full[0]]]
 #           delta = pd.tseries.frequencies.to_offset(animation_time_delta)
##            keep = np.array([
#               np.argmin(np.abs(ref_times - t)) for t in wanted
#            ])
 #           keep = np.unique(keep)  # remove duplicates from rounding
 #           for expt in expt_list_full:
 #               time_indices[expt] = time_indices[expt][keep]
#            print(f"Animation frames after applying time delta '{animation_time_delta}': {len(keep)}")

        # Get indices for selected period
        time_indices = {}
        for expt in expt_list_full:
            mask = (time_arrays[expt] >= time_min) & (time_arrays[expt] <= time_max)
            time_indices[expt] = np.where(mask)[0]
        
        # Apply time delta: subsample to one frame per animation_time_delta
        if animation_time_delta is not None:
            delta = pd.tseries.frequencies.to_offset(animation_time_delta)
            
            # Loop and subsample indices uniquely for each individual experiment
            for expt in expt_list_full:
                expt_masked_indices = time_indices[expt]
                expt_times = time_arrays[expt][expt_masked_indices]
                
                wanted = pd.date_range(start=expt_times[0], end=expt_times[-1], freq=delta)
                
                keep = np.array([
                    np.argmin(np.abs(expt_times - t)) for t in wanted
                ])
                keep = np.unique(keep)  # remove duplicates from rounding
                
                time_indices[expt] = expt_masked_indices[keep]
                
            print(f"Animation frames after applying time delta '{animation_time_delta}': {len(keep)}")


        # Store lon/lat
        var_dict['lon_rho'] = roms_datasets[expt_list_full[0]]['lon_rho'].values
        var_dict['lat_rho'] = roms_datasets[expt_list_full[0]]['lat_rho'].values
        common_times = time_arrays[expt_list_full[0]][time_indices[expt_list_full[0]]]
    else:
        create_animation = False
        print("Cannot create animation: need at least 2 experiments")

# Load ERA5 wind data for the selected date (or animation period)
era5_wind = {}
if plot_winds:
    years_needed = set()
    if create_snapshot:
        years_needed.add(pd.to_datetime(selected_date).year)
    if create_animation:
        for t in common_times:
            years_needed.add(pd.Timestamp(t).year)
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
        era5_times = pd.to_datetime(era5_u_ds['time'].values)
        era5_wind['lon2d'] = era5_lon2d
        era5_wind['lat2d'] = era5_lat2d
        era5_wind['u_ds'] = era5_u_ds
        era5_wind['v_ds'] = era5_v_ds
        era5_wind['times'] = era5_times
        if create_snapshot:
            target = pd.to_datetime(selected_date)
            era5_tidx = int(np.abs((era5_times - target).total_seconds()).argmin())
            era5_wind['u10'] = era5_u_ds['u10'].isel(time=era5_tidx).values
            era5_wind['v10'] = era5_v_ds['v10'].isel(time=era5_tidx).values

# Load neXtSIM forcing wind stress
nextsim_stress = {}
if plot_nextsim_stress:
    years_needed = set()
    if create_snapshot:
        years_needed.add(pd.to_datetime(selected_date).year)
    if create_animation:
        for t in common_times:
            years_needed.add(pd.Timestamp(t).year)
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
        nxt_times = pd.to_datetime(nxt_u_ds['sms_time'].values)
        nextsim_stress['u_ds'] = nxt_u_ds
        nextsim_stress['v_ds'] = nxt_v_ds
        nextsim_stress['times'] = nxt_times
        if create_snapshot:
            target = pd.to_datetime(selected_date)
            nxt_tidx = int(np.abs((nxt_times - target).total_seconds()).argmin())
            su_raw = nxt_u_ds['sustr'].isel(sms_time=nxt_tidx).values
            sv_raw = nxt_v_ds['svstr'].isel(sms_time=nxt_tidx).values
            nextsim_stress['sustr'], nextsim_stress['svstr'] = interp_to_rho(su_raw, sv_raw)

# Load ERA5 mean sea level pressure (same time selection as wind vectors)
era5_msl = {}
if plot_msl:
    years_needed = set()
    if create_snapshot:
        years_needed.add(pd.to_datetime(selected_date).year)
    if create_animation:
        for t in common_times:
            years_needed.add(pd.Timestamp(t).year)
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
        msl_times = pd.to_datetime(era5_msl_ds['time'].values)
        era5_msl['lon2d'] = msl_lon2d
        era5_msl['lat2d'] = msl_lat2d
        era5_msl['ds'] = era5_msl_ds
        era5_msl['times'] = msl_times
        if create_snapshot:
            target = pd.to_datetime(selected_date)
            msl_tidx = int(np.abs((msl_times - target).total_seconds()).argmin())
            era5_msl['msl'] = era5_msl_ds['msl'].isel(time=msl_tidx).values / 100.0  # Pa -> hPa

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

# Helper function to plot velocity vectors
def plot_velocity_vectors(ax, lon, lat, expt, quiver_stride_val):
    """Plot velocity vectors based on velocity_type setting"""
    s = quiver_stride_val
    t_idx = time_idx_dict[expt]
    if velocity_type == 'ubar':
        if expt in ubar_dict and expt in vbar_dict:
            u_plot = ubar_dict[expt][::s, ::s]
            v_plot = vbar_dict[expt][::s, ::s]
            q = ax.quiver(lon[::s, ::s], lat[::s, ::s],
                         u_plot, v_plot,
                         transform=ccrs.PlateCarree(), zorder=2,
                         scale=50, width=0.003, color='white', alpha=0.6)
            ax.quiverkey(q, 0.5, -0.95, 1.0, '1 m/s', labelpos='E', coordinates='axes', color='black')
            return q
    elif velocity_type in ('uv', 'both'):
        u_raw = roms_datasets[expt]['u'].isel(ocean_time=t_idx, s_rho=velocity_layer).values
        v_raw = roms_datasets[expt]['v'].isel(ocean_time=t_idx, s_rho=velocity_layer).values
        u_plot, v_plot = interp_to_rho(u_raw, v_raw)
        q = ax.quiver(lon[::s, ::s], lat[::s, ::s],
                     u_plot[::s, ::s], v_plot[::s, ::s],
                     transform=ccrs.PlateCarree(), zorder=2,
                     scale=50, width=0.003, color='white', alpha=0.6)
        ax.quiverkey(q, 0.5, -0.95, 1.0, '1 m/s', labelpos='E', coordinates='axes', color='black')
        return q
    return None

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
                if velocity_type == 'ubar' and expt_list[1] in ubar_dict and expt_list[0] in ubar_dict:
                    du = (ubar_dict[expt_list[0]] - ubar_dict[expt_list[1]])[::s, ::s]
                    dv = (vbar_dict[expt_list[0]] - vbar_dict[expt_list[1]])[::s, ::s]
                else:
                    u1, v1 = interp_to_rho(
                        roms_datasets[expt_list[1]]['u'].isel(ocean_time=time_idx_dict[expt_list[1]], s_rho=velocity_layer).values,
                        roms_datasets[expt_list[1]]['v'].isel(ocean_time=time_idx_dict[expt_list[1]], s_rho=velocity_layer).values)
                    u0, v0 = interp_to_rho(
                        roms_datasets[expt_list[0]]['u'].isel(ocean_time=time_idx_dict[expt_list[0]], s_rho=velocity_layer).values,
                        roms_datasets[expt_list[0]]['v'].isel(ocean_time=time_idx_dict[expt_list[0]], s_rho=velocity_layer).values)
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

        fig.suptitle(f"Surface {settings['long_name']} Comparison - {closest_time_dict[expt_list[0]]}{mean_diff_str}", y=1.02)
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
        data_all = get_surface_field(roms_datasets[expt]).isel(ocean_time=time_indices[expt])
        vmin_temp = float(np.nanmin(data_all.values))
        vmax_temp = float(np.nanmax(data_all.values))
        vmin_global = min(vmin_global, vmin_temp)
        vmax_global = max(vmax_global, vmax_temp)
    
    # Compute time series of mean differences for all time steps
    time_series_diff = []
    for t_idx in range(len(common_times)):
        # Get indices for this time in both datasets
        idx0 = time_indices[expt_list_full[0]][t_idx]
        idx1 = time_indices[expt_list_full[1]][t_idx]
        
        data0 = get_surface_field(roms_datasets[expt_list_full[0]], idx0).values
        data1 = get_surface_field(roms_datasets[expt_list_full[1]], idx1).values
        #diff = data1 - data0
        diff = data0 - data1
        time_series_diff.append(np.nanmean(diff))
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

    def get_velocity_vectors(expt, time_idx, layer=None):
        """Get velocity vectors based on velocity_type"""
        if velocity_type == 'ubar':
            ubar_raw = roms_datasets[expt]['ubar'].isel(ocean_time=time_idx).values
            vbar_raw = roms_datasets[expt]['vbar'].isel(ocean_time=time_idx).values
            return interp_to_rho(ubar_raw, vbar_raw)
        else:  # 'uv' or 'both'
            if layer is None:
                layer = velocity_layer
            u_raw = roms_datasets[expt]['u'].isel(ocean_time=time_idx, s_rho=layer).values
            v_raw = roms_datasets[expt]['v'].isel(ocean_time=time_idx, s_rho=layer).values
            return interp_to_rho(u_raw, v_raw)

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
            roms_datasets[expt_list_full[0]]['sustr'].isel(ocean_time=idx0_init).values,
            roms_datasets[expt_list_full[0]]['svstr'].isel(ocean_time=idx0_init).values)
        sustr1_init, svstr1_init = interp_to_rho(
            roms_datasets[expt_list_full[1]]['sustr'].isel(ocean_time=idx1_init).values,
            roms_datasets[expt_list_full[1]]['svstr'].isel(ocean_time=idx1_init).values)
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
            int(np.abs((nextsim_stress['times'] - pd.Timestamp(t)).total_seconds()).argmin())
            for t in common_times
        ])
        nxt_tidx0 = int(nxt_frame_tidx[0])
        su_init, sv_init = interp_to_rho(
            nextsim_stress['u_ds']['sustr'].isel(sms_time=nxt_tidx0).values,
            nextsim_stress['v_ds']['svstr'].isel(sms_time=nxt_tidx0).values)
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
            int(np.abs((era5_wind['times'] - pd.Timestamp(t)).total_seconds()).argmin())
            for t in common_times
        ])
        ws = wind_quiver_stride
        u10_init = era5_wind['u_ds']['u10'].isel(time=int(era5_frame_tidx[0])).values
        v10_init = era5_wind['v_ds']['v10'].isel(time=int(era5_frame_tidx[0])).values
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
            int(np.abs((era5_msl['times'] - pd.Timestamp(t)).total_seconds()).argmin())
            for t in common_times
        ])
        msl_all_init = era5_msl['ds']['msl'].isel(time=msl_frame_tidx).values / 100.0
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
    ax_ts.plot(common_times, time_series_diff, 'b-', linewidth=2, label='Mean Difference')
    ax_ts.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ts_dot, = ax_ts.plot([common_times[0]], [time_series_diff[0]], 'ro', ms=10, zorder=5,
                         label='Current Frame')
    ax_ts.set_xlabel('Time')
    ax_ts.set_ylabel(f'Mean {settings["long_name"]} Difference ({settings["units"]})')
    ax_ts.grid(True, alpha=0.3)
    ax_ts.legend(loc='upper left')

    anim_title = fig.suptitle(
        f"Surface {settings['long_name']} Animation - {common_times[0]}", fontsize=14)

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
            u10 = era5_wind['u_ds']['u10'].isel(time=et).values
            v10 = era5_wind['v_ds']['v10'].isel(time=et).values
            u10d, v10d = to_display_vectors(era5_wind['lon2d'][::ws, ::ws], era5_wind['lat2d'][::ws, ::ws],
                                             u10[::ws, ::ws], v10[::ws, ::ws])
            qw1.set_UVC(u10d, v10d)
            qw2.set_UVC(u10d, v10d)

        if plot_msl and era5_msl:
            mt = int(msl_frame_tidx[frame])
            msl_frame = era5_msl['ds']['msl'].isel(time=mt).values / 100.0
            for key, ax_m in (('ax1', ax1), ('ax2', ax2)):
                cs_old, _ = msl_contours[key]
                cs_old.remove()  # also removes its clabel texts internally
                msl_contours[key] = plot_msl_contours(ax_m, msl_frame, era5_msl['lon2d'], era5_msl['lat2d'], levels=msl_levels)

        if plot_wind_stress:
            su0, sv0 = interp_to_rho(
                roms_datasets[expt_list_full[0]]['sustr'].isel(ocean_time=idx0).values,
                roms_datasets[expt_list_full[0]]['svstr'].isel(ocean_time=idx0).values)
            su1, sv1 = interp_to_rho(
                roms_datasets[expt_list_full[1]]['sustr'].isel(ocean_time=idx1).values,
                roms_datasets[expt_list_full[1]]['svstr'].isel(ocean_time=idx1).values)
            su0d, sv0d = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], su0[::s, ::s], sv0[::s, ::s])
            su1d, sv1d = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], su1[::s, ::s], sv1[::s, ::s])
            qs1.set_UVC(su0d, sv0d)
            qs2.set_UVC(su1d, sv1d)

        if plot_nextsim_stress and nextsim_stress:
            nt = int(nxt_frame_tidx[frame])
            snu, snv = interp_to_rho(
                nextsim_stress['u_ds']['sustr'].isel(sms_time=nt).values,
                nextsim_stress['v_ds']['svstr'].isel(sms_time=nt).values)
            snud, snvd = to_display_vectors(lon_rho[::s, ::s], lat_rho[::s, ::s], snu[::s, ::s], snv[::s, ::s])
            qn1.set_UVC(snud, snvd)
            qn2.set_UVC(snud, snvd)

        ts_dot.set_data([common_times[frame]], [time_series_diff[frame]])
        anim_title.set_text(
            f"Surface {settings['long_name']} Animation - {common_times[frame]}")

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

if create_section_snapshot or create_section_animation:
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
    section_experiments = list(roms_datasets)
    section_times = {expt: pd.to_datetime(roms_datasets[expt]['ocean_time'].values)
                     for expt in section_experiments}

    def prepare_section_grid(dataset):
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
        grid = section_grids[expt]
        vertical_dim = grid[0]
        stretching = 'Cs_r' if vertical_dim == 's_rho' else 'Cs_w'
        values = dataset[section_var].isel(ocean_time=time_index).transpose(
            vertical_dim, 'eta_rho', 'xi_rho').values
        section_values = interpolate_section(values, grid)
        depth = interpolate_section(dataset['h'].values, grid)
        surface = interpolate_section(dataset['zeta'].isel(ocean_time=time_index).values, grid)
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

    def plot_section_frame(fig, axes, frame_time, norm):
        for ax, expt in zip(axes, section_experiments):
            time_index = int(np.argmin(np.abs(section_times[expt] - frame_time)))
            values, depths = read_section(expt, time_index)
            invalid = ~np.isfinite(values) | ~np.isfinite(depths)
            plot_depths = np.where(np.isfinite(depths), depths, 0.0)
            ax.clear()
            plot_latitudes = np.broadcast_to(section_latitudes, plot_depths.shape)
            ax.contourf(plot_latitudes, plot_depths, np.ma.masked_where(invalid, values),
                        levels=np.linspace(norm.vmin, norm.vmax, contourf_levels + 1),
                        cmap=section_cmap, norm=norm, extend='both')
            ax.set_xlim(section_lat_min, section_lat_max)
            if section_max_depth is not None:
                ax.set_ylim(-section_max_depth, 0)
            ax.set_xlabel('Latitude (degrees north)')
            ax.set_ylabel('Depth (m)')
            ax.set_title(f"{expt}\n{section_times[expt][time_index]}")
        fig.suptitle(f"{section_var} cross-section at {section_longitude:g} degrees east")

    def make_section_figure(frame_time):
        initial = [read_section(expt, int(np.argmin(np.abs(section_times[expt] - frame_time))))[0]
                   for expt in section_experiments]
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
        fig, axes = plt.subplots(1, len(section_experiments), squeeze=False,
                                 figsize=(7 * len(section_experiments), 6), layout='constrained')
        axes = axes[0]
        metadata = roms_datasets[section_experiments[0]][section_var].attrs
        label = section_settings.get('long_name', metadata.get('long_name', section_var))
        units = section_settings.get('units', metadata.get('units'))
        if units:
            label += f" ({units})"
        fig.colorbar(ScalarMappable(norm=norm, cmap=section_cmap), ax=axes, label=label)
        plot_section_frame(fig, axes, frame_time, norm)
        return fig, axes, norm

    section_out_dir = os.path.join(path_fig, section_experiments[-1])
    os.makedirs(section_out_dir, exist_ok=True)
    depth_suffix = f"_maxdepth{section_max_depth:g}" if section_max_depth is not None else "_fulldepth"
    section_name = f"section_{section_var}_lon{section_longitude:g}{depth_suffix}_{section_experiments[0]}"

    if create_section_snapshot:
        snapshot_time = pd.to_datetime(selected_date)
        section_fig, _, _ = make_section_figure(snapshot_time)
        actual_time = section_times[section_experiments[0]][
            int(np.argmin(np.abs(section_times[section_experiments[0]] - snapshot_time)))]
        section_path = os.path.join(section_out_dir, f"{section_name}_{actual_time:%Y%m%d_%H%M}.png")
        print(f"Saving cross-section: {section_path}")
        section_fig.savefig(section_path, dpi=300, bbox_inches='tight')
        plt.close(section_fig)

    if create_section_animation:
        start = max(times[0] for times in section_times.values())
        end = min(times[-1] for times in section_times.values())
        if animation_start is not None:
            start = max(start, pd.to_datetime(animation_start))
        if animation_end is not None:
            end = min(end, pd.to_datetime(animation_end))
        reference_times = section_times[section_experiments[0]]
        frames = reference_times[(reference_times >= start) & (reference_times <= end)]
        if len(frames) == 0:
            raise ValueError("No cross-section animation frames in the overlapping time range")
        if animation_time_delta is not None:
            wanted_times = pd.date_range(frames[0], frames[-1], freq=animation_time_delta)
            indices = np.unique([int(np.argmin(np.abs(frames - time))) for time in wanted_times])
            frames = frames[indices]
        section_fig, section_axes, section_norm = make_section_figure(frames[0])

        def animate_section(frame):
            plot_section_frame(section_fig, section_axes, frames[frame], section_norm)

        section_anim = FuncAnimation(section_fig, animate_section, frames=len(frames),
                                     interval=animation_interval, blit=False, repeat=True)
        section_path = os.path.join(
            section_out_dir, f"{section_name}_{frames[0]:%Y%m%d}_{frames[-1]:%Y%m%d}.mp4")
        print(f"Creating cross-section animation: {section_path}")
        section_anim.save(section_path, writer=animation.FFMpegWriter(fps=animation_fps), dpi=150)
        plt.close(section_fig)
        print(f"Cross-section animation saved to: {section_path}")

# Combined map and cross-section plot (standalone, independent implementation)
if create_combined_map_section_snapshot or create_combined_map_section_animation:
    # Use the second element of runs array
    if len(runs) < 2:
        print(f"Combined map-section plot requires at least 2 elements in runs array.")
        print(f"Current runs has {len(runs)} element(s). Set runs=[12,12] or runs=[12,18], etc.")
    else:
        combined_expt_idx = runs[1]
        combined_expt = expts[combined_expt_idx]
        
        if combined_expt not in roms_datasets:
            print(f"Combined map-section plot: Experiment {combined_expt} not loaded. Skipping.")
        else:
            combined_dataset = roms_datasets[combined_expt]
            combined_times = pd.to_datetime(combined_dataset["ocean_time"].values)
            
            # Get time range for combined plot
            start_time = combined_times[0]
            end_time = combined_times[-1]
            if animation_start is not None:
                start_time = max(start_time, pd.to_datetime(animation_start))
            if animation_end is not None:
                end_time = min(end_time, pd.to_datetime(animation_end))
            
            time_mask = (combined_times >= start_time) & (combined_times <= end_time)
            combined_frames = combined_times[time_mask]
            
            if len(combined_frames) == 0:
                print("No frames in time range for combined plot")
            else:
                # Apply time delta subsampling
                if animation_time_delta is not None:
                    wanted_times = pd.date_range(combined_frames[0], combined_frames[-1], freq=animation_time_delta)
                    indices = np.unique([int(np.argmin(np.abs(combined_frames - time))) for time in wanted_times])
                    combined_frames = combined_frames[indices]
                
                # Get grid coordinates
                lon_rho = combined_dataset['lon_rho'].values
                lat_rho = combined_dataset['lat_rho'].values
                
                # Get variable settings for colormap and value ranges
                settings = var_settings.get(section_var, {})
                section_settings = settings
                section_cmap = settings.get('cmap', cmocean.cm.balance)
                combined_vmin = settings.get('vmin')
                combined_vmax = settings.get('vmax')
                
                # Create simple functions for cross-section interpolation
                def get_section_data(dataset, time_idx, var_name, lon_section, lat_min, lat_max, n_points):
                    """Extract and interpolate data along a meridional section"""
                    # Get data at this time
                    data_3d = dataset[var_name].isel(ocean_time=time_idx).values  # (s_rho, eta_rho, xi_rho)
                    h = dataset['h'].values  # bathymetry
                    zeta = dataset['zeta'].isel(ocean_time=time_idx).values  # surface elevation
                    
                    lon = dataset['lon_rho'].values
                    lat = dataset['lat_rho'].values
                    
                    # Find the grid cell closest to the desired longitude
                    lon_diff = np.abs(lon - lon_section)
                    xi_idx = np.argmin(np.min(lon_diff, axis=0))
                    
                    # Select data along this meridional line
                    var_section = data_3d[:, :, xi_idx]  # (s_rho, eta_rho)
                    lat_section = lat[:, xi_idx]
                    h_section = h[:, xi_idx]
                    zeta_section = zeta[:, xi_idx]
                    
                    # Interpolate latitude to regular grid
                    lat_regular = np.linspace(lat_min, lat_max, n_points)
                    
                    # Find valid data points
                    valid_mask = np.isfinite(lat_section) & np.isfinite(var_section.mean(axis=0))
                    if np.sum(valid_mask) < 2:
                        return None, None, None  # Not enough valid points
                    
                    lat_valid = lat_section[valid_mask]
                    var_valid = var_section[:, valid_mask]
                    h_valid = h_section[valid_mask]
                    zeta_valid = zeta_section[valid_mask]
                    
                    # Sort by latitude
                    sort_idx = np.argsort(lat_valid)
                    lat_valid = lat_valid[sort_idx]
                    var_valid = var_valid[:, sort_idx]
                    h_valid = h_valid[sort_idx]
                    zeta_valid = zeta_valid[sort_idx]
                    
                    print(f"DEBUG get_section_data: lat_valid range [{lat_valid.min():.2f}, {lat_valid.max():.2f}], lat_regular range [{lat_regular.min():.2f}, {lat_regular.max():.2f}]")
                    
                    # Interpolate to regular latitude grid - use extrapolate mode
                    var_interp = np.zeros((var_valid.shape[0], len(lat_regular)))
                    h_interp = np.interp(lat_regular, lat_valid, h_valid)  # Default extrapolate with edge values
                    zeta_interp = np.interp(lat_regular, lat_valid, zeta_valid)  # Default extrapolate with edge values
                    
                    for k in range(var_valid.shape[0]):
                        # Use default extrapolation (fill_value='extrapolate' equivalent in np.interp)
                        var_interp[k, :] = np.interp(lat_regular, lat_valid, var_valid[k, :])
                    
                    print(f"DEBUG: After interpolation, var_interp range [{np.nanmin(var_interp):.3f}, {np.nanmax(var_interp):.3f}]")
                    
                    return var_interp, (h_interp, zeta_interp), lat_regular
                
                def compute_depth_coordinates(var_interp, bathymetry, surface, dataset):
                    """Convert s-coordinates to depth coordinates"""
                    h, zeta = bathymetry, surface
                    n_vert = var_interp.shape[0]
                    
                    s = dataset['s_rho'].values if 's_rho' in dataset.data_vars else np.arange(n_vert) / (n_vert - 1)
                    s = s[:, np.newaxis]  # Column vector
                    hc = float(dataset['hc'].values) if 'hc' in dataset.data_vars else 0
                    
                    # Simple depth calculation
                    depth = h[np.newaxis, :] * (s + 1)  # Rough approximation
                    z = depth + zeta[np.newaxis, :]
                    z = -np.abs(z)  # Make negative (depth)
                    
                    return z
                
                # Process first frame for initial plot
                first_time_idx = np.where(combined_times == combined_frames[0])[0][0]
                var_first, bathydepth_first, lat_sec = get_section_data(
                    combined_dataset, first_time_idx, section_var,
                    section_longitude, section_lat_min, section_lat_max, 200)
                
                if var_first is None:
                    print(f"Could not extract section data at lon={section_longitude}")
                else:
                    z_first = compute_depth_coordinates(var_first, bathydepth_first[0], bathydepth_first[1], combined_dataset)
                    
                    # Compute global min/max for consistent coloring
                    vmin_combined = np.nanmin(var_first)
                    vmax_combined = np.nanmax(var_first)
                    
                    # Snapshot
                    if create_combined_map_section_snapshot:
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6),
                                                        gridspec_kw={'width_ratios': [1, 1]},
                                                        subplot_kw={'projection': ccrs.SouthPolarStereo()})
                        
                        # Map panel
                        # Extract surface data for section_var from combined dataset
                        surface_field = combined_dataset[section_var]
                        if 's_rho' in surface_field.dims:
                            surface_field = surface_field.isel(s_rho=-1)
                        surface_data = surface_field.isel(ocean_time=first_time_idx).values
                        ax1.set_extent([-180, 180, -90, plot_max_lat], crs=ccrs.PlateCarree())
                        ax1.add_feature(cfeature.LAND, zorder=3, facecolor='lightgray')
                        ax1.coastlines(resolution='10m', zorder=4, linewidth=0.8)
                        im1 = ax1.pcolormesh(lon_rho, lat_rho, surface_data, cmap=settings['cmap'],
                                            vmin=settings['vmin'], vmax=settings['vmax'],
                                            transform=ccrs.PlateCarree(), zorder=1)
                        # Draw section line
                        ax1.axvline(section_longitude, color='k', linewidth=2)
                        ax1.plot([section_longitude]*len(lat_sec), lat_sec, 'k-', linewidth=2, transform=ccrs.PlateCarree())
                        ax1.set_title(f'Surface {settings["long_name"]} - {combined_frames[0]:%Y-%m-%d %H:%M}')
                        plt.colorbar(im1, ax=ax1, label=f'{settings["long_name"]} ({settings["units"]})')
                        
                        # Section panel (cartesian)
                        ax2.remove()
                        ax2 = fig.add_subplot(122)
                        
                        # Debug: Check shapes and values
                        print(f"DEBUG Snapshot - var_first shape: {var_first.shape}, z_first shape: {z_first.shape}, lat_sec shape: {lat_sec.shape}")
                        print(f"DEBUG Snapshot - var_first range: [{np.nanmin(var_first):.3f}, {np.nanmax(var_first):.3f}]")
                        print(f"DEBUG Snapshot - z_first range: [{np.nanmin(z_first):.3f}, {np.nanmax(z_first):.3f}]")
                        print(f"DEBUG Snapshot - lat_sec range: [{np.nanmin(lat_sec):.3f}, {np.nanmax(lat_sec):.3f}]")
                        
                        # Create 2D coordinate arrays - handle depth correctly
                        if z_first.ndim == 2:
                            depth_2d = z_first.copy()  # Already 2D
                            print(f"DEBUG: z_first is 2D, using as-is")
                        else:
                            depth_2d = np.tile(z_first[:, np.newaxis], (1, len(lat_sec)))
                            print(f"DEBUG: z_first is 1D, tiled to shape {depth_2d.shape}")
                        
                        lat_2d = np.tile(lat_sec[np.newaxis, :], (var_first.shape[0], 1))
                        print(f"DEBUG: lat_2d shape: {lat_2d.shape}, depth_2d shape: {depth_2d.shape}, var_first shape: {var_first.shape}")
                        
                        # Check if shapes match
                        if lat_2d.shape != var_first.shape or depth_2d.shape != var_first.shape:
                            print(f"ERROR: Shape mismatch! lat_2d={lat_2d.shape}, depth_2d={depth_2d.shape}, var_first={var_first.shape}")
                        else:
                            print(f"Shapes OK - proceeding with contourf")
                            im2 = ax2.contourf(lat_2d, depth_2d, var_first, levels=20, cmap=section_cmap,
                                              vmin=vmin_combined, vmax=vmax_combined)
                            if section_max_depth is not None:
                                ax2.set_ylim(-section_max_depth, 0)
                            ax2.set_xlabel('Latitude (°N)')
                            ax2.set_ylabel('Depth (m)')
                            ax2.set_title(f'{section_var.capitalize()} Section - lon {section_longitude:g}°')
                            cbar = plt.colorbar(im2, ax=ax2, label=section_var.capitalize())
                            print(f"Snapshot section plotted successfully")
                        
                        fig.suptitle(f'{combined_expt}', fontsize=12)
                        
                        # Save
                        out_dir = os.path.join(path_fig, combined_expt)
                        os.makedirs(out_dir, exist_ok=True)
                        depth_suffix_combined = f"_maxdepth{section_max_depth:g}" if section_max_depth is not None else "_fulldepth"
                        fname = f"map_section_{section_var}_lon{section_longitude:g}{depth_suffix_combined}_{combined_expt}_{combined_frames[0]:%Y%m%d_%H%M}.png"
                        fig.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches='tight')
                        plt.close(fig)
                        print(f"Saved: {fname}")
                    
                    # Animation
                    if create_combined_map_section_animation:
                        print(f"Creating combined map-section animation...")
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6),
                                                        gridspec_kw={'width_ratios': [1, 1]},
                                                        subplot_kw={'projection': ccrs.SouthPolarStereo()})
                        
                        # Compute global ranges across all frames
                        vmin_global = np.nanmin(var_first)
                        vmax_global = np.nanmax(var_first)
                        
                        for frame_time in combined_frames[1:]:
                            t_idx = np.where(combined_times == frame_time)[0][0]
                            var_t, _, _ = get_section_data(
                                combined_dataset, t_idx, section_var,
                                section_longitude, section_lat_min, section_lat_max, 200)
                            if var_t is not None:
                                vmin_global = min(vmin_global, np.nanmin(var_t))
                                vmax_global = max(vmax_global, np.nanmax(var_t))
                        
                        # Setup map
                        ax1.set_extent([-180, 180, -90, plot_max_lat], crs=ccrs.PlateCarree())
                        ax1.add_feature(cfeature.LAND, zorder=3, facecolor='lightgray')
                        ax1.coastlines(resolution='10m', zorder=4, linewidth=0.8)
                        ax1.plot([section_longitude]*len(lat_sec), lat_sec, 'k-', linewidth=2, transform=ccrs.PlateCarree())
                        
                        # Extract surface data for section_var from combined dataset
                        surface_field = combined_dataset[section_var]
                        if 's_rho' in surface_field.dims:
                            surface_field = surface_field.isel(s_rho=-1)
                        surface_data_0 = surface_field.isel(ocean_time=first_time_idx).values
                        im1 = ax1.pcolormesh(lon_rho, lat_rho, surface_data_0, cmap=settings['cmap'],
                                            vmin=settings['vmin'], vmax=settings['vmax'],
                                            transform=ccrs.PlateCarree(), zorder=1)
                        cbar1 = plt.colorbar(im1, ax=ax1, label=f'{settings["long_name"]}')
                        title1 = ax1.set_title('')
                        
                        # Setup section
                        ax2.remove()
                        ax2 = fig.add_subplot(122)
                        
                        # Create 2D coordinate arrays - handle depth correctly
                        if z_first.ndim == 2:
                            depth_2d = z_first  # Already 2D
                        else:
                            depth_2d = np.tile(z_first[:, np.newaxis], (1, len(lat_sec)))
                        
                        lat_2d = np.tile(lat_sec[np.newaxis, :], (var_first.shape[0], 1))
                        
                        im2 = ax2.contourf(lat_2d, depth_2d, var_first, levels=20, cmap=section_cmap,
                                          vmin=vmin_global, vmax=vmax_global)
                        if section_max_depth is not None:
                            ax2.set_ylim(-section_max_depth, 0)
                        ax2.set_xlabel('Latitude (°N)')
                        ax2.set_ylabel('Depth (m)')
                        cbar2 = plt.colorbar(im2, ax=ax2, label=section_var.capitalize())
                        fig_title = fig.suptitle(f'{combined_expt} - {combined_frames[0]:%Y-%m-%d %H:%M}')
                        
                        def animate_combined(frame_num):
                            frame_time = combined_frames[frame_num]
                            t_idx = np.where(combined_times == frame_time)[0][0]
                            var_t, bathy_t, _ = get_section_data(
                                combined_dataset, t_idx, section_var,
                                section_longitude, section_lat_min, section_lat_max, 200)
                            
                            if var_t is not None:
                                z_t = compute_depth_coordinates(var_t, bathy_t[0], bathy_t[1], combined_dataset)
                                
                                # Update map
                                surface_field_t = combined_dataset[section_var]
                                if 's_rho' in surface_field_t.dims:
                                    surface_field_t = surface_field_t.isel(s_rho=-1)
                                surf_t = surface_field_t.isel(ocean_time=t_idx).values
                                im1.set_array(surf_t.ravel())
                                title1.set_text(f'Surface {settings["long_name"]}')
                                
                                # Redraw section with colorbar
                                ax2.clear()
                                # Create 2D coordinate arrays - handle depth correctly
                                if z_t.ndim == 2:
                                    depth_2d_t = z_t  # Already 2D
                                else:
                                    depth_2d_t = np.tile(z_t[:, np.newaxis], (1, len(lat_sec)))
                                
                                lat_2d_t = np.tile(lat_sec[np.newaxis, :], (var_t.shape[0], 1))
                                
                                cf = ax2.contourf(lat_2d_t, depth_2d_t, var_t, levels=20, cmap=section_cmap,
                                            vmin=vmin_global, vmax=vmax_global)
                                if section_max_depth is not None:
                                    ax2.set_ylim(-section_max_depth, 0)
                                ax2.set_xlabel('Latitude (°N)')
                                ax2.set_ylabel('Depth (m)')
                                ax2.set_title(f'{section_var.capitalize()} Section - lon {section_longitude:g}°')
                                # Update colorbar
                                cbar2.mappable.set_array(var_t)
                                
                                fig_title.set_text(f'{combined_expt} - {frame_time:%Y-%m-%d %H:%M}')
                            
                            return [im1, title1, fig_title]
                        
                        anim = FuncAnimation(fig, animate_combined, frames=len(combined_frames),
                                           interval=animation_interval, blit=False, repeat=True)
                        
                        print(f"Rendering animation frames ({len(combined_frames)} frames)...")
                        out_dir = os.path.join(path_fig, combined_expt)
                        os.makedirs(out_dir, exist_ok=True)
                        depth_suffix_combined = f"_maxdepth{section_max_depth:g}" if section_max_depth is not None else "_fulldepth"
                        fname = f"map_section_{section_var}_lon{section_longitude:g}{depth_suffix_combined}_{combined_expt}_{combined_frames[0]:%Y%m%d}_{combined_frames[-1]:%Y%m%d}.mp4"
                        anim.save(os.path.join(out_dir, fname), writer=animation.FFMpegWriter(fps=animation_fps), dpi=100)
                        plt.close(fig)
                        print(f"Saved: {fname}")
