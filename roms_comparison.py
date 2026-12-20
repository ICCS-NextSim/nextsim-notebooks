"""Time-window selection and regular-depth model support for valid_roms."""

import numpy as np
import pandas as pd
import xarray as xr


GLORYS_VARIABLES = {
    'thetao': 'temp', 'so': 'salt', 'uo': 'u', 'vo': 'v', 'zos': 'zeta',
}


def comparison_statistic(difference, root_mean_square=False):
    """Reduce shared finite differences to an unweighted mean or RMS deviation."""
    values = np.asarray(difference)
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValueError("No shared finite values for comparison")
    if root_mean_square:
        return float(np.sqrt(np.mean(np.square(values))))
    return float(np.mean(values))


def prepare_glorys(dataset):
    """Keep CF decoding and masks; expose the same variable/time names as ROMS."""
    dataset = dataset.rename({
        key: value for key, value in GLORYS_VARIABLES.items() if key in dataset
    } | {'time': 'ocean_time'})
    if not np.all(np.diff(dataset.depth.values) > 0):
        raise ValueError("GLORYS depths must increase downwards")
    return dataset.sortby('latitude').sortby('longitude')


def prepare_roms(dataset, name):
    """Keep the last record for repeated ROMS timestamps, without reordering."""
    times = pd.DatetimeIndex(dataset.ocean_time.values)
    duplicates = times.duplicated(keep='last') & ~times.isna()
    if duplicates.any():
        print(f"{name}: Keeping the later record for {duplicates.sum()} "
              "overlapping ROMS timestamp(s)", flush=True)
        dataset = dataset.isel(ocean_time=~duplicates)
    return dataset


class ModelFrames:
    """Select native records or complete fixed-duration means, one field at a time."""

    def __init__(self, dataset, period=None, origin='2018-01-01', native_period=None):
        self.dataset = dataset
        self.period = None if period is None else pd.Timedelta(period)
        times = pd.DatetimeIndex(np.asarray(dataset.ocean_time.values, dtype='datetime64[ns]'))
        if times.empty or times.hasnans or not times.is_monotonic_increasing or times.has_duplicates:
            raise ValueError("Model times must be nonempty, unique and increasing")
        self.groups = None
        if self.period is None:
            self.times = times
            return
        if pd.isna(self.period) or self.period <= pd.Timedelta(0):
            raise ValueError("averaging_period must be positive")
        if native_period is None:
            if len(times) < 2:
                raise ValueError("At least two ROMS records are needed to determine sampling interval")
            cadence = pd.Timedelta(np.min(np.diff(times.asi8)), unit='ns')
        else:
            cadence = pd.Timedelta(native_period)
        if pd.isna(cadence) or cadence <= pd.Timedelta(0):
            raise ValueError("The native output interval must be positive")
        if np.any(np.diff(times.asi8) != cadence.value):
            raise ValueError("Averaging requires regular, gap-free model records")
        if self.period < cadence or self.period.value % cadence.value:
            raise ValueError("averaging_period must be a whole multiple of the native output interval")
        origin = pd.Timestamp(origin)
        if pd.isna(origin):
            raise ValueError("averaging_origin must be a valid timestamp")
        labels = pd.to_datetime(
            origin.value + ((times.asi8 - origin.value) // self.period.value) * self.period.value)
        expected = self.period.value // cadence.value
        self.groups = [
            np.flatnonzero(labels == label) for label in labels.unique()
            if np.count_nonzero(labels == label) == expected
        ]
        if not self.groups:
            raise ValueError("No complete averaging windows in the model output")
        dropped = len(labels.unique()) - len(self.groups)
        if dropped:
            print(f"Dropping {dropped} incomplete averaging window(s)")
        self.times = pd.DatetimeIndex([labels[group[0]] for group in self.groups])

    def read(self, variable, index, **indexers):
        field = self.dataset[variable].isel(**indexers)
        if 'ocean_time' not in field.dims:
            return field
        if self.groups is None:
            return field.isel(ocean_time=index)
        # Select space/depth before reading and averaging the requested window.
        return field.isel(ocean_time=self.groups[index]).mean('ocean_time', keep_attrs=True)

    def label(self, index):
        start = self.times[index]
        if self.period is None:
            return str(start)
        return f"{start} to {start + self.period} (mean, end exclusive)"

    def index(self, target):
        target = pd.Timestamp(target)
        if self.period is not None:
            matches = np.flatnonzero((self.times <= target) & (target < self.times + self.period))
            if len(matches) != 1:
                raise ValueError(f"No complete averaging window contains {target}")
            return int(matches[0])
        return int(np.argmin(np.abs(self.times - target)))


def common_frame_times(models, start=None, end=None, delta=None):
    """Use identical mean windows; retain nearest-record behavior for native ROMS."""
    if len({model.period for model in models.values()}) != 1:
        raise ValueError("All models must use the same averaging_period")
    times = list(models.values())[0].times
    if any(model.period is not None for model in models.values()):
        for model in models.values():
            times = times.intersection(model.times)
    else:
        lower = max(model.times[0] for model in models.values())
        upper = min(model.times[-1] for model in models.values())
        times = times[(times >= lower) & (times <= upper)]
    if start is not None:
        times = times[times >= pd.Timestamp(start)]
    if end is not None:
        times = times[times <= pd.Timestamp(end)]
    if times.empty:
        raise ValueError("No common model frames in the requested period")
    if delta is not None:
        step = pd.Timedelta(delta)
        if step <= pd.Timedelta(0):
            raise ValueError("animation_time_delta must be positive")
        # Frame spacing is independent of averaging duration; never duplicate frames.
        wanted = pd.date_range(times[0], times[-1], freq=step)
        indices = np.unique([np.argmin(np.abs(times - time)) for time in wanted])
        times = times[indices]
    return times


def interpolate_glorys(field, longitude, latitude):
    """Bilinear interpolation, periodic only for a global longitude grid."""
    source_lon = field.longitude.values
    spacing = np.diff(source_lon)
    if len(spacing) == 0:
        raise ValueError("GLORYS interpolation needs at least two longitudes")
    global_grid = np.isclose(source_lon[-1] - source_lon[0] + np.median(spacing),
                             360, atol=abs(np.median(spacing)) * 0.1)
    target_lon = np.asarray(longitude)
    if global_grid:
        target_lon = (target_lon - source_lon[0]) % 360 + source_lon[0]
        field = xr.concat([
            field.isel(longitude=[-1]).assign_coords(longitude=[source_lon[-1] - 360]),
            field,
            field.isel(longitude=[0]).assign_coords(longitude=[source_lon[0] + 360]),
        ], dim='longitude')
    else:
        target_lon = target_lon + 360 * np.round((source_lon.mean() - target_lon) / 360)
    dims = ('eta_rho', 'xi_rho') if target_lon.ndim == 2 else ('section_point',)
    result = field.interp(
        longitude=xr.DataArray(target_lon, dims=dims),
        latitude=xr.DataArray(np.asarray(latitude), dims=dims),
    )
    return result.drop_vars(['longitude', 'latitude'])


def glorys_section(model, variable, index, longitude, latitudes, max_depth=None):
    """Read only neighboring grid columns, at physical depth levels."""
    dataset = model.dataset
    depth_slice = slice(None)
    if max_depth is not None:
        stop = min(int(np.searchsorted(dataset.depth.values, max_depth)) + 1,
                   dataset.sizes['depth'])
        depth_slice = slice(0, max(2, stop))
    # Subset spatially before taking the time mean (the full file is very large).
    lon = dataset.longitude.values
    spacing = np.median(np.diff(lon))
    global_grid = np.isclose(lon[-1] - lon[0] + spacing, 360, atol=abs(spacing) * 0.1)
    if global_grid:
        shifted_lon = longitude + (lon - longitude + 180) % 360 - 180
    else:
        longitude += 360 * np.round((lon.mean() - longitude) / 360)
        shifted_lon = lon
    order = np.argsort(shifted_lon)
    insertion = int(np.searchsorted(shifted_lon[order], longitude))
    neighbors = np.clip([insertion - 1, insertion], 0, len(lon) - 1)
    if neighbors[0] == neighbors[1]:
        neighbors = [0, 1] if insertion == 0 else [len(lon) - 2, len(lon) - 1]
    lon_indices = order[neighbors]
    lat = dataset.latitude.values
    lo = min(len(lat) - 2, max(0, int(np.searchsorted(lat, min(latitudes))) - 1))
    hi = min(len(lat), max(lo + 2, int(np.searchsorted(lat, max(latitudes))) + 1))
    field = model.read(variable, index, depth=depth_slice,
                       longitude=lon_indices, latitude=slice(lo, hi))
    field = field.assign_coords(longitude=shifted_lon[lon_indices])
    values = interpolate_glorys(field, np.full(len(latitudes), longitude),
                               latitudes).transpose('depth', 'section_point')
    depths = np.broadcast_to(-values.depth.values[:, None], values.shape)
    return values.values, depths
