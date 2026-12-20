import ast
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from roms_comparison import (
    ModelFrames, common_frame_times, comparison_statistic, glorys_section,
    interpolate_glorys, prepare_glorys,
)


def test_comparison_statistic_uses_shared_finite_values():
    differences = np.array([3., -4., np.nan, np.inf])
    assert comparison_statistic(differences) == pytest.approx(-0.5)
    assert comparison_statistic(differences, True) == pytest.approx(np.sqrt(12.5))
    with pytest.raises(ValueError, match='No shared finite'):
        comparison_statistic([np.nan, np.inf], True)


def test_elapsed_time_reports_minutes(capsys):
    source = Path(__file__).with_name('valid_roms.py')
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    reports = [node for node in ast.walk(tree) if isinstance(node, ast.Expr)
               and isinstance(node.value, ast.Call)
               and any(isinstance(arg, ast.JoinedStr)
                       and any(isinstance(part, ast.Constant)
                               and part.value == 'Elapsed time: ' for part in arg.values)
                       for arg in node.value.args)]
    assert len(reports) == 2
    for report in reports:
        code = compile(ast.Module(body=[report], type_ignores=[]), str(source), 'exec')
        exec(code, {'perf_counter': lambda: 150, 'script_start_time': 0})
        assert capsys.readouterr().out == 'Elapsed time: 2.50 minutes\n'


def time_dataset(start='2018-01-01', periods=12, freq='6h'):
    return xr.Dataset({'temp': ('ocean_time', np.arange(periods, dtype=float))},
                      coords={'ocean_time': pd.date_range(start, periods=periods, freq=freq)})


def test_daily_means_select_containing_window_not_nearest_record():
    model = ModelFrames(time_dataset(), '1D')
    assert model.index('2018-01-01 23:59') == 0
    assert model.read('temp', 0).item() == 1.5
    assert model.read('temp', 1).item() == 5.5
    with pytest.raises(ValueError, match='No complete'):
        model.index('2018-01-04')
    partial = ModelFrames(time_dataset(start='2018-01-01 06:00', periods=10), '1D')
    assert list(partial.times) == [pd.Timestamp('2018-01-02')]


def test_shared_multiday_windows_and_five_day_native_means():
    roms = ModelFrames(time_dataset(periods=40), '5D')
    daily = ModelFrames(time_dataset(periods=10, freq='1D'), '5D', native_period='1D')
    five_day = ModelFrames(time_dataset(periods=2, freq='5D'), '5D', native_period='5D')
    times = common_frame_times({'roms': roms, 'daily': daily, 'future': five_day})
    assert list(times) == list(pd.to_datetime(['2018-01-01', '2018-01-06']))
    assert roms.read('temp', 1).item() == 29.5
    assert daily.read('temp', 1).item() == 7
    assert five_day.read('temp', 1).item() == 1
    assert len(common_frame_times({'roms': roms, 'daily': daily}, delta='1D')) == 2
    with pytest.raises(ValueError, match='same averaging_period'):
        common_frame_times({'roms': roms, 'daily': ModelFrames(time_dataset(), '1D')})
    shifted = ModelFrames(time_dataset(start='2018-01-02', periods=9, freq='1D'),
                          '5D', native_period='1D')
    with pytest.raises(ValueError, match='No complete'):
        shifted.index(times[0])


@pytest.mark.parametrize('period', ['12h', '36h'])
def test_cannot_upsample_daily_means(period):
    with pytest.raises(ValueError, match='whole multiple'):
        ModelFrames(time_dataset(periods=3, freq='1D'), period, native_period='1D')


def test_gaps_duplicates_and_empty_overlap_raise():
    with pytest.raises(ValueError, match='gap-free'):
        ModelFrames(time_dataset().isel(ocean_time=[0, 1, 3, 4]), '1D')
    with pytest.raises(ValueError, match='unique'):
        ModelFrames(time_dataset().isel(ocean_time=[0, 0, 1]), '1D')
    first = ModelFrames(time_dataset(), '1D')
    second = ModelFrames(time_dataset(start='2019-01-01'), '1D')
    with pytest.raises(ValueError, match='No common'):
        common_frame_times({'a': first, 'b': second})


def glorys_dataset():
    lon = np.arange(-180, 180, 45, dtype=float)
    lat = np.array([-80., -70., -60., -50.])
    depth = np.array([0.5, 50., 200.])
    shape = (3, len(depth), len(lat), len(lon))
    values = np.broadcast_to(np.arange(3)[:, None, None, None], shape).astype(float).copy()
    values += depth[None, :, None, None] / 100
    values += np.cos(np.deg2rad(lon))[None, None, None, :]
    return xr.Dataset({
        'thetao': (('time', 'depth', 'latitude', 'longitude'), values),
        'so': (('time', 'depth', 'latitude', 'longitude'), values + 34),
        'uo': (('time', 'depth', 'latitude', 'longitude'), values * 0.1),
        'vo': (('time', 'depth', 'latitude', 'longitude'), values * 0.2),
    }, coords={'time': pd.date_range('2018-01-01', periods=3, freq='1D'),
               'depth': depth, 'latitude': lat, 'longitude': lon})


def test_glorys_map_interpolation_seam_mask_and_domain():
    dataset = prepare_glorys(glorys_dataset())
    field = dataset.temp.isel(ocean_time=0, depth=0)
    lon = np.array([[179., -181., 0.]])
    lat = np.array([[-65., -65., -85.]])
    result = interpolate_glorys(field, lon, lat)
    assert result.dims == ('eta_rho', 'xi_rho')
    assert result.shape == (1, 3)
    assert result[0, 0].item() == pytest.approx(result[0, 1].item())
    assert np.isfinite(result[0, 0])
    assert np.isnan(result[0, 2])
    masked = field.copy()
    masked.loc[{'longitude': 0.}] = np.nan
    assert np.isnan(interpolate_glorys(masked, np.array([1.]), np.array([-65.]))).all()


def test_glorys_cf_packing_and_fill_values_are_decoded(tmp_path):
    dataset = glorys_dataset()
    dataset.thetao.values[0, 0, 0, 0] = np.nan
    path = tmp_path / 'glorys.nc'
    dataset.to_netcdf(path, engine='scipy', encoding={
        'thetao': {'dtype': 'int16', 'scale_factor': 0.001, 'add_offset': 21.,
                   '_FillValue': -32767},
    })
    with xr.open_dataset(path, engine='scipy') as decoded:
        normalized = prepare_glorys(decoded)
        assert np.isnan(normalized.temp.isel(ocean_time=0, depth=0, latitude=0, longitude=0))
        assert normalized.temp.isel(ocean_time=1, depth=0, latitude=1, longitude=4).item() == (
            pytest.approx(dataset.thetao.values[1, 0, 1, 4], abs=0.001))


@pytest.mark.parametrize('longitude', [179., -181., 0., 360.])
def test_glorys_sections_use_physical_depth_and_periodic_neighbors(longitude):
    dataset = prepare_glorys(glorys_dataset())
    model = ModelFrames(dataset, '1D', native_period='1D')
    latitudes = np.array([-85., -75., -65., -45.])
    values, depths = glorys_section(model, 'temp', 1, longitude, latitudes, 100)
    assert values.shape == depths.shape == (3, 4)
    np.testing.assert_array_equal(depths[:, 1], [-0.5, -50., -200.])
    assert np.isnan(values[:, [0, -1]]).all()
    expected = interpolate_glorys(dataset.temp.isel(ocean_time=1),
                                 np.full(4, longitude), latitudes)
    np.testing.assert_allclose(values, expected.values)


def roms_dataset():
    lon, lat = np.meshgrid(np.array([170., 175., 179., 183.]),
                          np.array([-80., -75., -70., -65., -60.]))
    times = pd.date_range('2018-01-01', periods=12, freq='6h')
    shape = (len(times), 3) + lon.shape
    values = np.broadcast_to(np.arange(len(times))[:, None, None, None] / 10, shape).copy()
    return xr.Dataset({
        'temp': (('ocean_time', 's_rho', 'eta_rho', 'xi_rho'), values),
        'salt': (('ocean_time', 's_rho', 'eta_rho', 'xi_rho'), values + 34),
        'u': (('ocean_time', 's_rho', 'eta_u', 'xi_u'), values[:, :, :, :-1]),
        'v': (('ocean_time', 's_rho', 'eta_v', 'xi_v'), values[:, :, :-1, :]),
        'lon_rho': (('eta_rho', 'xi_rho'), lon),
        'lat_rho': (('eta_rho', 'xi_rho'), lat),
        'mask_rho': (('eta_rho', 'xi_rho'), np.ones(lon.shape)),
        'h': (('eta_rho', 'xi_rho'), np.full(lon.shape, 200.)),
        'zeta': (('ocean_time', 'eta_rho', 'xi_rho'), np.zeros((len(times),) + lon.shape)),
        'Cs_r': ('s_rho', [-0.9, -0.5, -0.1]), 'hc': 10., 'Vtransform': 2,
    }, coords={'ocean_time': times, 's_rho': [-0.9, -0.5, -0.1]})


@pytest.mark.parametrize('mode,runs,overlays', [
    ('create_snapshot', [12, 34], False), ('create_animation', [12, 34], False),
    ('create_section_snapshot', [12, 34], False), ('create_section_animation', [12, 34], False),
    ('create_combined_map_section_snapshot', [12, 34], False),
    ('create_combined_map_section_animation', [12, 34], False),
    ('create_snapshot', [34, 12], False),
    ('create_combined_map_section_snapshot', [34, 12], False),
    ('create_section_snapshot', [12, 18], False),
    ('create_section_animation', [12, 18], False),
    ('create_section_animation', [34, 12], False),
    ('create_animation', [12, 18], False),
    ('create_animation', [34, 12], False),
    ('create_animation', [12, 34], True),
    ('map_rmsd', [34, 12, 18], False),
    ('section_rmsd', [12, 18, 34], False),
    ('both_rmsd', [34, 12, 18], False),
    ('both_rmsd', [12, 18, 34, 12], False),
    ('map_rmsd_no_reference', [12, 18], False),
    ('map_rmsd_no_overlap', [34, 12, 18], False),
    ('no_output', [12, 34], False),
])
def test_plot_modes_read_matching_means(tmp_path, monkeypatch, capsys, mode, runs, overlays):
    import os
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib.animation import Animation
    from cartopy.mpl.geoaxes import GeoAxes

    # Keep tests offline: actual Cartopy projections, without coastline downloads.
    monkeypatch.setattr(GeoAxes, 'add_feature', lambda *args, **kwargs: None)
    monkeypatch.setattr(GeoAxes, 'coastlines', lambda *args, **kwargs: None)
    roms, glorys = roms_dataset(), glorys_dataset()
    wind = np.broadcast_to(np.arange(12)[:, None, None], (12, 4, 8)).astype(float).copy()
    forcing = xr.Dataset({
        'u10': (('time', 'latitude', 'longitude'), wind),
        'v10': (('time', 'latitude', 'longitude'), wind * 2),
        'msl': (('time', 'latitude', 'longitude'), 100000 + wind * 100
                + np.arange(4)[None, :, None] * 1000),
    }, coords={'time': roms.ocean_time.values, 'latitude': glorys.latitude.values,
               'longitude': glorys.longitude.values})
    stress = xr.Dataset({
        'sustr': (('sms_time', 'eta_u', 'xi_u'), roms.u.values[:, -1]),
        'svstr': (('sms_time', 'eta_v', 'xi_v'), roms.v.values[:, -1]),
    }, coords={'sms_time': roms.ocean_time.values})

    def open_dataset(path, **kwargs):
        if 'ERA5_' in str(path):
            return forcing.copy()
        if 'roms_frc_' in str(path):
            return stress.copy()
        if 'rmsd' in mode and '26km_nNosExchange' in str(path):
            dataset = roms.isel(ocean_time=slice(4, None)).copy(deep=True)
            dataset['temp'] += 2
            dataset['salt'] += 2
            if mode == 'map_rmsd_no_overlap':
                dataset = dataset.assign_coords(ocean_time=dataset.ocean_time + np.timedelta64(100, 'D'))
            return dataset
        return glorys.copy() if 'cmems' in str(path) else roms.copy()

    isfile = os.path.isfile
    monkeypatch.setattr(xr, 'open_dataset', open_dataset)
    monkeypatch.setattr(os.path, 'isfile', lambda path: (
        True if str(path).endswith('.nc') else isfile(path)))
    rendered_frames = []

    def render_animation(self, filename, **kwargs):
        for frame in self.new_frame_seq():
            self._draw_next_frame(frame, blit=False)
            self._fig.canvas.draw()
            rendered_frames.append(frame)
        self._draw_was_started = True

    monkeypatch.setattr(Animation, 'save', render_animation)
    saved_plots = []
    original_savefig = matplotlib.figure.Figure.savefig

    def savefig(fig, filename, *args, **kwargs):
        if 'rmsd' in mode:
            saved_plots.append((str(filename), fig.axes[0]))
        return original_savefig(fig, filename, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, 'savefig', savefig)
    source = Path(__file__).with_name('valid_roms.py')
    tree = ast.parse(source.read_text(encoding='utf-8-sig'), filename=str(source))
    overrides = {
        'runs': runs, 'selected_date': '2018-01-02 18:00',
        'animation_start': None, 'animation_end': None, 'animation_time_delta': '1D',
        'averaging_period': None,
        'path_fig': str(tmp_path), 'velocity_layer': 2, 'plot_currents': True,
        'section_lat_min': -79., 'section_lat_max': -61., 'section_points': 12,
        'plot_winds': overlays, 'plot_msl': overlays, 'plot_nextsim_stress': overlays,
        'map_rmsd': mode.startswith('map_rmsd') or mode == 'both_rmsd',
        'section_rmsd': mode in ('section_rmsd', 'both_rmsd'),
    }
    modes = [
        'create_snapshot', 'create_animation', 'create_section_snapshot',
        'create_section_animation', 'create_combined_map_section_snapshot',
        'create_combined_map_section_animation',
    ]
    overrides.update({name: name == mode for name in modes})
    if mode == 'create_section_animation' or 'rmsd' in mode:
        overrides['section_var'] = 'salt'
        overrides['section_max_depth'] = 100.
    if 'rmsd' in mode:
        overrides['plot_max_lat'] = -70.
    # Change only configuration assignments, not the implementation under test.
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (isinstance(target, (ast.List, ast.Tuple))
                    and [item.id for item in target.elts if isinstance(item, ast.Name)]
                    == ['runs', 'expts']):
                node.value = ast.parse(
                    f"({runs!r}, roms_expt_list.roms_expt_list()[1])", mode='eval').body
            if isinstance(target, ast.Name) and target.id in overrides:
                # runs is converted from one-based indices later in the script.
                if target.id == 'runs' and isinstance(node.value, ast.BinOp):
                    continue
                node.value = ast.parse(repr(overrides[target.id]), mode='eval').body
    ast.fix_missing_locations(tree)
    namespace = {'__name__': '__main__', '__file__': str(source)}
    try:
        if mode == 'no_output':
            with pytest.raises(SystemExit) as stopped:
                exec(compile(tree, str(source), 'exec'), namespace)
            assert stopped.value.code is None
            assert re.search(r'Elapsed time: \d+\.\d{2} minutes\s*$', capsys.readouterr().out)
            return
        if mode in ('map_rmsd_no_reference', 'map_rmsd_no_overlap'):
            message = ('require GLORYS' if mode == 'map_rmsd_no_reference'
                       else 'No common model frames')
            with pytest.raises(ValueError, match=message):
                exec(compile(tree, str(source), 'exec'), namespace)
            return
        exec(compile(tree, str(source), 'exec'), namespace)
        output = capsys.readouterr().out
        assert re.search(r'Elapsed time: \d+\.\d{2} minutes\s*$', output)
        for kind in ('map', 'section'):
            message = f'Plotting {kind} RMSD time series...'
            assert (message in output) == overrides[f'{kind}_rmsd']
            if overrides[f'{kind}_rmsd']:
                saved_line = next(line for line in output.splitlines()
                                  if line.startswith('Saved RMSD time series:')
                                  and f'{kind}_rmsd_' in line)
                assert output.index(message) < output.index(saved_line)
        model = namespace['model_frames']['26km_netD2mQCorrEra5']
        is_mean = 34 in runs
        assert model.index('2018-01-02 18:00') == (1 if is_mean else 7)
        expected = 0.55 if is_mean else 0.4
        assert namespace['get_surface_field'](namespace['roms_datasets'][
            '26km_netD2mQCorrEra5'], 1 if is_mean else 4).mean().item() == pytest.approx(expected)
        if 'animation' in mode:
            assert rendered_frames == [0, 1, 2]
        elif 'rmsd' not in mode:
            assert len(list(tmp_path.rglob('*.png'))) == 1
        if 'rmsd' in mode:
            first = '26km_netD2mQCorrEra5'
            second = '26km_nNosExchange'
            expected_labels = [first, second]
            assert len(saved_plots) == (2 if mode == 'both_rmsd' else 1)
            assert all(Path(path).parent == tmp_path / namespace['expts'][runs[-1] - 1]
                       for path, _ in saved_plots)
            for path, ax in saved_plots:
                assert Path(path).exists()
                assert [line.get_label() for line in ax.lines] == expected_labels
                assert ax.lines[0].get_color() != ax.lines[1].get_color()
                assert [text.get_text() for text in ax.get_legend().get_texts()] == expected_labels
                assert 'Root mean square deviation' in ax.get_ylabel()
                series = namespace['map_rmsd_series' if 'map_rmsd_' in path
                                   else 'section_rmsd_series']
                assert len(series[first][0]) == 3
                assert len(series[second][0]) == 2
                for line, name in zip(ax.lines, expected_labels):
                    np.testing.assert_array_equal(line.get_xdata(), series[name][0])
                    np.testing.assert_allclose(line.get_ydata(), series[name][1])
                    if 'map_rmsd_' in path:
                        dataset = namespace['roms_datasets'][name]
                        time = series[name][0][0]
                        model_field = namespace['get_surface_field'](
                            dataset, namespace['model_frames'][name].index(time),
                            comparison_grid=False).values
                        glorys_field = namespace['get_surface_field'](
                            namespace['roms_datasets']['GLORYS'],
                            namespace['model_frames']['GLORYS'].index(time),
                            comparison_grid=False)
                        reference = interpolate_glorys(
                            glorys_field, dataset.lon_rho.values, dataset.lat_rho.values).values
                        visible = (dataset.mask_rho.values > 0) & (dataset.lat_rho.values <= -70)
                        difference = (model_field - reference)[visible]
                    else:
                        time = series[name][0][0]
                        model_values, model_depths = namespace['read_section'](
                            name, namespace['model_frames'][name].index(time))
                        ref_values, ref_depths = namespace['read_section'](
                            'GLORYS', namespace['model_frames']['GLORYS'].index(time))
                        difference = []
                        for col in range(model_values.shape[1]):
                            order = np.argsort(ref_depths[:, col])
                            ref = np.interp(model_depths[:, col], ref_depths[order, col],
                                            ref_values[order, col], left=np.nan, right=np.nan)
                            visible = ((model_depths[:, col] >= -100)
                                       & (model_depths[:, col] <= 0))
                            difference.extend((model_values[:, col] - ref)[visible])
                        difference = np.asarray(difference)
                    finite = difference[np.isfinite(difference)]
                    assert line.get_ydata()[0] == pytest.approx(np.sqrt(np.mean(finite ** 2)))
            if mode == 'both_rmsd':
                assert [line.get_color() for line in saved_plots[0][1].lines] == [
                    line.get_color() for line in saved_plots[1][1].lines]
        if mode == 'create_animation':
            expected_values = []
            experiments = namespace['expt_list_full']
            for frame in range(len(namespace['common_times'])):
                fields = [
                    namespace['get_surface_field'](
                        namespace['roms_datasets'][expt],
                        namespace['time_indices'][expt][frame]).values
                    for expt in experiments
                ]
                diff = fields[0] - fields[1]
                finite = diff[np.isfinite(diff)]
                expected_values.append(np.sqrt(np.mean(finite ** 2)) if is_mean
                                       else np.mean(finite))
            ax = namespace['ax_ts']
            np.testing.assert_allclose(ax.lines[0].get_ydata(), expected_values)
            np.testing.assert_allclose(namespace['ts_dot'].get_ydata(), expected_values[-1])
            assert ('Root mean square deviation' in ax.get_ylabel()) == is_mean
            assert ax.lines[0].get_label() == (
                'Root mean square deviation' if is_mean else 'Mean Difference')
        if 'combined' in mode:
            assert namespace['combined_expt'] == ('GLORYS' if runs[1] == 34
                                                  else '26km_netD2mQCorrEra5')
            if 'snapshot' in mode:
                assert namespace['frame_time'] == pd.Timestamp('2018-01-02')
            if runs[1] == 12:
                values, depths = namespace['read_section'](namespace['combined_expt'], 1)
                np.testing.assert_allclose(depths[:, 1], [-180., -100., -20.])
                np.testing.assert_allclose(values, 0.55)
        if mode == 'create_section_animation':
            if 34 in runs:
                assert namespace['section_norm'].vmax > 36
            axes = namespace['section_axes']
            assert len(axes) == 4
            assert axes[2].get_title().startswith('Difference:')
            assert len(axes[2].collections) > 0
            statistics = []
            for time in namespace['frames']:
                difference, depths = namespace['read_section_difference'](time)
                visible = (np.isfinite(difference)
                           & (depths >= -overrides['section_max_depth']) & (depths <= 0))
                values = difference[visible]
                statistics.append(np.sqrt(np.mean(values ** 2)) if is_mean else np.mean(values))
            np.testing.assert_allclose(axes[3].lines[0].get_ydata(), statistics)
            if runs == [12, 34]:
                assert statistics[-1] != pytest.approx(np.sqrt(np.nanmean(difference ** 2)))
            assert ('Root mean square deviation' in axes[3].get_ylabel()) == is_mean
            assert ('Root mean square deviation' in axes[2].get_title()) == is_mean
            assert namespace['section_time_marker'].get_xdata()[0] == namespace['frames'][-1]
            np.testing.assert_allclose(namespace['section_statistic_marker'].get_ydata(), statistics[-1])
        if overlays:
            assert namespace['era5_u_frames'].read('u10', 1).mean().item() == 5.5
            assert namespace['msl_frames'].times.equals(model.times)
    finally:
        plt.close('all')


@pytest.mark.parametrize('reverse_depths', [False, True])
def test_section_difference_interpolates_depth_without_extrapolation(reverse_depths):
    from types import SimpleNamespace

    source = Path(__file__).with_name('valid_roms.py')
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == 'read_section_difference')
    depths0 = np.broadcast_to(np.array([-210., -150., -100., -50., -10.])[:, None], (5, 3))
    depths1 = np.broadcast_to(np.array([-200., -100., -20.])[:, None], (3, 3)).copy()
    values0 = 2 * depths0 + 3
    values1 = 2 * depths1
    values1[:, 1] = np.nan  # No shared wet column.
    values1[1, 2] = np.nan  # Do not bridge a missing layer.
    if reverse_depths:
        depths1, values1 = depths1[::-1], values1[::-1]
    sections = {'first': (values0, depths0), 'second': (values1, depths1)}
    namespace = {
        'np': np, 'section_experiments': ['first', 'second'], 'section_points': 3,
        'model_frames': {name: SimpleNamespace(index=lambda time: 0) for name in sections},
        'read_section': lambda name, index: sections[name],
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    difference, depths = namespace['read_section_difference']('2018-01-01')
    np.testing.assert_allclose(difference[1:4, 0], 3)
    assert np.isnan(difference[[0, -1], 0]).all()
    assert np.isnan(difference[:, 1:]).all()
    np.testing.assert_array_equal(depths, depths0)
