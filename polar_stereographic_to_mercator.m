% --- 1. Define Dummy Grid and Velocity Data ---
% Assume standard polar stereographic grid (e.g., North Pole centered)
[X_ps, Y_ps] = meshgrid(-3000000:30000:3000000, -3000000:30000:3000000);
u_ps = 10 * ones(size(X_ps)); % Grid-relative u velocity
v_ps = 5 * ones(size(Y_ps));  % Grid-relative v velocity

% Define the polar stereographic map projection structure
% For WGS84, Central Meridian = -45, Standard Parallel = 70
s_ps = projcrs(3413); % NSIDC Sea Ice Polar Stereographic North (EPSG: 3413)

% --- 2. Convert Polar Stereographic Grid to Lat/Lon ---
[lat_ps, lon_ps] = projinv(s_ps, X_ps, Y_ps);

% --- 3. Rotate Polar Stereographic Winds to True Geophysical ---
% Calculate convergence angle (gamma) between grid north and true north
[~, gamma_ps] = mapidx(s_ps, lat_ps, lon_ps); 

% Rotate components to true East/North
u_geo = u_ps .* cosd(gamma_ps) - v_ps .* sind(gamma_ps);
v_geo = u_ps .* sind(gamma_ps) + v_ps .* cosd(gamma_ps);

% --- 4. Define Target Mercator Grid ---
% Define standard Mercator projection structure
s_mer = projcrs(3857); % Web Mercator (EPSG: 3857)

% Create target bounding box in Latitude and Longitude
lat_vec = 60:0.2:80;
lon_vec = -80:0.2:-10;
[lat_target, lon_target] = meshgrid(lat_vec, lon_vec);

% Project target grid to Mercator X/Y coordinates
[X_mer, Y_mer] = projfwd(s_mer, lat_target, lon_target);

% --- 5. Interpolate Zonal and Meridional Velocities ---
% Interpolate true geophysical components from source lat/lon to target lat/lon
% FscatteredInterpolant or griddedInterpolant can be used
F_u = griddedInterpolant(lon_ps', lat_ps', u_geo', 'linear', 'none');
F_v = griddedInterpolant(lon_ps', lat_ps', v_geo', 'linear', 'none');

u_geo_interp = F_u(lon_target', lat_target')';
v_geo_interp = F_v(lon_target', lat_target')';

% --- 6. Rotate True Winds to Target Mercator Grid Orientation ---
% Standard Mercator grid lines align perfectly with True East and True North.
% Therefore, the convergence angle gamma for a standard Mercator grid is 0.
% If your Mercator grid has a rotated origin, calculate its convergence angle:
[~, gamma_mer] = mapidx(s_mer, lat_target, lon_target);

% Transform true components to target Mercator grid directions
u_merc = u_geo_interp .* cosd(-gamma_mer) - v_geo_interp .* sind(-gamma_mer);
v_merc = u_geo_interp .* sind(-gamma_mer) + v_geo_interp .* cosd(-gamma_mer);


