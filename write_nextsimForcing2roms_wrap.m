%
% D_ECMWF2ROMS:  Driver script to create ROMS forcing NetCDF from ECMWF
%                ERA-Interim Dataset
%
% This is a user modifiable script showing how to create ROMS forcing
% NetCDF files. The data source is the ECMWF's ERA-Interim Dataset
%
% http://apps.ecmwf.int/datasets/data/interim_full_daily/
%
% This global data is available from Jan 1, 1979 to the present. It is
% usually extracted to a regional grid from the ECMWF data server.  No
% attempt is made to interpolate the forcing fields to a particular
% ROMS grid.  ROMS has the capability to perform the spatial and
% temporal interpolation of 2D forcing fields.
%
% This is a template script showing how to create several NetCDF files
% (one per each atmospheric forcing field) using ROMS metadata structure,
% which follows the schema of "nc_inq" or native 'ncinfo" function.
%
% The following parameters are used to extract ERA-Interim fields:
%
% Select time:   00:00:00     12:00:00
%
% Select step:   0  3  6  9  12
%

% svn $Id: d_ecmwf2roms.m 938 2019-01-28 06:35:10Z arango $
%=========================================================================%
%  Copyright (c) 2002-2019 The ROMS/TOMS Group      Hernan G. Arango      %
%    Licensed under a MIT/X style license           John Wilkin           %
%    See License_ROMS.txt                                                 %
%=========================================================================%
%
% Set file names. Input ERA-Interim input data file names.  The data
% was extracted for the Gulf of Mexico (100.5W, 10.5N) to (70.5W, 40.5N) 
% every 3-hours. The dataset was extracted in several annual files:
%
%                                               ERA Variables
%
%   ecmwf_era_atms_2000.nc              time, msl, tcc, v10u, v10u
%   ecmwf_era_flux_2000.nc              time, ewss, nsss, e, tp
%   ecmwf_era_heat_2000.nc              time, sshf, slhf, ssr, str
%   ecmwf_era_temp_2000.nc              time, v2t, v2d, ssrd, par
%   ...
%   ecmwf_era_atms_2012.nc
%   ecmwf_era_flux_2012.nc
%   ecmwf_era_heat_2012.nc
%   ecmwf_era_temp_2012.nc
%
% ERA-Interim variable names:  @ denotes accumulated quantity that must
%                              be divided by the time interval into the
%                              cycle 3, 6, 9 or 12 hours
%
% @  sshf    W m-2 s        surface sensible heat flux
% @  slhf    W m-2 s        surface latent heat flux
% @  ssr     W m-2 s        surface net solar radiation (shortwave)
% @  str     W m-2 s        surface net thermal radiation (longwave)
% @  strd    W m-2 s        surface thermal radiation downwards
% @  ewss    N m-2 s        east-west surface stress
% @  nsss    N m-2 s        north-south surface stress
% @  e       m              evaporation
% @  ro      m              runoff
% @  tcc     nondimensional total cloud cover [0:1]
% @  tp      m              total precipitation
% @  par     W m-2 s        photosynthetically active radiation at surface
%    msl     Pa             mean sea level pressure
%    v10v    m s-1          10 metre U wind component
%    vl0u    m s-1          10 metre V wind component
%    v2t     K              2 metre temperature
%    v2d     K              2 metre dewpoint temperature
%
% This dataset is written in compact way (short numbers). We need to
% convert to floating-point data and scale to ROMS units:
%
%   Uwind       (m s-1)         v10u
%   Vwind       (m s-1)         v10v
%   sustr       (N m-2)         ewss / (3*3600);   3-hour step
%   svstr       (N m-2)         nsss / (3*3600);   3-hour step
%   shflux      (W m-2)         (ssr+str+sshf+slhf) / (3*3600)
%   swrad       (W m-2)         ssr  / (3*3600);   3-hour step
%   lwrad_down  (W m-2)         strd / (3*3600);   3-hour step
%   latent      (W m-2)         slhf / (3*3600);   3-hour step
%   sensible    (W m-2)         sshf / (3*3600):   3-hour step
%   rain        (kg m-2 s-1)    tp * Rho_w / (3*3600)
%   evaporation (kg m-2 s-1)    e  * Rho_w / (3*3600)
%   swflux      (cm day-1)      (e - tp) * 100 / (3/24);  0.125 day step
%   cloud       (nondimesional) tcc
%   Pair        (mb)            msl / 100;   (1 mb = 100 Pa)
%   Tair        (Celsius)       t2m - 273.15;   (1 C = 273.15 K)
%   Qair        (percentage)    100 * (E/Es)
%
% where
%
%   Rho_w = 1000 kg m-3  (water density)
%
%   E  = 6.11 * 10.0 ^ (7.5 * d2m / (237.7 + d2m))    vapor pressure (mb)
%                                                     d2m in Celsius
%
%   Es = 6.11 * 10.0 ^ (7.5 * t2m / (237.7 + t2m))    saturation vapor
%                                                     pressure (mb)
%                                                     t2m in Celsius
%
%--------------------------------------------------------------------------

clear
close all


% Path to downloaded ERA5 data files.
Dir = fullfile('/oscar/data/deeps/private/chorvat/santanarc/n/southern/runs/26km_bbmGlorys_20130106/output/');
Dir = fullfile('/oscar/data/deeps/private/chorvat/santanarc/n/southern/runs/26km_bbm4roms_20130106/output/');
Dir = fullfile('/oscar/data/deeps/private/chorvat/santanarc/n/southern/runs/26km_bbm52km_20130106/output/');
%Dir = fullfile('/oscar/data/deeps/private/chorvat/santanarc/n/southern/runs/26km_bbmCsens1e5_20130106/output/');
%Dir = fullfile('/oscar/data/deeps/private/chorvat/santanarc/n/southern/runs/26km_evp4roms_20130106/output/');

prefix='bbm52km_'

% current script name
mfilename='write_nextsimForcing2roms.m';

% directory to write forcing files
path_frc='/oscar/data/deeps/private/chorvat/santanarc/n/southern/roms_sim/input/forcing_26km/'; 

% Run year by year
StrDay    = datenum(2018,1,1); % always start on the 01-Jan  
EndDay    = datenum(2018,12,31); 

create_new_file= false; %true; % false;

% Base date for ROMS forcing files: "days since 2013-01-01 00:00:00".
mybasedate = datenum(2013,1,1,0,0,0); % epoch

% Various parameters.

spherical = true;                       % Spherical switch

% No need to flip. JRA comes as it should be written 
FlipLat   = false;                       % Flip data in ERA NetCDF files
                                        % (see below information)

nctype    = 'nc_float';                 % Input data is in single precision
Unlimited = true;                       % time dimension is umlimited in
                                        % output files

% Set field element in structure F to process.
doFields = [5 6 7 9 13 14 15 16]; % bulk formula process atm fields below
doFields = [1 3 4 5 19 20]; % net fluxes 
%doFields = [18]; % precip = rain + snow
doFields = [4 5]; 
doFields = [1 3 4 5]; % use 1 only for winds, run with 2 to create file only
doFields = [5]; 


net_lwrad =0;
corr_swrad=0;
corr_lwrad=0;
corr_rain =0;

% Set ROMS and ECMWF-ERA field NetCDF variable names for each forcing
% variable, input file name prefix, output file name. Notice that output
% forcing variables follows ROMS metadata design.
%
% If the ROMS option BULK_FLUXES is NOT activatived, we just need to
% process elements 1:5 in the structure vector (F).  Otherwise, we need
% process almost all the fields below.

clear S F


F( 1).Vname  = {'sustr', 'taux'};
F( 1).Tname  = {'sms_time', 'time'};
F( 1).input  = 'Moorings_';
F( 1).output = 'roms_frc_ustr_nextsim_';
F( 1).scale  = 1.0;

F( 2).Vname  = {'svstr', 'tauy'};
F( 2).Tname  = {'sms_time', 'time'};
F( 2).input  = 'Moorings_';
F( 2).output = 'roms_frc_vstr_nextsim_';
F( 2).scale  = 1.0;

F( 3).Vname  = {'shflux', 'null'};
F( 3).Tname  = {'shf_time', 'time'};
F( 3).input  = 'Moorings_';
%F( 3).output = 'roms_frc_shflux_nextsim_';
%F( 3).output = 'roms_frc_shflux_nonice_nextsim_';
F( 3).output = 'roms_frc_shflux_icefixeda1000_nextsim_';
%F( 3).output = 'roms_frc_shflux_exCsens1e5_nextsim_';
F( 3).scale  = 1.0;

F( 4).Vname  = {'swflux', 'null'};
F( 4).Tname  = {'swf_time', 'time'};
F( 4).input  = 'Moorings_';
F( 4).output = 'roms_frc_swflux_nextsim_';
F( 4).scale  = 1.0;

% shortwave radiation under ice and in the open ocean
F( 5).Vname  = {'swrad', 'null'};
F( 5).Tname  = {'srf_time',  'time'};
F( 5).input  = 'Moorings_';
%F( 5).output = 'roms_frc_swrad_nextsim_';
F( 5).output = 'roms_frc_swrad_ice_nextsim_';
F( 5).scale  = 1.0;

F( 6).Vname  = {'Uwind', 'u10'};
F( 6).Tname  = {'wind_time', 'time'};
F( 6).input  = 'ERA5_';
F( 6).output = 'roms_frc_wind_era5_';
F( 6).scale  = 1.0;

F( 7).Vname  = {'Vwind', 'v10'};
F( 7).Tname  = {'wind_time', 'time'};
F( 7).input  = 'ERA5_';
F( 7).output = 'roms_frc_wind_era5_';
F( 7).scale  = 1.0;

if net_lwrad==0
  F( 8).Vname  = {'lwrad', 'msdwlwrf'};
  F( 8).Tname  = {'lrf_time',  'time'};
  F( 8).input  = 'ERA5_';
  F( 8).output = 'roms_frc_lwrad_corr_era5_';
  %F( 8).scale  = -1.0/(3*3600.0);
  F( 8).scale  = 1.0;
  if corr_lwrad==1
    F( 8).scale  = 0.6;
  end
else
  F( 8).Vname  = {'lwrad', 'msdwlwrf'};
  F( 8).Tname  = {'lrf_time',  'time'};
  F( 8).input  = 'ERA5_';
  F( 8).output = 'roms_frc_netlwrad_era5_';
  %F( 8).scale  = -1.0/(3*3600.0);
  F( 8).scale  = 1.0;
end

F( 9).Vname  = {'lwrad_down', 'msdwlwrf'};
F( 9).Tname  = {'lrf_time',  'time'};
F( 9).input  = 'ERA5_';
if corr_lwrad==1
  F( 9).scale  = 1.4;
  F( 9).output = 'roms_frc_lwrad_down_1.4corr_era5_';
else
  F( 9).output = 'roms_frc_lwrad_down_era5_';
  %F( 9).scale  = -1.0/(3*3600.0);
  F( 9).scale  = 1.0;
end

F(10).Vname  = {'latent', 'slhf'};
F(10).Tname  = {'lhf_time',  'time'};
F(10).input  = 'ERA5_';
F(10).output = 'gom_latent_era.nc';
F(10).scale  = -1.0/(3*3600.0);

F(11).Vname  = {'sensible', 'sshf'};
F(11).Tname  = {'sen_time',  'time'};
F(11).input  = 'ERA5_';
F(11).output = 'gom_sensible_era.nc';
F(11).scale  = -1.0/(3*3600.0);

F(12).Vname  = {'cloud', 'tcc'};
F(12).Tname  = {'cloud_time',  'time'};
F(12).input  = 'ERA5_';
F(12).output = 'gom_cloud_era.nc';
F(12).scale  = 1.0;

F(13).Vname  = {'rain', 'mtpr'};
F(13).Tname  = {'rain_time',  'time'};
F(13).input  = 'ERA5_';
if corr_swrad==1
  F(13).scale  = 1.4;
  F(13).output = 'roms_frc_rain_1.4corr_era5_';
  %F(13).scale  = -1000.0/(3*3600.0);
else
  F(13).output = 'roms_frc_rain_era5_';
  %F(13).scale  = -1000.0/(3*3600.0);
  F(13).scale  = 1.0;
end

F(14).Vname  = {'Pair', 'msl'};
F(14).Tname  = {'pair_time',  'time'};
F(14).input  = 'ERA5_';
F(14).output = 'roms_frc_pair_era5_';
F(14).scale  = 0.01; % fine   

F(15).Vname  = {'Tair', 't2m'};
F(15).Tname  = {'tair_time',  'time'};
F(15).input  = 'ERA5_';
F(15).output = 'roms_frc_temp_era5_';
F(15).scale  = 1.0;

F(16).Vname  = {'Qair', 'd2m'};        
F(16).Tname  = {'qair_time',  'time'};  
F(16).input  = 'ERA5_';       
F(16).output = 'roms_frc_humid_era5_perc_';
F(16).scale  = 1.0;

F(17).Vname  = {'PAR', 'par'};
F(17).Tname  = {'srf_time',  'time'};
F(17).input  = 'ERA5_';
F(17).output = 'gom_PAR_era.nc';
F(17).scale  = -1.0/(3*3600.0);

F(18).Vname  = {'snow', 'msr'};
F(18).Tname  = {'snow_time',  'time'};
F(18).input  = 'ERA5_';
if corr_swrad==1
  F(18).scale  = 1.4;
  F(18).output = 'roms_frc_rain_1.4corr_era5_';
  %F(13).scale  = -1000.0/(3*3600.0);
else
  F(18).output = 'roms_frc_snow_era5_';
  %F(13).scale  = -1000.0/(3*3600.0);
  F(18).scale  = 1.0;
end

F(19).Vname  = {'SST', 'sst'};
F(19).Tname  = {'sst_time', 'time'};
F(19).input  = 'Moorings_';
%F(19).output = 'roms_frc_sst_nextsim_';
F(19).output = 'roms_frc_sst_bsose_';
F(19).scale  = 1.0;

F(20).Vname  = {'dQdSST', 'null'};
F(20).Tname  = {'sst_time', 'time'};
F(20).input  = 'Moorings_';
%F(20).output = 'roms_frc_dqsst_nextsim_';
F(20).output = 'roms_frc_dqsst_era5_nextsim_';
F(20).scale  = 1.0;

%--------------------------------------------------------------------------
% ROMS
path_mod='/oscar/data/deeps/private/chorvat/santanarc/n/southern/roms_sim/input/ini_26km/';
% grd
sufix='roms_rst_2013-01-02.nc'; %grd/
filegrd=[path_mod,sufix];% ,'roms_grd_small.nc']; %'nz_roms_grid.nc'];
grd=roms_get_grid(filegrd,filegrd); % from a history file
lon_mod=grd.lon_rho;
lat_mod=grd.lat_rho;
lon_u=grd.lon_u;
lat_u=grd.lat_u;
lon_v=grd.lon_v;
lat_v=grd.lat_v;

loni=min(lon_mod(:)); % 172.66151247703385;
lonf=max(lon_mod(:)); %179.64135846748047;
lati=min(lat_mod(:)); %-38;%.87989849066502;
latf=max(lat_mod(:)); %-32.946064136149765;

% Source forcing file lon and lat 
aviso_file=[Dir,'Moorings_2018m01.nc'];
aviso_nc=aviso_file;
lon_aviso=double(ncread(aviso_nc,'longitude'));
lat_aviso=double(ncread(aviso_nc,'latitude'));
%lon_aviso=lon_aviso+180;
lon_aviso=wrapTo360(lon_aviso);
%return

%--------------------------------------------------------------------------


%--------------------------------------------------------------------------
% Create surface forcing NetCDF files: build creation parameters
% structure, S.  We want to create a single file for each forcing
% field.  However, the wind components "Uwind" and "Vwind" are
% saved in the same NetCDF file.
%--------------------------------------------------------------------------

Tindex       = [];
ReplaceValue = NaN;
PreserveType = true;
mode = netcdf.getConstant('CLOBBER');                    % overwrite!!!
mode = bitor(mode,netcdf.getConstant('64BIT_OFFSET'));

% The strategy here is to build manually the NetCDF metadata structure to
% facilitate creating several NetCDF file in a generic and compact way.
% This structure is similar to that returned by "nc_inq" or native Matlab
% function "ncinfo".
%
% Notice that we call the "roms_metadata" function to create the fields
% in the structure.  Then, we call "check_metadata" for fill unassigned
% values and to check for consistency.

OutFiles = {};

yearstr   = datestr(StrDay, 'yyyy'); % be used in the input filename


if create_new_file

  % Create forcing NetCDF files.
  for n = doFields,


    ncname = strcat(path_frc,prefix,char(F(n).output),yearstr,'.nc'); % output filename 
    Vname  = char(F(n).Vname{1}); % var roms name: sustr
    Tname  = char(F(n).Tname{1}); % var time roms name: sms_time
  
  
    disp(['Use create_file as a flag at the begining']);
    disp(['Append nextsim files month by month later']);
    pause(1)
  
    %return
  
    if (n == 1),
      create_file = true;
      %create_file = false;
    else
      create_file = ~any(strcmp(OutFiles, ncname));
    end
    OutFiles = [OutFiles, ncname];
  
    %InpFile  = fullfile(Dir, strcat(char(F(n).input), char(F(n).Vname{2}), '_y', yearstr, 'm01.nc'));
    InpFile  = fullfile(Dir, strcat(char(F(n).input), yearstr, 'm01.nc'));
  
    if (create_file),
      disp(blanks(1));
      disp(['** Creating ROMS NetCDF forcing file: ', ncname,' **']);
      disp(blanks(1))
    end
    
    % Output file
    %S.Filename = strcat(path_frc,ncname,yearstr,'.nc');
    %S.Filename = strcat(ncname,yearstr,'.nc');
    S.Filename = ncname;
  
    try
      lon = nc_read(InpFile, 'lon',                                   ...
                    Tindex, ReplaceValue, PreserveType);
      lat = nc_read(InpFile, 'lat',                                   ...
                    Tindex, ReplaceValue, PreserveType);
    catch
      lon = nc_read(InpFile, 'longitude',                             ...
                    Tindex, ReplaceValue, PreserveType);
      lat = nc_read(InpFile, 'latitude',                              ...
                    Tindex, ReplaceValue, PreserveType);
    end
  
    %if n==6 || n==7
    %  lonjra=lon_bath;
    %  latjra=lat_bath;
    %else
    %  lonjra=lon(ilona:flona);
    %  latjra=lat(ilata:flata);
    %end
  
    %lon=lon(ilona:flona);
    %lat=lat(ilata:flata);
    %[lonm,latm]=meshgrid(lon,lat);
    %rotk=-3;
    %lon=rot90(lon,rotk);
    %lat=rot90(lat,rotk);
    %lon=fliplr(lon);
    %lat=fliplr(lat);
  
  
  % We want the longitude in the range from -180 to 180 instead of 0 to 360. - NOT THE CASE IN THE Southern Ocean
  % Notice that the latitude is flip so the origin is at southwest corner
  % of the extracted grid (LonMin,LatMin)
  
    if n==1
      ROMS_lon = lon_u; 
      ROMS_lat = lat_u;
    elseif n==2
      ROMS_lon = lon_v; 
      ROMS_lat = lat_v;
    else
      ROMS_lon = lon_mod; 
      ROMS_lat = lat_mod;
    end
    ROMS_lon=ROMS_lon';
    ROMS_lat=ROMS_lat';
  
    %ind = find(ROMS_lon > 180);
    %if (~isempty(ind)),
    %  ROMS_lon(ind) = ROMS_lon(ind) - 360;
    %end
  
    %ROMS_lon = ROMS_lon + 180;
    %ROMS_lon(end) = 359.99999; 
  
    %if (FlipLat),
    %  ROMS_lat = flipud(latjra);
    %else
    %  ROMS_lat = lat_mod;
    %end
  
  
    %if n==6 || n==7
    %  Im = length(ROMS_lon);
    %  Jm = length(ROMS_lat);
    %else
      [Im,Jm] = size(ROMS_lon);
      %Jm = length(ROMS_lat);
    %end
  
    %return
  
    S.Attributes(1).Name      = 'type';
    S.Attributes(1).Value     = 'FORCING file';
  
    S.Attributes(2).Name      = 'title';
    S.Attributes(2).Value     = ['neXtSIM surface forcing, ',           ...
                                 '30-90oS'];
  
    S.Attributes(3).Name      = 'history';
    S.Attributes(3).Value     = ['Forcing file created with ',            ...
                                 which(mfilename) ' on ' date_stamp];
  
    %S.Dimensions(1).Name      = 'lon';
    if n==1 %|| n==2
      S.Dimensions(1).Name      = 'xi_u';
      S.Dimensions(2).Name      = 'eta_u';
      S.Dimensions(1).Length    = Im;
      S.Dimensions(2).Length    = Jm;
    elseif n==2
      S.Dimensions(1).Name      = 'xi_v';
      S.Dimensions(2).Name      = 'eta_v';
      S.Dimensions(1).Length    = Im;
      S.Dimensions(2).Length    = Jm;
    else
      S.Dimensions(1).Name      = 'xi_rho';
      S.Dimensions(2).Name      = 'eta_rho';
      S.Dimensions(1).Length    = Im;
      S.Dimensions(2).Length    = Jm;
    end
  % S.Dimensions(1).Name      = 'dim1';
    %S.Dimensions(1).dim2      = Jm;
    S.Dimensions(1).Unlimited = false;
  
    %S.Dimensions(2).Name      = 'lat';
    %S.Dimensions(2).dim1      = Im;
    %S.Dimensions(2).Length      = Jm;
    S.Dimensions(2).Unlimited = false;
  
    S.Dimensions(3).Name      = Tname;
    S.Dimensions(3).Length    = nc_constant('nc_unlimited');
    S.Dimensions(3).Unlimited = false; % true;
  
    S.Variables(1) = roms_metadata('spherical');
    if n==1 %|| n==2
      S.Variables(2) = roms_metadata('lon_u');
      S.Variables(3) = roms_metadata('lat_u');
    elseif n==2
      S.Variables(2) = roms_metadata('lon_v');
      S.Variables(3) = roms_metadata('lat_v');
    else
      S.Variables(2) = roms_metadata('lon_rho');
      S.Variables(3) = roms_metadata('lat_rho');
    end
  
  %  S.Variables(2) = roms_metadata('dim1');
  %  S.Variables(3) = roms_metadata('dim2');
    S.Variables(4) = roms_metadata(Tname, [], [], Unlimited);
    S.Variables(5) = roms_metadata(Vname, spherical, nctype, Unlimited);
  
  
  % Edit the time variable 'units" attribute for the correct reference
  % time and add calendar attribute.
  
    natts = length(S.Variables(4).Attributes);
    iatt  = strcmp({S.Variables(4).Attributes.Name}, 'units');
    S.Variables(4).Attributes(iatt).Value = ['days since ' datestr(mybasedate,31)]; % mybasedate = epoch
  
    S.Variables(4).Attributes(natts+1).Name  = 'calendar';
    S.Variables(4).Attributes(natts+1).Value = 'gregorian';
  
  % Change the dimensions of "shflux", "swflux", "sustr" or "svstr" to
  % (lon,lat) dimensions to allow interpolation from a coarser grid in
  % ROMS. As default, 'roms_metadata' uses ROMS native coordinates.
  %
  % This illustrates also how to manipulate the default metadata values set
  % in 'roms_metadata'.  It has to be done before calling 'check_metadata'.
  
  %  %    strcmp(Vname, 'svstr')),
  %    S.Variables(5).Dimensions(1).Name = 'lon';
  %    S.Variables(5).Dimensions(2).Name = 'lat';
  %%    S.Variables(5).Dimensions(1).Name = 'dim1';
  %%    S.Variables(5).Dimensions(2).Name = 'dim2';
  %  %end
  
    if n==1 %|| n==2
      S.Variables(5).Dimensions(1).Name = 'xi_u';
      S.Variables(5).Dimensions(2).Name = 'eta_u';
    elseif n==2
      S.Variables(5).Dimensions(1).Name = 'xi_v';
      S.Variables(5).Dimensions(2).Name = 'eta_v';
    else
      S.Variables(5).Dimensions(1).Name = 'xi_rho';
      S.Variables(5).Dimensions(2).Name = 'eta_rho';
    end
  
      % trying to include grid info into the forcing file
      %S.Variables(6) =roms_metadata('h'       );
      %S.Variables(7) =roms_metadata('f'       );
      %S.Variables(8) =roms_metadata('pm'      );
      %S.Variables(9) =roms_metadata('pn'      );
      %S.Variables(10)=roms_metadata('lon_rho' );
      %S.Variables(11)=roms_metadata('lat_rho' );
      %S.Variables(12)=roms_metadata('angle'   );
      %S.Variables(13)=roms_metadata('mask_rho');
      %S.Variables(14)=roms_metadata('mask_u'  ); 
      %S.Variables(15)=roms_metadata('mask_v'  ); 
  
      %for idd=6:15
      %  S.Variables(idd).Dimensions(1).Name      = 'xi_rho';
      %  S.Variables(idd).Dimensions(1).Length    = size(grd.h,1);
      %  S.Variables(idd).Dimensions(1).Unlimited = false;
      %  S.Variables(idd).Dimensions(2).Name      = 'eta_rho';
      %  S.Variables(idd).Dimensions(2).Length    = size(grd.h,2);
      %  S.Variables(idd).Dimensions(2).Unlimited = false;
      %end
    
  % Check ROMS metadata structure.  Fill unassigned fields.
  
    S = check_metadata(S);
    
  % Create forcing NetCDF files.  Write our coordinates. Notice that
  % "nc_append" is used here since we want both wind components "Uwind"
  % and "Vwind" to be in the same output NetCDF file for CF conventions.
  
    
    if (create_file),
      ncid = nc_create(S.Filename, mode, S); % create a new NetCDF file
  
  %    lon = repmat(ROMS_lon,  [1 Jm]);
  %    lat = repmat(ROMS_lat', [Im 1]);
      %lon = ROMS_lon;
      %lat = ROMS_lat;
      if n==1
        ROMS_lon = lon_u; 
        ROMS_lat = lat_u;
      elseif n==2
        ROMS_lon = lon_v; 
        ROMS_lat = lat_v;
      else
        ROMS_lon = lon_mod; 
        ROMS_lat = lat_mod;
      end
      ROMS_lon=ROMS_lon';
      ROMS_lat=ROMS_lat';
    
      status = nc_write(S.Filename, 'spherical', int32(spherical));
      if n==1 %|| n==2
      status = nc_write(S.Filename, 'lon_u',       ROMS_lon);
      status = nc_write(S.Filename, 'lat_u',       ROMS_lat);
      elseif n==2
      status = nc_write(S.Filename, 'lon_v',       ROMS_lon);
      status = nc_write(S.Filename, 'lat_v',       ROMS_lat);
      else
      status = nc_write(S.Filename, 'lon_rho',       ROMS_lon);
      status = nc_write(S.Filename, 'lat_rho',       ROMS_lat);
      end
      %return
  
      % extra variables for grid interpolation
      %nccreate(S.Filename, 'h'       ,'Dimensions', {'xi_rho', size(grd.h,2), 'eta_rho', size(grd.h,1)});
      %nccreate(S.Filename, 'f'       ,'Dimensions', {'xi_rho', size(grd.h,2), 'eta_rho', size(grd.h,1)});
      %nccreate(S.Filename, 'pm'      ,'Dimensions', {'xi_rho', size(grd.h,2), 'eta_rho', size(grd.h,1)});
      %nccreate(S.Filename, 'pn'      ,'Dimensions', {'xi_rho', size(grd.h,2), 'eta_rho', size(grd.h,1)});
      %nccreate(S.Filename, 'lon_rho' ,'Dimensions', {'xi_rho', size(grd.h,2), 'eta_rho', size(grd.h,1)});
      %nccreate(S.Filename, 'lat_rho' ,'Dimensions', {'xi_rho', size(grd.h,2), 'eta_rho', size(grd.h,1)});
      %nccreate(S.Filename, 'angle'   ,'Dimensions', {'xi_rho', size(grd.h,2), 'eta_rho', size(grd.h,1)});
      %nccreate(S.Filename, 'mask_rho','Dimensions', {'xi_rho', size(grd.h,2), 'eta_rho', size(grd.h,1)});
      %nccreate(S.Filename, 'mask_u'  ,'Dimensions', {'xi_u', size(grd.mask_u,2), 'eta_u', size(grd.mask_u,1)}); 
      %nccreate(S.Filename, 'mask_v'  ,'Dimensions', {'xi_v', size(grd.mask_v,2), 'eta_v', size(grd.mask_v,1)}); 
  
  
      %status = nc_write(S.Filename, 'h',grd.h');
      %status = nc_write(S.Filename, 'f',grd.f');
      %status = nc_write(S.Filename, 'pm',grd.pm');
      %status = nc_write(S.Filename, 'pn',grd.pn');
      %status = nc_write(S.Filename, 'lon_rho',grd.lon_rho');
      %status = nc_write(S.Filename, 'lat_rho',grd.lat_rho');
      %status = nc_write(S.Filename, 'angle',grd.angle');
      %status = nc_write(S.Filename, 'mask_rho',grd.mask_rho');
      %status = nc_write(S.Filename, 'mask_u',grd.mask_u');
      %status = nc_write(S.Filename, 'mask_v',grd.mask_v');
  
    else
      nc_append(S.Filename, S)               % append to existing NetCDF file
    end
  
  end

end % if create_new_file



%--------------------------------------------------------------------------
% Convert forcing data to floating-point and scale to ROMS units.
%--------------------------------------------------------------------------

% This particular data set has a time coordinate in days starting
% on 1-Jan-1900.

epoch = datenum('01-Jan-1900'); % era5 and nextsim start time

% Set reference time for this application using the specified base date.

ref_time = (mybasedate - epoch);

StrYear  = str2num(datestr(StrDay, 'yyyy'));
EndYear  = str2num(datestr(EndDay, 'yyyy'));
StrMonth  = str2num(datestr(StrDay, 'mm'));
EndMonth  = str2num(datestr(EndDay, 'mm'));

MyRec = zeros([1 length(F)]);

disp(blanks(1));

for n = doFields,

  % loading ERA5 and BSOSE lon lat if dQdSST  
  if strcmp(F(n).output,'roms_frc_dqsst_era5_nextsim_') || strcmp(F(n).output,'roms_frc_sst_bsose_');

    % Source forcing file lon and lat
    path_era5='/oscar/data/deeps/private/chorvat/data/ERA5/proc/';
    era5_nc=[path_era5,'ERA5_u10_y2018.nc'];
    time_era5=double(ncread(era5_nc,'time'))./24+datenum(1900,1,1); % hours since 1900-01-01 00:00:00.0
    lon_era5=double(ncread(era5_nc,'longitude')); lon_era5(end)=360;
    lat_era5=double(ncread(era5_nc,'latitude'));
    [lon_era5m,lat_era5m]=meshgrid(lon_era5,lat_era5);

    bsose_nc='/oscar/data/deeps/private/chorvat/data/BSOSE/proc/3m/BSOSE_I139_2013to2021_5dy_3m.nc';
    time_bsose=ncread(bsose_nc,'time')./24+datenum(1950,1,1); % hours since 1950-01-01 00:00:00
    lon_bsose=double(ncread(bsose_nc,'longitude'));
    lat_bsose=double(ncread(bsose_nc,'latitude'));
    [lon_bsosem,lat_bsosem]=meshgrid(lon_bsose,lat_bsose);
    
  end


  year  = StrYear;

  while (year <= EndYear)

  % loop over months for nextsim output files
  for month=StrMonth:EndMonth 

    suffix  = strcat(num2str(year), '.nc');
    %InpFile = fullfile(Dir, strcat(char(F(n).input),suffix));
    %InpFile  = fullfile(Dir, strcat(char(F(n).input), char(F(n).Vname{2}), '_y', num2str(year), '.nc'));
    InpFile  = fullfile(Dir, strcat(char(F(n).input), yearstr, 'm',num2str(month,'%02d'),'.nc'));

    %OutFile = char(F(n).output);
    OutFile = strcat(path_frc,prefix,char(F(n).output),num2str(year),'.nc'); % output filename
    if n==1
      OutFileV = strcat(path_frc,prefix,char(F(n+1).output),num2str(year),'.nc'); % output filename
    end 
    Troms   = char(F(n).Tname{1});
    Tecmwf  = char(F(n).Tname{2});
    Vroms   = char(F(n).Vname{1});
    Vecmwf  = char(F(n).Vname{2});
    scale   = abs(F(n).scale);

% Determine time records to process.

    time = nc_read(InpFile, Tecmwf);
    %time = time ./ 24;                              % hours to day

    StrRec = 1;
    EndRec = length(time); % 31*24; % 

    [dif StrRec]=nanmin(abs(StrDay-(epoch+time)));
    [dif EndRec]=nanmin(abs(EndDay-(epoch+time)));

    switch Vroms
      case 'SST'
      Records=[StrRec,EndRec];
      case 'dQdSST'
      Records=[StrRec,EndRec];
      otherwise
      Records=StrRec:EndRec;
    end

% Read and write forcing fields. The forcing field are scaled to ROMS
% units.

    for Rec=Records,

      MyRec(n) = MyRec(n) + 1;

      mydate = datestr(epoch+time(Rec));

      disp(['** Processing: ', Vroms, '  for  ',mydate,' **']);  

      frc_time = time(Rec) - ref_time;

      switch Vroms
        case 'Tair'
          field = nc_read(InpFile, Vecmwf, Rec);
          field = field - 273.15;                   % Kelvin to Celsius

        case 'Qair'     
          tdew  = nc_read(InpFile, Vecmwf, Rec);
          Tair_file = fullfile(Dir, strcat(char(F(15).input), char(F(15).Vname{2}), '_y', num2str(year), '.nc'));
          tsur  = nc_read(Tair_file, char(F(15).Vname{2}), Rec);
          tsur  = tsur - 273.15;
          tdew  = tdew - 273.15;
          E     = 6.11 .* 10.0 .^ (7.5 .* tdew ./ (237.7 + tdew));
          Es    = 6.11 .* 10.0 .^ (7.5 .* tsur ./ (237.7 + tsur));
          field = 100.0 .* (E ./ Es);
          field(field<0)=0;
          field(field>100)=100;

        case 'rain'     
          rain  = nc_read(InpFile, Vecmwf, Rec);
          snow_file = fullfile(Dir, strcat(char(F(n).input), 'msr', '_y', num2str(year), '.nc')); % mean snowfall rate
          snow  = nc_read(snow_file, 'msr', Rec);

          field = rain+snow;
          field(field<0)=0;
          %field(field>100)=100;

        case 'swflux'     
          fwflux  = nc_read(InpFile, 'fwflux' , Rec);      % upward freshwater flux / direction is wrong on the nextsim file
          field = (fwflux) ./ 1000; % dividing by rho air (1000 kg/m3) and *-1 to make it upward           

        case 'shflux'   

	  if strcmp(F(n).output,'roms_frc_shflux_nonice_nextsim_');

	    display(['net heat flux using net shortwave (solar) + longwave + sensible + latent'])
            sensbl = nc_read(InpFile, 'hfss' , Rec);  % sensible
            latent = nc_read(InpFile, 'hfsl', Rec);   % latent
            nlwrad = nc_read(InpFile, 'rls', Rec);    % net longwave
            nswrad = nc_read(InpFile, 'rss', Rec);    % net shortwave upward
            field = (sensbl+latent+nlwrad+nswrad) .* -1;

	  elseif strcmp(F(n).output,'roms_frc_shflux_nextsim_') || strcmp(F(n).output,'roms_frc_shflux_exchange_nextsim_') || strcmp(F(n).output(1:23),'roms_frc_shflux_exCsens'); %1e4_nextsim_'); 

	    display(['net heat flux using net shortwave (solar) + non solar = longwave+sensible+latent+ice heat fluxes'])
            %swrad = nc_read(InpFile, 'ssrd', Rec);    % downward shortwave 
            nswrad = nc_read(InpFile, 'rss', Rec);    % net shortwave upward
            nonsol = nc_read(InpFile, 'rsnos', Rec);    % surface_net_downward_nonsolar_heatflux = longwave+sensible+latent+ice heat fluxes
            field = -nswrad+nonsol;

	  elseif strcmp(F(n).output,'roms_frc_shflux_icefixeda1000_nextsim_');

	    display(['net heat flux using net shortwave (solar) + longwave + sensible + latent + ice negative'])
            sensbl = nc_read(InpFile, 'hfss' , Rec);  % sensible
            latent = nc_read(InpFile, 'hfsl', Rec);   % latent
            nlwrad = nc_read(InpFile, 'rls', Rec);    % net longwave
            nswrad = nc_read(InpFile, 'rss', Rec);    % net shortwave upward
            nonsol = nc_read(InpFile, 'rsnos', Rec);    % surface_net_downward_nonsolar_heatflux = longwave+sensible+latent+ice heat fluxes

	    ice=nonsol-(sensbl+latent+nlwrad) .* -1;
	    icen=ice; icen(icen>1E-3)=-1000;
	    id=find(icen<-0.1 & icen>-1000); icen(id)=-1000;
	    %id=find(icen<-1 & icen>-1000); icen(id)=-1000;
	    %icen=ice; icen(icen>-20)=-200;
            field = (sensbl+latent+nlwrad+nswrad) .*-1 + icen;

	    %load rwb.mat
            %dats='ice'; eval(['data=',dats,';']); figure; hold on;   imagesc(data); title(dats); shading flat; colorbar; colormap(rwb); caxis([-100 100])
            %dats='icen'; eval(['data=',dats,';']); figure; hold on;  imagesc(data); title(dats); shading flat; colorbar; colormap(rwb); caxis([-300 300])
            %dats='field'; eval(['data=',dats,';']); figure; hold on; imagesc(data); title(dats); shading flat; colorbar; colormap(rwb); caxis([-500 500])
            %return

	  end
          %data=field; figure; hold on; pcolor(data); shading flat; colorbar;
	  %return


        case 'SST'  

          if strcmp(F(n).output,'roms_frc_sst_bsose_');

	    nt=2;
		
            if Rec==StrRec;
              inidate = epoch+time(StrRec);
              findate = epoch+time(round((EndRec-StrRec)/nt));

	    else%if Rec==EndRec;

              frc_time = time(round((EndRec-StrRec)/nt)) - ref_time;
              inidate = epoch+time(round((EndRec-StrRec)/nt));
              findate = epoch+time(EndRec);

              mydate = datestr(epoch+time(round((EndRec-StrRec)/nt)));
              disp(['** Processing: ', Vroms, '  for  ',mydate,' **']);

	    end

	    [dif ini_bso]=nanmin(abs(time_bsose-inidate));
	    [dif fin_bso]=nanmin(abs(time_bsose-findate));

	    % sst
            vn='thetao'; data=double(ncread(bsose_nc,vn,[1 1 1 ini_bso],[Inf Inf Inf fin_bso-ini_bso+1])); data=squeeze(nanmean(data,4)); eval([vn,'_bsose=data;']);
	    sst_era5=griddata(lon_bsose,lat_bsose,thetao_bsose',lon_era5,lat_era5')';
	    field=sst_era5';
	    
	  else

            if Rec==StrRec;
	            
	      nt=2;
	      sst = nc_read(InpFile, 'sst');    
	      %sst1=nanmean(sst,3);
	      sst1=nanmean(sst(:,:,StrRec:round((EndRec-StrRec)/nt)),3);
	      sst2=nanmean(sst(:,:,EndRec-round((EndRec-StrRec)/nt):end),3);

	      %load rwb.mat
              %dats='sst1'; eval(['data=',dats,';']); figure; hold on; pcolor(data); title(dats); shading flat; colorbar; colormap(rwb); %caxis([-100 100])
              %dats='sst2'; eval(['data=',dats,';']); figure; hold on; pcolor(data); title(dats); shading flat; colorbar; colormap(rwb); %caxis([-100 100])
              %return

              field = sst1;

	    else%if Rec==EndRec;

              frc_time = time(round((EndRec-StrRec)/nt)) - ref_time;
              mydate = datestr(epoch+time(round((EndRec-StrRec)/nt)));
              disp(['** Processing: ', Vroms, '  for  ',mydate,' **']);
              field = sst2;
              %break

	    end

	  end

        case 'dQdSST'   

          if strcmp(F(n).output,'roms_frc_dqsst_era5_nextsim_');

%get nextsim/bsose sst and interp to era5 lon lat
%get era5 time, and get fields at selected times and compute mean
%then interpolate to roms outside the switch/case statement

	    nt=2;
		
            if Rec==StrRec;
              inidate = epoch+time(StrRec);
              findate = epoch+time(round((EndRec-StrRec)/nt));

	    else%if Rec==EndRec;

              frc_time = time(round((EndRec-StrRec)/nt)) - ref_time;
              inidate = epoch+time(round((EndRec-StrRec)/nt));
              findate = epoch+time(EndRec);

              mydate = datestr(epoch+time(round((EndRec-StrRec)/nt)));
              disp(['** Processing: ', Vroms, '  for  ',mydate,' **']);

	    end

	    [dif ini_bso]=nanmin(abs(time_bsose-inidate));
	    [dif fin_bso]=nanmin(abs(time_bsose-findate));

	    % sst
            vn='thetao'; data=double(ncread(bsose_nc,vn,[1 1 1 ini_bso],[Inf Inf Inf fin_bso-ini_bso+1])); data=squeeze(nanmean(data,4)); eval([vn,'_bsose=data;']);
	    sst_era5=griddata(lon_bsose,lat_bsose,thetao_bsose',lon_era5,lat_era5')';
            %dats='sst_era5'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])

	    [dif ini_era5]=nanmin(abs(time_era5-inidate));
	    [dif fin_era5]=nanmin(abs(time_era5-findate));

	    % wspd
            vn='u10'; data=double(ncread([path_era5,'ERA5_',vn,'_y',num2str(year),'.nc'],vn,[1 1 ini_era5],[Inf Inf fin_era5-ini_era5+1])); data=nanmean(data,3); eval([vn,'_era5=data;']);
            vn='v10'; data=double(ncread([path_era5,'ERA5_',vn,'_y',num2str(year),'.nc'],vn,[1 1 ini_era5],[Inf Inf fin_era5-ini_era5+1])); data=nanmean(data,3); eval([vn,'_era5=data;']);
	    wspd=sqrt(u10_era5.^2+v10_era5.^2);
            %dats='wspd'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])
            %return

	    % air pressure, t2m and d2m
            vn='msl'; data=double(ncread([path_era5,'ERA5_',vn,'_y',num2str(year),'.nc'],vn,[1 1 ini_era5],[Inf Inf fin_era5-ini_era5+1])); data=nanmean(data,3); eval([vn,'_era5=data./100;']);
            %dats='msl_era5'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])

            vn='d2m'; data=double(ncread([path_era5,'ERA5_',vn,'_y',num2str(year),'.nc'],vn,[1 1 ini_era5],[Inf Inf fin_era5-ini_era5+1])); data=nanmean(data,3); eval([vn,'_era5=data;']);
            vn='t2m'; data=double(ncread([path_era5,'ERA5_',vn,'_y',num2str(year),'.nc'],vn,[1 1 ini_era5],[Inf Inf fin_era5-ini_era5+1])); data=nanmean(data,3); eval([vn,'_era5=data;']);
            tdew  = d2m_era5;
            tsur  = t2m_era5;
            tsur  = tsur - 273.15;
            tdew  = tdew - 273.15;
            E     = 6.11 .* 10.0 .^ (7.5 .* tdew ./ (237.7 + tdew)); % dew point specific humidity
            Es    = 6.11 .* 10.0 .^ (7.5 .* tsur ./ (237.7 + tsur)); % specific humidity
            hum_era5 = 100.0 .* (E ./ Es);
            hum_era5(hum_era5<0)=0;
            hum_era5(hum_era5>100)=100;

            airdens=air_dens(tsur,hum_era5,msl_era5);
	    qsea=hum_era5.*qsat(tsur,msl_era5)./100;  % specific humidity
	    dqdsst=get_dqdsst(sst_era5,tsur,airdens,wspd,qsea);

            %dats='tsur'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])
            %dats='tdew'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])
            %dats='hum_era5'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])
            %dats='airdens'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])
            %dats='qsea'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])
            %dats='dqdsst'; eval(['data=',dats,';']); figure; hold on; pcolor(lon_era5,lat_era5,data'); title(dats); shading flat; colorbar; %caxis([-100 100])

	    field=dqdsst';

	    %return

          else

            if Rec==StrRec;
	            
	      nt=2;
	      sst = nc_read(InpFile, 'sst',1);    
	      sst(:,:)=-30;
              sst1=sst; sst2=sst;

	      %load rwb.mat
              dats='sst1'; eval(['data=',dats,';']); figure; hold on; pcolor(data); title(dats); shading flat; colorbar; colormap(rwb); %caxis([-100 100])
              %dats='sst2'; eval(['data=',dats,';']); figure; hold on; pcolor(data); title(dats); shading flat; colorbar; colormap(rwb); %caxis([-100 100])
              %return

              field = sst1;

	    else%if Rec==EndRec;

              frc_time = time(round((EndRec-StrRec)/nt)) - ref_time;
              mydate = datestr(epoch+time(round((EndRec-StrRec)/nt)));
              disp(['** Processing: ', Vroms, '  for  ',mydate,' **']);
              field = sst2;
              %break

	    end

	  end % if strcmp(F(n).output,'roms_frc_dqsst_era5_nextsim_');


        %case 'dQdSST'   
	%  nh=2;
	%  nt=2;
        %  nswrad = -nc_read(InpFile, 'rss');
	%  nswrad1=nanmean(nswrad(:,:,StrRec:round((EndRec-StrRec)/nh)),3);
	%  nswrad2=nanmean(nswrad(:,:,EndRec-round((EndRec-StrRec)/nh):end),3);
        %  nonsol = nc_read(InpFile, 'rsnos');    % surface_net_downward_nonsolar_heatflux = longwave+sensible+latent+ice heat fluxes
	%  nonsol1=nanmean(nonsol(:,:,StrRec:round((EndRec-StrRec)/nh)),3);
	%  nonsol2=nanmean(nonsol(:,:,EndRec-round((EndRec-StrRec)/nh):end),3);
	%  sst = nc_read(InpFile, 'sst');    
	%  sst1=nanmean(sst(:,:,StrRec:round((EndRec-StrRec)/nt)),3);
	%  sst2=nanmean(sst(:,:,EndRec-round((EndRec-StrRec)/nt):end),3);

        %  %swrad = nc_read(InpFile, 'ssrd', StrRec);    % downward shortwave 
        %  %nswrad2 = -nc_read(InpFile, 'rss', EndRec);    % downward shortwave 
        %  %nonsol2 = nc_read(InpFile, 'rsnos', EndRec);    % surface_net_downward_nonsolar_heatflux = longwave+sensible+latent+ice heat fluxes

        %  %sst2 = nc_read(InpFile, 'sst', EndRec); 

	%  dQ = ((nswrad1+nonsol1)-(nswrad2+nonsol2));
        %  dSST=sst1-sst2;
        %  dSST(abs(dSST) < 0.01) = NaN;

	%  load rwb.mat
        %  data=nswrad1+nonsol1; figure; hold on; pcolor(data); shading flat; colorbar; caxis([-100 100]); colormap(rwb)
        %  data=nswrad2+nonsol2; figure; hold on; pcolor(data); shading flat; colorbar; caxis([-100 100]); colormap(rwb)

        %  dats='dQ'; eval(['data=',dats,';']); figure; hold on; pcolor(data); title(dats); shading flat; colorbar; caxis([-100 100]); colormap(rwb)

        %  dQdSST = dQ ./ nanmin(dSST(:));

        %  data=sst1; figure; hold on; pcolor(data); shading flat; colorbar; %caxis([-400 400]); colormap(rwb)
        %  data=sst2; figure; hold on; pcolor(data); shading flat; colorbar; %caxis([-400 400]); colormap(rwb)
        %  data=dSST; figure; hold on; pcolor(data); shading flat; colorbar; %caxis([-400 400]); colormap(rwb)
        %  data=dQdSST; figure; hold on; pcolor(data); shading flat; colorbar; caxis([-100 100]); colormap(rwb)
        %  return
        %  %dQdSST(abs(dSST) < 0.01) = NaN;
        %  %dQdSST = -abs(dQdSST);

        %  %data=dQ; figure; hold on; pcolor(data); shading flat; colorbar;
        %  %data=dSST; figure; hold on; pcolor(data); shading flat; colorbar; caxis([-0.01 0.01])

        %  field = dQdSST;

        %  Rec=EndRec-1;
	  

        case 'swrad'  
	  %disp(['you must provide ROMS with both net shortwave and net heat flux, or net shortwave and activate #define BULK_FLUXES to have ROMS compute sensible and latent heat flux from marine boundary layer conditions, and add this to net radiation to get net heat flux.'])
	  %disp(["we're providing the correct variable."])
          nswrad = nc_read(InpFile, 'rss', Rec);    % net shortwave under ice
          field = (nswrad) .* -1;
          %nswrad = nc_read(InpFile, 'ssrd', Rec);    % total shortwave 
          %field = (nswrad) .*1;

        case 'sustr'  
	  % extracting u and v to rotate velocities
          field = nc_read(InpFile, Vecmwf, Rec);
          fieldu = field;
          fieldv = nc_read(InpFile, 'tauy', Rec);

        otherwise

          field = nc_read(InpFile, Vecmwf, Rec);
          field = field.*scale;

      end

      fieldfinal = field;

% If the scale F(n).scale is set to negative, the input ECMWF data is a
% cummulative integral in forecast cycle from hour zero.
 % For steps at 6, 9 and 12 hours we must separate last 3 hours of 
% integration from previous accumulation.
% At 3 hour step don't change anything

      if (F(n).scale < 0),
        step = rem(frc_time,0.5)*24;
        if step == 3
          fieldfinal = field;
        else
          fieldfinal = field - field_previous;  % At other steps subtract
        end                                     % the previous accumulation

        frc_time = frc_time - 1.5/24;	        % Center forcing time on the
                                                % accumulation interval

        field_previous = field;                 % Save this accumulation
                                                % to on the next step
      end

% If appropriate, flip the data so the origin (1,1) corresponds to
% the lower-left corner (LonMin,LatMin) of the extracted region.
% ERA data is written into NetCDF files with the origin at (1,end).
% That is, the origin is the left-upper corner of the extracted grid
% (LonMin,LatMax).  Users need to check and plot the extracted data
% from the ECMWF server.

      if (FlipLat),
        fieldfinal  = fliplr(fieldfinal);
      end

% Computing net longwave radiation using JRA55 upward flux

      if n==8 & net_lwrad==1
        [yj,mj,~,~,~,~]=datevec(time(Rec)+datenum(1900,1,1)); % forcing year and month
        jraname=dir(['/scale_wlg_nobackup/filesets/nobackup/niwa00020/data/JRA55-3-hourly/fcst_phy2m.212_ulwrf.reg_tl319.',num2str(yj),num2str(mj,'%02d'),'*']); % getting jra filename
        timej=ncread([jraname.folder,'/',jraname.name],'initial_time0_hours'); % reading time

        % getting JRA right record
        timej=timej./24+datenum('1800-01-01 00:00');
        time_frc_mat=time(Rec)+datenum(1900,1,1);
        [dif,loc]=nanmin(abs(timej-time_frc_mat));
        uplwrad=ncread([jraname.folder,'/',jraname.name],'ULWRF_GDS4_SFC_ave3h',[1 1 1 loc],[Inf Inf 1 1]);
        
        % computing net longwave radiation 
        fieldfinal=fieldfinal-uplwrad;

      end

% Cutting data.

      if n==1
        ROMS_lon = lon_u; 
        ROMS_lat = lat_u;
      elseif n==2
        ROMS_lon = lon_v; 
        ROMS_lat = lat_v;
      else
        ROMS_lon = lon_mod; 
        ROMS_lat = lat_mod;
      end
      
      %fieldfinal = Fint(ROMS_lon',ROMS_lat');

      % interpolate and rotate u and v from polar steregraphic nextsim to mercator
      if n==1 || n==2
	      
        % Step 1: rotate PS-grid vectors to true geographic (east/north) at source points
        % For EPSG 3031 (South Polar Stereo, central meridian = 0°), convergence angle = longitude
        gamma_south = reshape(lon_aviso(:), size(fieldu));
        u_geo = fieldu .* cosd(gamma_south) - fieldv .* sind(gamma_south);
        v_geo = fieldu .* sind(gamma_south) + fieldv .* cosd(gamma_south);

        % Step 2: interpolate both geographic components to ROMS u and v grids
        Fintu = scatteredInterpolant(lon_aviso(:), lat_aviso(:), u_geo(:),'natural');% , 'linear', 'none');
        Fintv = scatteredInterpolant(lon_aviso(:), lat_aviso(:), v_geo(:),'natural');% , 'linear', 'none');
        u_at_u = Fintu(lon_u', lat_u');  v_at_u = Fintv(lon_u', lat_u');
        u_at_v = Fintu(lon_v', lat_v');  v_at_v = Fintv(lon_v', lat_v');
        u_at_u(isnan(u_at_u)) = 0;  v_at_u(isnan(v_at_u)) = 0;
        u_at_v(isnan(u_at_v)) = 0;  v_at_v(isnan(v_at_v)) = 0;

        % Step 3: grid is geographic (angle=0), so xi/eta = east/north directly
        fieldu = u_at_u;
        fieldv = v_at_v;
        fieldfinal = fieldu;
      
      elseif strcmp(F(n).output,'roms_frc_dqsst_era5_nextsim_') || strcmp(F(n).output,'roms_frc_sst_bsose_');

        Fint = TriScatteredInterp(lon_era5m(:),lat_era5m(:),fieldfinal(:));  
        fieldfinal = Fint(ROMS_lon',ROMS_lat');
        fieldfinal(isnan(fieldfinal))=0;

      else

        %Fint = TriScatteredInterp(lon_aviso(:),lat_aviso(:),fieldfinal(:));  
        Fint = scatteredInterpolant(lon_aviso(:),lat_aviso(:),fieldfinal(:),'natural');  
        fieldfinal = Fint(ROMS_lon',ROMS_lat');
        fieldfinal(isnan(fieldfinal))=0;

      end

      %fieldfinal=flipud(fliplr(fieldfinal));
      %figure; hold on; imagesc(fieldfinal); shading flat; colorbar;


      % making the edges similar to the next inner row/column
      %south edge
      fieldfinal(1,1:end)=fieldfinal(2,1:end);

      % north edge
      fieldfinal(end-2,1:end)=fieldfinal(end-3,1:end);
      fieldfinal(end-1,1:end)=fieldfinal(end-3,1:end);
      fieldfinal(end,1:end)=fieldfinal(end-3,1:end);

      % west edge
      fieldfinal(1:end,1)=fieldfinal(1:end,2);

      % east egde
      fieldfinal(1:end,end-3)=fieldfinal(1:end,end-4);
      fieldfinal(1:end,end-2)=fieldfinal(1:end,end-4);
      fieldfinal(1:end,end-1)=fieldfinal(1:end,end-4);
      fieldfinal(1:end,end)=fieldfinal(1:end,end-4);

      %figure; hold on; imagesc(fieldv); shading flat; colorbar;
      %figure; hold on; imagesc(fieldfinal); shading flat; colorbar;
      %return


% interpolating data if wind

      if n==6 || n==7

        %InpFile='/scale_wlg_nobackup/filesets/nobackup/niwa00020/data/JRA55-DO-15/vas_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_201501010000-201512312100.nc';
        %vas = nc_read(InpFile, 'vas', Rec);
        %vas = vas(ilona:flona,ilata:flata);
        %vas(8:12,4)=vas(8:12,5); vas(6:7,6)=vas(6:7,7);
        %vas(11:12,3) =vas(12,4);  

        %uas=fieldfinal;
        %uas(8:12,4)=uas(8:12,5); uas(6:7,6)=uas(6:7,7);
        %uas(11:12,3) =uas(12,4);  
        %fieldfinal=uas;

        %duas=(uas(2:end,:)-uas(1:end-1,1));
        %dvas=(vas(:,2:end)-vas(:,1:end-1));
        %duas(end+1,:)=duas(end,:);
        %dvas(:,end+1)=dvas(:,end);

        %wn=dvas-duas;

        %bath_lr=griddata(lon_bathm,lat_bathm,bath,lonm,latm);

        %% fixing pixels
        %load rwb
        %figure; hold on; imagesc(wn'); colorbar; colormap(rwb); caxis([-7 7])
        %contour(bath_lr,[0 0],'w','linewidth',2)
        %quiver(1:length(lon),1:length(lat),uas',vas','w')
        %figure; hold on; pcolor(lon,lat,wn'); colorbar; colormap(rwb); caxis([-7 7])
        %contour(lon_bathm,lat_bathm,bath,[0 0],'w','linewidth',2)
        %quiver(lon,lat,uas',vas','w')

        %% interpolation trys
        %%fieldfinal=fieldfinal';
        %%F = TriScatteredInterp(lonm(:),latm(:),fieldfinal(:));
        %%fsca = F(lon_bathm,lat_bathm);
        %%fint=interp2(lonm,latm,fieldfinal,lon_bathm,lat_bathm);
        %%fieldfinal=fint;

      end


% Write out data.
     if n==1 || n==2
        status = nc_write(OutFile, Troms, frc_time, MyRec(n));
        status = nc_write(OutFile, Vroms, fieldu, MyRec(n));

        status = nc_write(OutFileV, Troms, frc_time, MyRec(n));
        status = nc_write(OutFileV,'svstr', fieldv, MyRec(n));
       
      else
        status = nc_write(OutFile, Troms, frc_time, MyRec(n));
        status = nc_write(OutFile, Vroms, fieldfinal, MyRec(n));
      end
      disp(strcat(['On file:' , OutFile, ', varible: ',Vroms]));

      %break
    end


  end %  for month=StrMonth:EndMonth 
  % loop over months

%  Advance year counter.  Recall all input files are split in annual
%  files.

    year = year + 1;

  end %  while (year <= EndYear)

end % for n = doFields,




romsf='/oscar/data/deeps/private/chorvat/santanarc/n/southern/roms_sim/26km_netD2mQCorrEra5/output/roms_his.nc';
lon_roms=ncread(romsf,'lon_rho');
sh_roms=ncread(romsf,'shflux',[1 1 1],[Inf Inf 1]);

try
lon_forc=ncread(OutFile,'lon_rho');
end
try 
lon_forc=ncread(OutFile,'lon_u');
end
try
lon_forc=ncread(OutFile,'lon_v');
end
sh_forc=ncread(OutFile,Vroms,[1 1 1],[Inf Inf 1]);
sh_forc(sh_forc==0)=nan;


figure
subplot(2,2,1); hold on
pcolor(lon_roms); shading flat
colorbar;

subplot(2,2,2); hold on
pcolor(sh_roms); shading flat
colorbar;

subplot(2,2,3); hold on
pcolor(lon_forc); shading flat
colorbar;

subplot(2,2,4); hold on
pcolor(sh_forc); shading flat
colorbar;

disp("figure compare different days. just looking at file structure")
