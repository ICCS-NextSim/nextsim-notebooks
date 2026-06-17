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


% Path to downloaded JRA55-do data files.
Dir = fullfile('/scale_wlg_nobackup/filesets/nobackup/niwa00020/data/JRA55-DO-15/');

% current script name
mfilename='write_jrado2roms.m';

% directory to write forcing files
path_frc='/scale_wlg_nobackup/filesets/nobackup/niwa00020/santanarc/work/hikurangi/sim26/frc/time-stamped/small_grd/'; 

% Run year by year
StrDay    = datenum('01-Jan-2017'); 
EndDay    = datenum('31-Dec-2017'); 

% Base date for ROMS forcing files: "days since 2000-01-01 00:00:00".
mybasedate = datenum(1990,1,1,0,0,0); % epoch

% Various parameters.

spherical = true;                       % Spherical switch

% No need to flip. JRA comes as it should be written 
FlipLat   = false;                       % Flip data in ERA NetCDF files
                                        % (see below information)

nctype    = 'nc_float';                 % Input data is in single precision
Unlimited = true;                       % time dimension is umlimited in
                                        % output files

% Set field element in structure F to process.
doFields = [5 6 7 9 13 14 15 16]; % process atm fields below
%doFields = [5 9 13]; % process atm fields below
doFields = [6 7]; % winds only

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

F( 1).Vname  = {'sustr', 'ewss'};
F( 1).Tname  = {'sms_time', 'time'};
F( 1).input  = 'ecmwf_era_flux_';
F( 1).output = 'gom_sms_era.nc';
F( 1).scale  = -1.0/(3*3600.0);

F( 2).Vname  = {'svstr', 'nsss'};
F( 2).Tname  = {'sms_time', 'time'};
F( 2).input  = 'ecmwf_era_flux_';
F( 2).output = 'gom_sms_era.nc';
F( 2).scale  = -1.0/(3*3600.0);

F( 3).Vname  = {'shflux', 'null'};
F( 3).Tname  = {'shf_time', 'time'};
F( 3).input  = 'ecmwf_era_heat_';
F( 3).output = 'gom_shflux_era.nc';
F( 3).scale  = -1.0/(3*3600.0);

F( 4).Vname  = {'swflux', 'null'};
F( 4).Tname  = {'swf_time', 'time'};
F( 4).input  = 'ecmwf_era_flux_';
F( 4).output = 'gom_swflux_era.nc';
F( 4).scale  = -100.0/(3*3600.0)*(24*3600.0);

F( 5).Vname  = {'swrad', 'rsds'};
F( 5).Tname  = {'srf_time',  'time'};
F( 5).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
if corr_swrad==1
  F( 5).scale  = 1.2;
  F( 5).output = 'roms_frc_swrad_1.2corr_jra55do_cut_';
else
  F( 5).output = 'roms_frc_swrad_jra55do_';
  F( 5).scale  = 1.0;
end
%F( 5).scale  = -1.0/(3*3600.0);

F( 6).Vname  = {'Uwind', 'uas'};
F( 6).Tname  = {'wind_time', 'time'};
F( 6).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
F( 6).output = 'roms_frc_wind_jra55do_cut_';
F( 6).scale  = 1.0;

F( 7).Vname  = {'Vwind', 'vas'};
F( 7).Tname  = {'wind_time', 'time'};
F( 7).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
F( 7).output = 'roms_frc_wind_jra55do_cut_';
F( 7).scale  = 1.0;

if net_lwrad==0
  F( 8).Vname  = {'lwrad', 'rlds'};
  F( 8).Tname  = {'lrf_time',  'time'};
  F( 8).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
  F( 8).output = 'roms_frc_lwrad_corr_jra55do_';
  %F( 8).scale  = -1.0/(3*3600.0);
  F( 8).scale  = 1.0;
  if corr_lwrad==1
    F( 8).scale  = 0.6;
  end
else
  F( 8).Vname  = {'lwrad', 'rlds'};
  F( 8).Tname  = {'lrf_time',  'time'};
  F( 8).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
  F( 8).output = 'roms_frc_netlwrad_jra55do_';
  %F( 8).scale  = -1.0/(3*3600.0);
  F( 8).scale  = 1.0;
end

F( 9).Vname  = {'lwrad_down', 'rlds'};
F( 9).Tname  = {'lrf_time',  'time'};
F( 9).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
if corr_lwrad==1
  F( 9).scale  = 1.4;
  F( 9).output = 'roms_frc_lwrad_down_1.4corr_jra55do_cut_';
else
  F( 9).output = 'roms_frc_lwrad_down_jra55do_';
  %F( 9).scale  = -1.0/(3*3600.0);
  F( 9).scale  = 1.0;
end

F(10).Vname  = {'latent', 'slhf'};
F(10).Tname  = {'lhf_time',  'time'};
F(10).input  = 'ecmwf_era_heat_';
F(10).output = 'gom_latent_era.nc';
F(10).scale  = -1.0/(3*3600.0);

F(11).Vname  = {'sensible', 'sshf'};
F(11).Tname  = {'sen_time',  'time'};
F(11).input  = 'ecmwf_era_heat_';
F(11).output = 'gom_sensible_era.nc';
F(11).scale  = -1.0/(3*3600.0);

F(12).Vname  = {'cloud', 'tcc'};
F(12).Tname  = {'cloud_time',  'time'};
F(12).input  = 'ecmwf_era_atms_';
F(12).output = 'gom_cloud_era.nc';
F(12).scale  = 1.0;

F(13).Vname  = {'rain', 'prra'};
F(13).Tname  = {'rain_time',  'time'};
F(13).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
if corr_swrad==1
  F(13).scale  = 1.4;
  F(13).output = 'roms_frc_rain_1.4corr_jra55do_cut_';
  %F(13).scale  = -1000.0/(3*3600.0);
else
  F(13).output = 'roms_frc_rain_jra55do_';
  %F(13).scale  = -1000.0/(3*3600.0);
  F(13).scale  = 1.0;
end

F(14).Vname  = {'Pair', 'psl'};
F(14).Tname  = {'pair_time',  'time'};
F(14).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
F(14).output = 'roms_frc_pair_jra55do_cut_';
F(14).scale  = 0.01; % fine   

F(15).Vname  = {'Tair', 'tas'};
F(15).Tname  = {'tair_time',  'time'};
F(15).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';
F(15).output = 'roms_frc_temp_jra55do_cut_';
F(15).scale  = 1.0;

F(16).Vname  = {'Qair', 'huss'};        
F(16).Tname  = {'qair_time',  'time'};  
F(16).input  = '_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_';       
F(16).output = 'roms_frc_humid_jra55do_cut_perc_';
F(16).scale  = 1.0;

F(17).Vname  = {'PAR', 'par'};
F(17).Tname  = {'srf_time',  'time'};
F(17).input  = 'ecmwf_era_temp_';
F(17).output = 'gom_PAR_era.nc';
F(17).scale  = -1.0/(3*3600.0);


%FRCNAME == ../../frc/time-stamped/small_grd/roms_frc_sst_oisst_2015.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_sst_oisst_2016.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_sst_oisst_2017.nc \
%
%           ../../frc/time-stamped/small_grd/roms_frc_wind_jra55do_cut_2015.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_wind_jra55do_cut_2016.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_wind_jra55do_cut_2017.nc \
%
%           ../../frc/time-stamped/small_grd/roms_frc_lwrad_down_jra55do_2015.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_lwrad_down_jra55do_2016.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_lwrad_down_jra55do_2017.nc \
%
%
%           ../../frc/time-stamped/small_grd/roms_frc_humid_jra55do_cut_perc_2015.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_humid_jra55do_cut_perc_2016.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_humid_jra55do_cut_perc_2017.nc \
%
%           ../../frc/time-stamped/small_grd/roms_frc_temp_jra55do_cut_2015.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_temp_jra55do_cut_2016.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_temp_jra55do_cut_2017.nc \
%
%           ../../frc/time-stamped/small_grd/roms_frc_rain_jra55do_2015.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_rain_jra55do_2016.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_rain_jra55do_2017.nc \
%
%           ../../frc/time-stamped/small_grd/roms_frc_pair_jra55do_cut_2015.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_pair_jra55do_cut_2016.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_pair_jra55do_cut_2017.nc \
%
%           ../../frc/time-stamped/small_grd/roms_frc_swrad_jra55do_2015.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_swrad_jra55do_2016.nc |
%           ../../frc/time-stamped/small_grd/roms_frc_swrad_jra55do_2017.nc


%--------------------------------------------------------------------------
% ROMS
v_spam=8;
path_mod='/scale_wlg_nobackup/filesets/nobackup/niwa00020/santanarc/work/hikurangi/sim26/';
% grd
sufix='small_grid/run_nov_2017/roms_his_0001.nc'; %grd/
filegrd=[path_mod,sufix];% ,'roms_grd_small.nc']; %'nz_roms_grid.nc'];
grd=roms_get_grid(filegrd,filegrd); % from a history file
lon_mod=grd.lon_rho;
lat_mod=grd.lat_rho;

% pretty map area
loni=min(lon_mod(:)); % 172.66151247703385;
lonf=max(lon_mod(:)); %179.64135846748047;
lati=min(lat_mod(:)); %-38;%.87989849066502;
latf=max(lat_mod(:)); %-32.946064136149765;

%AVISO
aviso_file=[Dir,'rsds_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_201701010130-201712312230.nc'];
aviso_nc=aviso_file;
lon_aviso=double(ncread(aviso_nc,'lon'));
lat_aviso=double(ncread(aviso_nc,'lat'));
[difs ilona]=nanmin(abs(lon_aviso-loni));
[difs flona]=nanmin(abs(lon_aviso-lonf));
[difs ilata]=nanmin(abs(lat_aviso-lati));
[difs flata]=nanmin(abs(lat_aviso-latf));

ilona=ilona-1; flona=flona+1;
ilata=ilata-1; flata=flata+1;

% Bathymetry used from wind interpolation
path_bath='/scale_wlg_persistent/filesets/project/niwa00020/data/topography/dtm/';
file_bath='nzbath250_2016.nc';
bath_nc=[path_bath,file_bath];
lon_bath=double(ncread(bath_nc,'lon'));
lat_bath=double(ncread(bath_nc,'lat'));
[difs ilonb]=nanmin(abs(lon_bath-loni));
[difs flonb]=nanmin(abs(lon_bath-lonf));
[difs ilatb]=nanmin(abs(lat_bath-lati));
[difs flatb]=nanmin(abs(lat_bath-latf));

ilonb=ilonb-50; flonb=flonb+50;
ilatb=ilatb-50; flatb=flatb+50;

lon_bath=lon_bath(ilonb:flonb);
lat_bath=lat_bath(ilatb:flatb);
%bath=ncread(bath_nc,'height',[ilonb ilatb],[flonb-ilonb+1 flatb-ilatb+1]);
bath=double(ncread(bath_nc,'height'));
bath=bath(ilonb:flonb,ilatb:flatb);
[lon_bathm,lat_bathm]=meshgrid(lon_bath,lat_bath);
lon_bathm=lon_bathm'; lat_bathm=lat_bathm';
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

% Create forcing NetCDF files.
for n = doFields,

  ncname = strcat(path_frc,char(F(n).output),yearstr,'.nc'); % output filename 
  Vname  = char(F(n).Vname{1}); % var roms name: sustr
  Tname  = char(F(n).Tname{1}); % var time roms name: sms_time
 
  if (n == 1),
    create_file = true;
  else
    create_file = ~any(strcmp(OutFiles, ncname));
  end
  OutFiles = [OutFiles, ncname];

  InpFile  = fullfile(Dir,strcat(F(n).Vname{2},char(F(n).input),yearstr,'01010130-',yearstr,'12312230.nc'));
  if exist(InpFile)~=2
    InpFile  = fullfile(Dir,strcat(F(n).Vname{2},char(F(n).input),yearstr,'01010000-',yearstr,'12312100.nc'));
  end
  
  if (create_file),
    disp(blanks(1));
    disp(['** Creating ROMS NetCDF forcing file: ', ncname,' **']);
    disp(blanks(1))
  end
  
  % Output file
  %S.Filename = strcat(path_frc,ncname,yearstr,'.nc');
  %S.Filename = strcat(ncname,yearstr,'.nc');
  S.Filename = ncname;

  lon = nc_read(InpFile, 'lon',                                   ...
                Tindex, ReplaceValue, PreserveType);

  lat = nc_read(InpFile, 'lat',                                    ...
                Tindex, ReplaceValue, PreserveType);

  %if n==6 || n==7
  %  lonjra=lon_bath;
  %  latjra=lat_bath;
  %else
    lonjra=lon(ilona:flona);
    latjra=lat(ilata:flata);
  %end

  lon=lon(ilona:flona);
  lat=lat(ilata:flata);
  [lonm,latm]=meshgrid(lon,lat);


% We want the longitude in the range from -180 to 180 instead of 0 to 360.
% Notice that the latitude is flip so the origin is at southwest corner
% of the extracted grid (LonMin,LatMin)

  ROMS_lon = lonjra; 
  ind = find(ROMS_lon > 180);
  if (~isempty(ind)),
    ROMS_lon(ind) = ROMS_lon(ind) - 360;
  end

  if (FlipLat),
    ROMS_lat = flipud(latjra);
  else
    ROMS_lat = latjra;
  end


  if n==6 || n==7
    Im = length(ROMS_lon);
    Jm = length(ROMS_lat);
  else
    Im = length(ROMS_lon);
    Jm = length(ROMS_lat);
  end

  S.Attributes(1).Name      = 'type';
  S.Attributes(1).Value     = 'FORCING file';

  S.Attributes(2).Name      = 'title';
  S.Attributes(2).Value     = ['JRA55-DO Dataset, ',           ...
                               'Global'];

  S.Attributes(3).Name      = 'history';
  S.Attributes(3).Value     = ['Forcing file created with ',            ...
                               which(mfilename) ' on ' date_stamp];

  S.Dimensions(1).Name      = 'lon';
  S.Dimensions(1).Length    = Im;
  S.Dimensions(1).Unlimited = false;

  S.Dimensions(2).Name      = 'lat';
  S.Dimensions(2).Length    = Jm;
  S.Dimensions(2).Unlimited = false;

  S.Dimensions(3).Name      = Tname;
  S.Dimensions(3).Length    = nc_constant('nc_unlimited');
  S.Dimensions(3).Unlimited = true;

  S.Variables(1) = roms_metadata('spherical');
  S.Variables(2) = roms_metadata('lon');
  S.Variables(3) = roms_metadata('lat');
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

  %if (strcmp(Vname, 'shflux') ||                                        ...
  %    strcmp(Vname, 'swflux') ||                                        ...
  %    strcmp(Vname, 'sustr')  ||                                        ...
  %    strcmp(Vname, 'svstr')),
    S.Variables(5).Dimensions(1).Name = 'lon';
    S.Variables(5).Dimensions(2).Name = 'lat';
  %end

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

    lon = repmat(ROMS_lon,  [1 Jm]);
    lat = repmat(ROMS_lat', [Im 1]);
  
    status = nc_write(S.Filename, 'spherical', int32(spherical));
    status = nc_write(S.Filename, 'lon',       lon);
    status = nc_write(S.Filename, 'lat',       lat);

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


%--------------------------------------------------------------------------
% Convert forcing data to floating-point and scale to ROMS units.
%--------------------------------------------------------------------------

% This particular data set has a time coordinate in days starting
% on 1-Jan-1900.

epoch = datenum('01-Jan-1900');

% Set reference time for this application using the specified base date.

ref_time = (mybasedate - epoch);

StrYear  = str2num(datestr(StrDay, 'yyyy'));
EndYear  = str2num(datestr(EndDay, 'yyyy'));

MyRec = zeros([1 length(F)]);

disp(blanks(1));


for n = doFields,

  year  = StrYear;

  while (year <= EndYear)

    suffix  = strcat(num2str(year), '.nc');
    %InpFile = fullfile(Dir, strcat(char(F(n).input),suffix));
    InpFile  = fullfile(Dir,strcat(F(n).Vname{2},char(F(n).input),yearstr,'01010130-',yearstr,'12312230.nc'));
    if exist(InpFile)~=2
      InpFile  = fullfile(Dir,strcat(F(n).Vname{2},char(F(n).input),yearstr,'01010000-',yearstr,'12312100.nc'));
    end
    %OutFile = char(F(n).output);
    OutFile = strcat(path_frc,char(F(n).output),yearstr,'.nc'); % output filename
    Troms   = char(F(n).Tname{1});
    Tecmwf  = char(F(n).Tname{2});
    Vroms   = char(F(n).Vname{1});
    Vecmwf  = char(F(n).Vname{2});
    scale   = abs(F(n).scale);

% Determine time records to process.

    time = nc_read(InpFile, Tecmwf);
    %time = time ./ 24;                              % hours to day

    StrRec = 1;
    EndRec = length(time);


% Read and write forcing fields. The forcing field are scaled to ROMS
% units.

    for Rec=StrRec:EndRec,

      MyRec(n) = MyRec(n) + 1;

      mydate = datestr(epoch+time(Rec));

      disp(['** Processing: ', Vroms, '  for  ',mydate,' **']);  

      frc_time = time(Rec) - ref_time;

      switch Vroms
        case 'Tair'
          field = nc_read(InpFile, Vecmwf, Rec);
          field = field - 273.15;                   % Kelvin to Celsius
        case 'Qair'     
          %tsur  = nc_read(InpFile, 'v2t', Rec);     % 2m temperature
          %tdew  = nc_read(InpFile, 'v2d', Rec);     % 2m dewpoint
          %tsur  = tsur - 273.15;
          %tdew  = tdew - 273.15;
          %E     = 6.11 .* 10.0 .^ (7.5 .* tdew ./ (237.7 + tdew));
          %Es    = 6.11 .* 10.0 .^ (7.5 .* tsur ./ (237.7 + tsur));
          %field = 100.0 .* (E ./ Es);

          % converting specific humidity (kg/kg) to relative humidity (%)
          %field = nc_read(InpFile, Vecmwf, Rec);
          %field = field.* 1000;

          % converting specific humidity (kg/kg) to relative humidity (%)
          % R
          %es =  6.112 .* exp((17.67 .* temp)/(temp + 243.5))
          %e = qair .* press ./ (0.378 .* qair + 0.622)
          %rh = 100.*(e ./ es)
          % matlab
          % e = (q .* P)./(c + (1 - c).*q);
          % es = calculate_saturation_vapor_pressure_liquid(T, method_es);
          % RH = 100 .* e./es;
          % Pressure in Pa
          Pair_file = fullfile(Dir,strcat(F(14).Vname{2},char(F(14).input),yearstr,'01010000-',yearstr,'12312100.nc'));
          Pair = nc_read(Pair_file, char(F(14).Vname{2}), Rec);
          % Temp in K
          Tair_file = fullfile(Dir,strcat(F(15).Vname{2},char(F(15).input),yearstr,'01010000-',yearstr,'12312100.nc'));
          Tair = nc_read(Tair_file, char(F(15).Vname{2}), Rec);
          % specific humidity (kg/kg)
          spec_humid = nc_read(InpFile, Vecmwf, Rec);

          field=convert_humidity(Pair,Tair,spec_humid,'specific humidity','relative humidity');
          field(field<0)=0;
          field(field>100)=100;

        case 'swflux'     
          evap  = nc_read(InpFile, 'e' , Rec);      % evaporation
          prec  = nc_read(InpFile, 'tp', Rec);      % precipitation
          field = (evap - prec) .* scale;          
        case 'shflux'   
          sensbl = nc_read(InpFile, 'sshf' , Rec);  % sensible
          latent = nc_read(InpFile, 'slhf', Rec);   % latent
          nlwrad = nc_read(InpFile, 'str', Rec);    % net longwave
          nswrad = nc_read(InpFile, 'ssr', Rec);    % net shortwave
          field = (sensbl+latent+nlwrad+nswrad) .* scale;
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

      fieldfinal=fieldfinal(ilona:flona,ilata:flata);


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

      status = nc_write(OutFile, Troms, frc_time, MyRec(n));
      status = nc_write(OutFile, Vroms, fieldfinal, MyRec(n));
    end



%  Advance year counter.  Recall all input files are split in annual
%  files.

    year = year + 1;

  end
end
