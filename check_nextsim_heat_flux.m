clear
close all

path='/oscar/data/deeps/private/chorvat/santanarc/n/southern/runs/26km_bbm4roms_20130106/output/';
%path='/oscar/data/deeps/private/chorvat/santanarc/n/southern/runs/26km_bbmGlorys_20130106/output/';
file=[path,'Moorings_2018m01.nc'];

t=1;

time=squeeze(ncread(file,'time',[t],[1])); time=time+datenum(1900,1,1); % 

disp(["date: ",datestr(time)])

rsnos=squeeze(ncread(file,'rsnos',[1 1 t],[Inf Inf 1])); % surface_net_downward_nonsolar_heatflux
hfs  =squeeze(ncread(file,'hfs'  ,[1 1 t],[Inf Inf 1])); % surface_upward_heat_flux_in_air
hfsl =squeeze(ncread(file,'hfsl' ,[1 1 t],[Inf Inf 1])); % surface_upward_latent_heat_flux
hfss =squeeze(ncread(file,'hfss' ,[1 1 t],[Inf Inf 1])); % surface_upward_sensible_heat_flux
rls  =squeeze(ncread(file,'rls'  ,[1 1 t],[Inf Inf 1])); % surface_net_upward_longwave_flux
rss  =squeeze(ncread(file,'rss'  ,[1 1 t],[Inf Inf 1])); % surface_net_upward_shortwave_flux 
ssrd =squeeze(ncread(file,'ssrd' ,[1 1 t],[Inf Inf 1])); % surface_downwelling_shortwave_flux_in_air 

% testing
%rsons = hfsl + rls + hfss;

nonsol = hfsl + rls + hfss;

%data1=-rss+rsnos;
data1=ssrd;
%data2=-rss;
data2=rsnos;
%data2=ssrd-(rls+hfss+hfsl);
%netflux=-(rss+rls+hfss+hfsl);

dif=data1-data2;

nansum(dif(:))


%figure; hold on;
%pcolor(nonsol); 
%shading flat
%colorbar
%title('hfsl + rls + hfss')

figure; hold on;
imagesc(data1)
shading flat
colorbar
title('data1')
caxis([-800 1000])
colormap(jet)
%netflux=-(rss+rls+hfss+hfsl);

figure; hold on;
imagesc(data2)
shading flat
colorbar
title('data2')
caxis([-800 1000])
colormap(jet)

figure; hold on;
imagesc(data1-data2)
shading flat
colorbar
title('data1 - data2')
caxis([-800 1000])
colormap(jet)


