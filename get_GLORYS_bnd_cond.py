#import copernicusmarine
#import sys
#
#copernicusmarine.subset(
#  dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
#  variables=["thetao", "so", "uo", "vo", "zos"],
#  minimum_longitude=-180,
#  maximum_longitude=179.9166717529297,
#  minimum_latitude=-80,
#  maximum_latitude=-30,
#  start_datetime="2013-01-01T00:00:00",
#  end_datetime="2013-01-01T00:00:00",
#  minimum_depth=0.49402499198913574,
#  maximum_depth=5727.9169921875,
#  coordinates_selection_method="strict-inside",
#  netcdf_compression_level=1,
#  disable_progress_bar=False,
#  output_directory = "3D-southern-ocean"
#)


import copernicusmarine
from datetime import datetime, timedelta
import time

# -----------------------------
# Start total timer
# -----------------------------
t0 = time.time()


# Define date range
start_date = datetime(2013, 1, 1)
end_date   = datetime(2013, 1, 1)

current_date = start_date

while current_date <= end_date:
    date_str = current_date.strftime("%Y-%m-%d")

    print(f"Downloading data for {date_str}")

    copernicusmarine.subset(
        dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
        variables=["thetao", "so", "uo", "vo", "zos"],
        minimum_longitude=-180,
        maximum_longitude=179.9166717529297,
        minimum_latitude=-80,
        maximum_latitude=-20,
        start_datetime="2013-01-01T00:00:00",
        end_datetime="2014-01-01T00:00:00",
        #start_datetime=f"{date_str}T00:00:00",
        #end_datetime=f"{date_str}T00:00:00",
        minimum_depth=0.49402499198913574,
        maximum_depth=5727.9169921875,
        coordinates_selection_method="strict-inside",
        netcdf_compression_level=1,
        disable_progress_bar=False,
        output_directory="3D-southern-ocean"
    )

    current_date += timedelta(days=1)



# -----------------------------
# End total timer
# -----------------------------
t1 = time.time()
elapsed = t1 - t0

hours   = int(elapsed // 3600)
minutes = int((elapsed % 3600) // 60)
seconds = elapsed % 60

print("\n==============================")
print("Download completed")
print(f"Total runtime: {hours:02d}:{minutes:02d}:{seconds:05.2f} (hh:mm:ss)")
print("==============================")


