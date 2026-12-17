#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import rasterio

############## Paths
input_raster = "/path/to/spatial_prediction/rf_pred_reg_cf.tif"
threshold_json = "/path/to/threshold_selection/best_threshold_f1.json"
output_dir = os.path.dirname(input_raster)

###############  Read threshold
with open(threshold_json, "r") as f:
    threshold_info = json.load(f)
    
threshold = float(threshold_info["best_threshold"])

############### Output path
in_name = os.path.splitext(os.path.basename(input_raster))[0]
thr_txt = f"{threshold:.3f}".replace(".", "p")

output_raster = os.path.join(
    output_dir,
    f"{in_name}_binary_f1_thr{thr_txt}.tif"
)
output_nodata = 255

############### Process raster
with rasterio.open(input_raster) as src:
    profile = src.profile.copy()
    nodata_in = src.nodata

    arr = src.read(1).astype("float32")

    if nodata_in is None:
        valid = np.isfinite(arr)
    else:
        valid = np.isfinite(arr) & (arr != nodata_in)

    binary = np.full(arr.shape, output_nodata, dtype=np.uint8)
    binary[valid] = (arr[valid] >= threshold).astype(np.uint8)

    profile.update(
        dtype=rasterio.uint8,
        nodata=output_nodata,
        count=1,
        compress="LZW",
        tiled=True,
        predictor=2
    )

    with rasterio.open(output_raster, "w", **profile) as dst:
        dst.write(binary, 1)

print("Binary raster created")
print(f"Input raster: {input_raster}")
print(f"Threshold JSON: {threshold_json}")
print(f"Threshold used: {threshold:.6f}")
print(f"Output raster: {output_raster}")