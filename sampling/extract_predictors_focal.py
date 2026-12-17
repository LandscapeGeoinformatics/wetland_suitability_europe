#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import os
import numpy as np
import geopandas as gpd
import rasterio
import gcsfs
from shapely.geometry import box
from scipy.ndimage import uniform_filter
from rasterio.transform import rowcol

start = time.time()

# 1) Paths
points_path = "/path/to/balanced_points_reg_b.gpkg"
output_path = "/path/to/balanced_points_reg_b_with_predictors.gpkg"
bucket_base = "your_bucket/europe"

# 2) Predictor folders
predictors = {
    "clay": "cup4soil/clay_mean",
    "sand": "cup4soil/sand_mean",
    "soc": "cup4soil/soc_mean",
    "flow_acc": "hydrography90m/flow_acc",
    "flood_rp10": "jrc_flood_hazard/RP10_depth",
    "elevation": "merit/elv",
    "slope": "merit/slope",
    "twi": "merit/twi",
    "bio12": "worldclim/bio12_ann_prec",
    "bio15": "worldclim/bio15_prec_seas",
    "bio17": "worldclim/bio17_prec_dry_q",
    "bio18": "worldclim/bio18_prec_warm_q",
    "bio1": "worldclim/bio1_ann_temp",
    "bio5": "worldclim/bio5_tmax_warm",
    "bio6": "worldclim/bio6_tmin_cold"
}

# Variables for 3x3 neighborhood statistics
focal_predictors = {
    "flow_acc": "hydrography90m/flow_acc",
    "elevation": "merit/elv",
    "slope": "merit/slope",
    "twi": "merit/twi"
}

FOCAL_SIZE = 3  # can be changed later to 5 for 5x5

# 3) Read points
gdf = gpd.read_file(points_path, layer="balanced_points")
print("CRS points:", gdf.crs)
gdf = gdf.reset_index(drop=True)

xs = gdf.geometry.x.to_numpy()
ys = gdf.geometry.y.to_numpy()

# Spatial index
sindex = gdf.sindex

# GCS filesystem
fs = gcsfs.GCSFileSystem(token=os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", None))

# Helper: normal extraction of central pixel value
def extract_values_from_tiles(folder_path: str) -> np.ndarray:
    tile_paths = fs.glob(f"{bucket_base}/{folder_path}/*.tif")
    if not tile_paths:
        raise RuntimeError(f"No tiles found in gs://{bucket_base}/{folder_path}")

    out = np.full(len(gdf), np.nan, dtype="float32")

    for tile in tile_paths:
        tile_vsi = "/vsigs/" + tile

        with rasterio.open(tile_vsi) as src:
            b = src.bounds

            cand = list(sindex.intersection((b.left, b.bottom, b.right, b.top)))
            if not cand:
                continue

            tile_poly = box(b.left, b.bottom, b.right, b.top)
            cand = [i for i in cand if tile_poly.contains(gdf.geometry.iloc[i])]
            if not cand:
                continue

            coords = list(zip(xs[cand], ys[cand]))
            sampled = np.array([v[0] for v in src.sample(coords)], dtype="float32")

            nd = src.nodata
            if nd is not None:
                sampled = np.where(sampled == nd, np.nan, sampled)

            out[cand] = sampled

    return out


# Helper: compute focal mean and std from full tile
def focal_mean_std_ignore_nan(arr: np.ndarray, size: int = 3):
    """
    Compute focal mean and std ignoring NaN values.
    Returns mean_arr, std_arr.
    """
    valid = np.isfinite(arr).astype("float32")
    arr_zero = np.where(np.isfinite(arr), arr, 0).astype("float32")

    kernel_n = float(size * size)

    # Sum in moving window
    sum_arr = uniform_filter(arr_zero, size=size, mode="constant", cval=0.0) * kernel_n

    # Count valid cells in moving window
    count_arr = uniform_filter(valid, size=size, mode="constant", cval=0.0) * kernel_n

    # Mean
    mean_arr = np.full(arr.shape, np.nan, dtype="float32")
    valid_mask = count_arr > 0
    mean_arr[valid_mask] = sum_arr[valid_mask] / count_arr[valid_mask]

    # Sum of squares
    sumsq_arr = uniform_filter(arr_zero**2, size=size, mode="constant", cval=0.0) * kernel_n

    # Variance
    var_arr = np.full(arr.shape, np.nan, dtype="float32")
    var_arr[valid_mask] = (sumsq_arr[valid_mask] / count_arr[valid_mask]) - (mean_arr[valid_mask] ** 2)
    var_arr[var_arr < 0] = 0  # numerical safety

    # Standard deviation
    std_arr = np.full(arr.shape, np.nan, dtype="float32")
    std_arr[valid_mask] = np.sqrt(var_arr[valid_mask])

    return mean_arr, std_arr


# Helper: extract focal mean/std for candidate points from tiles
def extract_focal_stats_from_tiles(folder_path: str, size: int = 3):
    tile_paths = fs.glob(f"{bucket_base}/{folder_path}/*.tif")
    if not tile_paths:
        raise RuntimeError(f"No tiles found in gs://{bucket_base}/{folder_path}")

    out_mean = np.full(len(gdf), np.nan, dtype="float32")
    out_std = np.full(len(gdf), np.nan, dtype="float32")

    for tile in tile_paths:
        tile_vsi = "/vsigs/" + tile

        with rasterio.open(tile_vsi) as src:
            b = src.bounds

            cand = list(sindex.intersection((b.left, b.bottom, b.right, b.top)))
            if not cand:
                continue

            tile_poly = box(b.left, b.bottom, b.right, b.top)
            cand = [i for i in cand if tile_poly.contains(gdf.geometry.iloc[i])]
            if not cand:
                continue

            # Read full tile
            arr = src.read(1).astype("float32")

            nd = src.nodata
            if nd is not None:
                arr = np.where(arr == nd, np.nan, arr)

            # Compute focal rasters
            mean_arr, std_arr = focal_mean_std_ignore_nan(arr, size=size)

            # Convert point coordinates to row/col
            rows, cols = rowcol(src.transform, xs[cand], ys[cand])
            rows = np.asarray(rows)
            cols = np.asarray(cols)

            # Safety check
            valid_idx = (
                (rows >= 0) & (rows < src.height) &
                (cols >= 0) & (cols < src.width)
            )

            cand_valid = np.asarray(cand)[valid_idx]
            rows_valid = rows[valid_idx]
            cols_valid = cols[valid_idx]

            out_mean[cand_valid] = mean_arr[rows_valid, cols_valid]
            out_std[cand_valid] = std_arr[rows_valid, cols_valid]

    return out_mean, out_std


# 4) Extract original pixel values
for var_name, folder in predictors.items():
    t0 = time.time()
    print(f"Processing central pixel: {var_name} ...")
    gdf[var_name] = extract_values_from_tiles(folder)
    print(f"  done in {(time.time()-t0)/60:.2f} min")


# 5) Extract focal stats (3x3 mean and std)
for var_name, folder in focal_predictors.items():
    t0 = time.time()
    print(f"Processing focal {FOCAL_SIZE}x{FOCAL_SIZE} stats: {var_name} ...")
    mean_vals, std_vals = extract_focal_stats_from_tiles(folder, size=FOCAL_SIZE)

    gdf[f"{var_name}_mean{FOCAL_SIZE}"] = mean_vals
    gdf[f"{var_name}_sd{FOCAL_SIZE}"] = std_vals

    print(f"  done in {(time.time()-t0)/60:.2f} min")

# 6) Save output 
gdf.to_file(output_path, layer="balanced_points_with_predictors", driver="GPKG") 
print("Saved:", output_path)

end = time.time()
print(f"\nTotal runtime: {(end-start)/60:.2f} minutes")