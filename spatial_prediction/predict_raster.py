#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Tile-based Random Forest prediction for the arid region (B)
# Includes 3x3 neighbourhood statistics computed on the fly
import os
import re
import time
import numpy as np
import rasterio
import gcsfs
from joblib import load
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter

# User config
region_name = "reg_b"
workdir = "/path/to/spatial_prediction/"
model_dir = "/path/to/model_rf/"
model_path = os.path.join(model_dir, "rf_model_reg_b.joblib")
koppen_path = "/path/to/data/koppen_geiger_masks/koppen_b.tif"


out_dir = os.path.join(workdir, "pred_tiles_reg_b")
os.makedirs(out_dir, exist_ok=True)

out_nodata = -9999.0
FOCAL_SIZE = 3

# IMPORTANT: order must match training exactly
features = ['soc', 'flood_rp10', 'elevation', 'bio5', 'bio6', 
            'flow_acc_mean3', 'elevation_mean3', 'elevation_sd3', 'slope_mean3', 'twi_mean3']

# Only base predictors that physically exist as raster tiles
predictors = {
    "clay": "cup4soil/clay_mean",
    "sand": "cup4soil/sand_mean",
    "soc": "cup4soil/soc_mean",
    "flow_acc": "hydrography90m/flow_acc",
    "flood_rp10": "jrc_flood_hazard/RP10_depth",
    "elevation": "merit/elv",
    "slope": "merit/slope",
    "twi": "merit/twi",
    "bio1": "worldclim/bio1_ann_temp",
    "bio12": "worldclim/bio12_ann_prec",
    "bio15": "worldclim/bio15_prec_seas",
    "bio17": "worldclim/bio17_prec_dry_q",
    "bio18": "worldclim/bio18_prec_warm_q",
    "bio5": "worldclim/bio5_tmax_warm",
    "bio6": "worldclim/bio6_tmin_cold"
}

base_features = [
    "clay","sand", "soc", "flow_acc", "flood_rp10",
    "elevation", "slope", "twi", "bio1","bio12", "bio15", "bio17","bio18","bio5","bio6"
]


bucket_base = "your_bucket/europe"

# CPUs for RF predict
cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))

# Helpers
_tile_re = re.compile(r"_(\d+)\.tif$", re.IGNORECASE)

def tile_id_from_name(path: str) -> str:
    name = os.path.basename(path)
    m = _tile_re.search(name)
    if not m:
        raise RuntimeError(f"Could not parse tile id from: {name}")
    return m.group(1)

def list_tiles(fs, folder: str):
    paths = fs.glob(f"{bucket_base}/{folder}/*.tif")
    if not paths:
        raise RuntimeError(f"No tiles found in gs://{bucket_base}/{folder}")
    return sorted(paths)

def find_matching_tile(fs, folder: str, tile_id: str) -> str:
    hits = fs.glob(f"{bucket_base}/{folder}/*_{tile_id}.tif")
    if len(hits) == 0:
        raise RuntimeError(f"Missing tile id {tile_id} in folder gs://{bucket_base}/{folder}")
    if len(hits) > 1:
        hits = sorted(hits, key=len)
    return hits[0]

def is_rotated(transform) -> bool:
    return (abs(transform.b) > 1e-12) or (abs(transform.d) > 1e-12)

def focal_mean_std_ignore_nan(arr: np.ndarray, size: int = 3):
    """
    Compute focal mean and std ignoring NaN values.
    Returns mean_arr, std_arr.
    """
    valid = np.isfinite(arr).astype("float32")
    arr_zero = np.where(np.isfinite(arr), arr, 0).astype("float32")

    kernel_n = float(size * size)

    sum_arr = uniform_filter(arr_zero, size=size, mode="constant", cval=0.0) * kernel_n
    count_arr = uniform_filter(valid, size=size, mode="constant", cval=0.0) * kernel_n

    mean_arr = np.full(arr.shape, np.nan, dtype="float32")
    valid_mask = count_arr > 0
    mean_arr[valid_mask] = sum_arr[valid_mask] / count_arr[valid_mask]

    sumsq_arr = uniform_filter(arr_zero**2, size=size, mode="constant", cval=0.0) * kernel_n

    var_arr = np.full(arr.shape, np.nan, dtype="float32")
    var_arr[valid_mask] = (sumsq_arr[valid_mask] / count_arr[valid_mask]) - (mean_arr[valid_mask] ** 2)
    var_arr[var_arr < 0] = 0

    std_arr = np.full(arr.shape, np.nan, dtype="float32")
    std_arr[valid_mask] = np.sqrt(var_arr[valid_mask])

    return mean_arr, std_arr

def write_empty_tile(clay_ds, out_tif, out_nodata):
    profile = clay_ds.profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=out_nodata,
        compress="LZW",
        tiled=True,
        blockxsize=512,
        blockysize=512,
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(np.full((clay_ds.height, clay_ds.width), out_nodata, dtype="float32"), 1)

# Main
def main():
    t0 = time.time()

    print("Loading model:", model_path)
    model = load(model_path)
    if hasattr(model, "n_jobs"):
        model.n_jobs = cpus
    print("Prediction CPUs:", cpus)

    fs = gcsfs.GCSFileSystem(token=os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", None))

    clay_tiles = list_tiles(fs, predictors["clay"])
    print(f"Driver tiles (clay): {len(clay_tiles)}")

    with rasterio.open(koppen_path) as kds:
        if is_rotated(kds.transform):
            raise RuntimeError("Köppen raster seems rotated/skewed. This script assumes north-up grids.")

        for i, clay_path in enumerate(clay_tiles, start=1):
            tile_id = tile_id_from_name(clay_path)
            out_tif = os.path.join(out_dir, f"rf_pred_{region_name}_{tile_id}.tif")####################################################################################################################

            if os.path.exists(out_tif):
                print(f"[{i}/{len(clay_tiles)}] tile {tile_id}: output exists, skipping")
                continue

            clay_vsi = "/vsigs/" + clay_path
            print(f"[{i}/{len(clay_tiles)}] tile {tile_id} ...")

            with rasterio.open(clay_vsi) as clay_ds:
                if is_rotated(clay_ds.transform):
                    raise RuntimeError(f"Tile {tile_id} is rotated/skewed. Not expected.")

                # Warp Köppen to tile grid
                with WarpedVRT(
                    kds,
                    crs=clay_ds.crs,
                    transform=clay_ds.transform,
                    width=clay_ds.width,
                    height=clay_ds.height,
                    resampling=Resampling.nearest,
                ) as kvrt:
                    kop = kvrt.read(1)

                mask = np.isfinite(kop)
                if kds.nodata is not None:
                    mask &= (kop != kds.nodata)
                if not mask.any():
                    write_empty_tile(clay_ds, out_tif, out_nodata)
                    continue

                arrays_dict = {}
                valid = mask.copy()
                
                # Read base predictors
                for f in base_features:
                    p = find_matching_tile(fs, predictors[f], tile_id)
                    p_vsi = "/vsigs/" + p

                    with rasterio.open(p_vsi) as ds:
                        if ds.crs != clay_ds.crs:
                            raise RuntimeError(f"CRS mismatch tile {tile_id} feature {f}")
                        if ds.width != clay_ds.width or ds.height != clay_ds.height:
                            raise RuntimeError(f"Shape mismatch tile {tile_id} feature {f}")
                        if ds.transform != clay_ds.transform:
                            raise RuntimeError(f"Transform mismatch within predictors: tile {tile_id} feature {f}")

                        arr = ds.read(1).astype("float32")
                        nd = ds.nodata

                        if f == "flood_rp10":
                            # Keep flood nodata as 0, as defined in your workflow
                            if nd is not None:
                                arr[arr == nd] = 0
                            valid &= np.isfinite(arr)
                        else:
                            if nd is not None:
                                arr[arr == nd] = np.nan
                            valid &= np.isfinite(arr)

                        arrays_dict[f] = arr

                # Compute focal variables on-the-fly
                flow_acc_mean3, flow_acc_sd3 = focal_mean_std_ignore_nan(arrays_dict["flow_acc"], size=FOCAL_SIZE)
                elevation_mean3, elevation_sd3 = focal_mean_std_ignore_nan(arrays_dict["elevation"], size=FOCAL_SIZE)
                slope_mean3, slope_sd3 = focal_mean_std_ignore_nan(arrays_dict["slope"], size=FOCAL_SIZE)
                twi_mean3, twi_sd3 = focal_mean_std_ignore_nan(arrays_dict["twi"], size=FOCAL_SIZE)

                arrays_dict["flow_acc_mean3"] = flow_acc_mean3
                arrays_dict["flow_acc_sd3"] = flow_acc_sd3
                arrays_dict["elevation_mean3"] = elevation_mean3
                arrays_dict["elevation_sd3"] = elevation_sd3
                arrays_dict["slope_mean3"] = slope_mean3
                arrays_dict["slope_sd3"] = slope_sd3
                arrays_dict["twi_mean3"] = twi_mean3
                arrays_dict["twi_sd3"] = twi_sd3

                valid &= np.isfinite(flow_acc_mean3)
                valid &= np.isfinite(flow_acc_sd3)
                valid &= np.isfinite(elevation_mean3)
                valid &= np.isfinite(elevation_sd3)
                valid &= np.isfinite(slope_mean3)
                valid &= np.isfinite(slope_sd3)
                valid &= np.isfinite(twi_mean3)
                valid &= np.isfinite(twi_sd3)

                if not valid.any():
                    write_empty_tile(clay_ds, out_tif, out_nodata)
                    continue

                
                # Build X in exact training order
                X = np.column_stack([arrays_dict[f][valid].ravel() for f in features])

                # Predict
                yhat = model.predict(X).astype("float32")
                yhat = np.round(yhat, 3)

                out = np.full((clay_ds.height, clay_ds.width), out_nodata, dtype="float32")
                out[valid] = yhat


                # Write output tile
                profile = clay_ds.profile.copy()
                profile.update(
                    driver="GTiff",
                    count=1,
                    dtype="float32",
                    nodata=out_nodata,
                    compress="LZW",
                    tiled=True,
                    blockxsize=512,
                    blockysize=512,
                    BIGTIFF="IF_SAFER",
                )

                with rasterio.open(out_tif, "w", **profile) as dst:
                    dst.write(out, 1)

    print("Done. Tiles written to:", out_dir)
    print(f"Total runtime: {(time.time()-t0)/60:.2f} minutes")

if __name__ == "__main__":
    main()