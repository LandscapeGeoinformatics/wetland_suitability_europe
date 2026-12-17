from __future__ import annotations
import argparse
import random
from pathlib import Path

import numpy as np
import rasterio
import geopandas as gpd
from shapely.geometry import Point

# Reservoir sampling 
class ReservoirSampler:
    def __init__(self, k: int, seed: int = 42):
        self.k = int(k)
        self.n_seen = 0
        self.samples: list[tuple[float, float]] = []
        self.rng = random.Random(seed)

    def consider(self, x: float, y: float) -> None:
        self.n_seen += 1
        if len(self.samples) < self.k:
            self.samples.append((x, y))
            return
        j = self.rng.randint(1, self.n_seen)
        if j <= self.k:
            self.samples[j - 1] = (x, y)


# Helpers
def assert_aligned(ref, other, name: str):
    if ref.crs != other.crs:
        raise RuntimeError(f"CRS mismatch with {name}")
    if ref.transform != other.transform:
        raise RuntimeError(f"Transform mismatch with {name}")
    if (ref.width, ref.height) != (other.width, other.height):
        raise RuntimeError(f"Shape mismatch with {name}")


def sample_points(raster_ds, koppen_ds, koppen_class, n_points, seed, nodata):
    sampler = ReservoirSampler(n_points, seed=seed)

    for _, window in raster_ds.block_windows(1):
        data = raster_ds.read(1, window=window)

        valid = data != nodata
        if not valid.any():
            continue

        koppen_block = koppen_ds.read(1, window=window)

        eligible = valid & (data > 0) & (koppen_block != nodata)
        if not eligible.any():
            continue

        rows, cols = np.where(eligible)
        xs, ys = rasterio.transform.xy(raster_ds.window_transform(window), rows, cols, offset="center")

        for x, y in zip(xs, ys):
            sampler.consider(float(x), float(y))

    return sampler.samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wetlands", required=True)
    parser.add_argument("--nonwetlands", required=True)
    parser.add_argument("--koppen", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--koppen-class", type=int, default=8)
    parser.add_argument("--nodata", type=int, default=255)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_gpkg = outdir / "balanced_points_reg_b.gpkg"

    with rasterio.open(args.wetlands) as wds, \
         rasterio.open(args.nonwetlands) as nds, \
         rasterio.open(args.koppen) as kds:

        assert_aligned(wds, nds, "nonwetlands")
        assert_aligned(wds, kds, "koppen")

        print("Sampling wetlands...")
        wet_pts = sample_points(wds, kds, args.koppen_class, args.n, args.seed, args.nodata)

        print("Sampling non-wetlands...")
        non_pts = sample_points(nds, kds, args.koppen_class, args.n, args.seed + 1, args.nodata)

        n_final = min(len(wet_pts), len(non_pts))
        wet_pts = wet_pts[:n_final]
        non_pts = non_pts[:n_final]

        wetlands_gdf = gpd.GeoDataFrame(
            {"label": [1] * len(wet_pts)},
            geometry=[Point(x, y) for x, y in wet_pts],
            crs=wds.crs,
        )

        nonwetlands_gdf = gpd.GeoDataFrame(
            {"label": [0] * len(non_pts)},
            geometry=[Point(x, y) for x, y in non_pts],
            crs=wds.crs,
        )

        balanced_gdf = gpd.GeoDataFrame(
            {"label": [1] * len(wet_pts) + [0] * len(non_pts)},
            geometry=[Point(x, y) for x, y in (wet_pts + non_pts)],
            crs=wds.crs,
        )

        wetlands_gdf.to_file(out_gpkg, layer="wetlands_pts", driver="GPKG")
        nonwetlands_gdf.to_file(out_gpkg, layer="nonwetlands_pts", driver="GPKG")
        balanced_gdf.to_file(out_gpkg, layer="balanced_points", driver="GPKG")

        print("Saved:", out_gpkg)

if __name__ == "__main__":
    main()