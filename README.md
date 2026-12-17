# Code supplement to "Mapping environmental suitability for in-stream wetland placement across Europe using regional machine learning"

This repository contains the code developed for mapping environmental suitability for in-stream wetland placement across Europe. The modelling framework combines geospatial data, regional Random Forest models, spatial validation and expert knowledge to support wetland planning at the continental scale.

The modelling workflow is implemented separately for five aggregated Köppen–Geiger climate regions: arid (B), temperate with dry summers (Cs), temperate without a dry season (Cf), cold (D) and polar (E).

## Repository structure

| Directory | Description |
|---|---|
| `data/` | Input dataset documentation and data references. |
| `sampling/` | Balanced sampling of wetland and non-wetland points and extraction of environmental predictors, including neighbourhood statistics. |
| `spatial_validation/` | Spatial train–test splitting and cross-validation using kNNDM. |
| `model_rf/` | Random Forest training, hyperparameter optimisation, recursive feature elimination and model performance evaluation. |
| `spatial_prediction/` | Tile-based spatial prediction and raster mosaicking to generate continuous suitability maps. |
| `threshold_selection/` | Regional threshold selection by maximising the F1-score and generation of binary suitability maps. |

## Modelling workflow

The scripts follow the following sequence:

1. Balanced sampling and environmental predictor extraction (`sampling/`).
2. Spatial train–test splitting and cross-validation (`spatial_validation/`).
3. Random Forest training, hyperparameter optimisation and feature selection (`model_rf/`).
4. Spatial prediction and raster mosaicking (`spatial_prediction/`).
5. Regional threshold selection and binary suitability mapping (`threshold_selection/`).

## Usage

The workflows are implemented in Python, R and shell scripts. Computationally intensive tasks were performed using high-performance computing (HPC) facilities with SLURM.

Input and output paths, Google Cloud Storage access settings, software environments and HPC configurations must be adapted to the local computing environment. Regional scripts also require the corresponding climate region masks and model-specific configurations.

## Data supplement

The final spatial outputs are published separately on Zenodo:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25309664.svg)](https://doi.org/10.5281/zenodo.25309664)

The data supplement includes:

- Five regional continuous suitability maps.
- A merged European suitability map.
- In-stream wetland candidate area polygons.

The suitability maps represent relative environmental suitability rather than probabilities of wetland occurrence. The candidate areas provide a first-pass screening for subsequent site-specific feasibility assessments.

## Repository status

This repository is currently under development. Additional workflows, climate region masks and computational environment documentation will be added before the final release.

## Licence

The code is released under the MIT licence (see `LICENSE`).
