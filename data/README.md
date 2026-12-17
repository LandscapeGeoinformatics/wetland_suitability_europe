# Data – European wetland suitability modelling

This directory documents the spatial datasets used to model environmental suitability for in-stream wetland placement across Europe. Due to their large volume, the input spatial datasets are not included in this GitHub repository.

## Input datasets

| Dataset | Description | Source |
|---|---|---|
| European Wetland Map (EWM) | Existing wetlands and peatlands | European Wetland Map |
| CORINE Land Cover 2018 | Non-wetland reference areas and land-cover analysis | Copernicus Land Monitoring Service |
| Hydrography90m | Stream network, Strahler stream order and flow accumulation | Hydrography90m |
| MERIT DEM | Elevation and derived topographic variables | MERIT DEM |
| Soil data | Soil organic carbon, clay and sand content | CUP4SOIL |
| WorldClim v2.1 | Bioclimatic variables | WorldClim |
| European flood hazard maps | Flood depth | Joint Research Centre (JRC) |
| Köppen–Geiger climate classification | Delineation of climate regions | Köppen–Geiger |
| CCM2 v2.1 | Catchment boundaries | Joint Research Centre (JRC) |

## Environmental predictors

The environmental predictors comprise four groups:

- **Topographic:** elevation, slope and topographic wetness index (TWI).
- **Hydrological:** flow accumulation and flood depth.
- **Soil:** soil organic carbon, clay and sand content.
- **Climate:** temperature and precipitation variables.

Additional neighbourhood statistics (mean and standard deviation) were calculated using a 3 × 3 pixel window for elevation, slope, flow accumulation and TWI.

## Spatial specifications

| Parameter | Specification |
|---|---|
| Coordinate reference system | ETRS89-LAEA Europe (EPSG:3035) |
| Spatial resolution | 90 m |
| Raster format | GeoTIFF |
| Vector format | GeoPackage |
| Raster tile dimensions | 10,000 × 10,000 pixels |

## Climate regions

The modelling workflow was implemented separately for five aggregated Köppen–Geiger climate regions:

- Arid (B)
- Temperate with dry summers (Cs)
- Temperate without a dry season (Cf)
- Cold (D)
- Polar (E)

## Derived data

The final spatial outputs are publicly available through Zenodo:

**Data supplement to “Mapping environmental suitability for in-stream wetland placement across Europe using regional machine learning”**

https://doi.org/10.5281/zenodo.25309664

The dataset includes:

- Five regional continuous suitability maps.
- A merged European suitability map.
- In-stream wetland candidate area polygons.

The suitability maps represent relative environmental suitability rather than probabilities of wetland occurrence. The candidate areas are intended for first-pass screening and subsequent site-specific feasibility assessments.

## Notes

- Input datasets must be obtained separately from their original providers, subject to their respective access conditions and licences.
- File paths and computing environment settings must be adapted before executing the scripts.
- The original modelling workflow used high-performance computing (HPC) facilities and cloud-based spatial data storage.

