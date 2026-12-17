# ============================================================
# kNNDM spatial split diagnostics for b
# Shows plots in RStudio + saves images, RDS files, and train/test outputs
# Includes random vs kNNDM distance density comparison
# ============================================================

setwd("/path/to/spatial_validation/")

library(CAST)
library(sf)
library(terra)
library(ggplot2)
library(dplyr)
library(FNN)

set.seed(1234)


# Execution time


start_time <- Sys.time()
cat("Start time:", format(start_time), "\n")


# 1. Load data


dat <- st_read("balanced_points_reg_b_with_predictors.gpkg")
area <- rast("koppen_b.tif")

out_dir <- "knndm_outputs"
dir.create(out_dir, showWarnings = FALSE)


# 2. Use balanced data

dat_balanced <- dat

saveRDS(dat_balanced, file.path(out_dir, "dat_balanced.RDS"))

dat_wetland <- dat_balanced %>% filter(label == 1)
dat_nonwetland <- dat_balanced %>% filter(label == 0)

saveRDS(dat_wetland, file.path(out_dir, "wetland.RDS"))
saveRDS(dat_nonwetland, file.path(out_dir, "nonwetland.RDS"))


# 3. Helper functions


show_save <- function(p, filename, width = 10, height = 6) {
  print(p)
  ggsave(
    filename = filename,
    plot = p,
    width = width,
    height = height,
    dpi = 300
  )
}

get_coords <- function(x) {
  st_coordinates(st_geometry(x))
}

get_indices <- function(x) {
  as.integer(unlist(x))
}


# 4. Main function


run_knndm_diagnostics <- function(dat_class, area, class_name, out_prefix, seed_knndm = 1234) {
  
  message("Running: ", class_name)
  

  # A. Run kNNDM

  
  set.seed(seed_knndm)
  
  split_obj <- knndm(
    tpoints = dat_class,
    modeldomain = area,
    test_prop = 0.5,
    samplesize = 500,
    clustering = "kmeans"
  )
  
  saveRDS(
    split_obj,
    file.path(out_dir, paste0(out_prefix, "_knndm_split.RDS"))
  )
  
  print(split_obj)
  print(table(split_obj$clusters))
  

  # B. Extract and save kNNDM train/test

  
  train_idx <- get_indices(split_obj$indx_train)
  test_idx  <- get_indices(split_obj$indx_test)
  
  dat_train <- dat_class[train_idx, ]
  dat_test  <- dat_class[test_idx, ]
  
  dat_train$split <- "train"
  dat_test$split  <- "test"
  
  saveRDS(dat_train, file.path(out_dir, paste0(out_prefix, "_train.RDS")))
  saveRDS(dat_test,  file.path(out_dir, paste0(out_prefix, "_test.RDS")))
  
  st_write(
    dat_train,
    file.path(out_dir, paste0(out_prefix, "_train.gpkg")),
    delete_dsn = TRUE
  )
  
  st_write(
    dat_test,
    file.path(out_dir, paste0(out_prefix, "_test.gpkg")),
    delete_dsn = TRUE
  )
  

  # C. Original data map

  
  p_original <- ggplot(dat_class) +
    geom_sf(size = 0.35, color = "grey30") +
    labs(
      title = paste0(class_name, ": Original data"),
      subtitle = "Input points before train-test splitting"
    ) +
    theme_bw()
  
  show_save(
    p_original,
    file.path(out_dir, paste0("01_", out_prefix, "_original_data.png"))
  )
  

  # D. Random 50/50 split map

  
  set.seed(seed_knndm)
  
  dat_random <- dat_class %>%
    mutate(
      random_split = sample(
        c("train", "test"),
        size = n(),
        replace = TRUE,
        prob = c(0.5, 0.5)
      )
    )
  
  saveRDS(
    dat_random,
    file.path(out_dir, paste0(out_prefix, "_random_split.RDS"))
  )
  
  p_random <- ggplot(dat_random) +
    geom_sf(aes(color = random_split), size = 0.35) +
    labs(
      title = paste0(class_name, ": Random split"),
      subtitle = "Random 50/50 train-test split",
      color = "Split"
    ) +
    theme_bw()
  
  show_save(
    p_random,
    file.path(out_dir, paste0("02_", out_prefix, "_random_split_map.png"))
  )
  

  # E. kNNDM clusters/folds map

  dat_knndm <- dat_class
  dat_knndm$knndm_fold <- as.factor(split_obj$clusters)
  
  p_knndm <- ggplot(dat_knndm) +
    geom_sf(aes(color = knndm_fold), size = 0.35) +
    labs(
      title = paste0(class_name, ": kNNDM spatial folds"),
      subtitle = "Spatial folds created by kNNDM",
      color = "kNNDM fold"
    ) +
    theme_bw()
  
  show_save(
    p_knndm,
    file.path(out_dir, paste0("03_", out_prefix, "_knndm_folds_map.png"))
  )
  

  # F. kNNDM density plot

  
  p_density <- plot(split_obj, type = "simple", stat = "density") +
    scale_x_log10(labels = round) +
    ggtitle(paste0(class_name, ": kNNDM distance density"))
  
  show_save(
    p_density,
    file.path(out_dir, paste0("04_", out_prefix, "_knndm_density.png")),
    width = 10,
    height = 6
  )
  

  # G. kNNDM three-distance function plot

  
  p_distance <- plot(split_obj, type = "simple") +
    ggtitle(paste0(class_name, ": kNNDM distance functions"))
  
  show_save(
    p_distance,
    file.path(out_dir, paste0("05_", out_prefix, "_knndm_distance_functions.png")),
    width = 10,
    height = 6
  )
  

  # H. Random vs kNNDM test-to-train distance density

  
  random_train <- dat_random %>% filter(random_split == "train")
  random_test  <- dat_random %>% filter(random_split == "test")
  
  random_dist <- FNN::get.knnx(
    data = get_coords(random_train),
    query = get_coords(random_test),
    k = 1
  )$nn.dist[, 1]
  
  knndm_dist <- FNN::get.knnx(
    data = get_coords(dat_train),
    query = get_coords(dat_test),
    k = 1
  )$nn.dist[, 1]
  
  dist_compare <- data.frame(
    distance = c(random_dist, knndm_dist),
    split_type = c(
      rep("Random split", length(random_dist)),
      rep("kNNDM split", length(knndm_dist))
    )
  )
  
  saveRDS(
    dist_compare,
    file.path(out_dir, paste0(out_prefix, "_random_vs_knndm_distances.RDS"))
  )
  
  p_compare_density <- ggplot(dist_compare, aes(x = distance, fill = split_type)) +
    geom_density(alpha = 0.45) +
    scale_x_log10(labels = round) +
    labs(
      title = paste0(class_name, ": Random vs kNNDM distance density"),
      subtitle = "Nearest training-point distance for test points",
      x = "Nearest training-point distance (log scale)",
      y = "Density",
      fill = "Split type"
    ) +
    theme_bw()
  
  show_save(
    p_compare_density,
    file.path(out_dir, paste0("06_", out_prefix, "_random_vs_knndm_density.png")),
    width = 10,
    height = 6
  )
  
  message("Finished: ", class_name)
  
  return(
    list(
      split_obj = split_obj,
      train = dat_train,
      test = dat_test
    )
  )
}


# 5. Run wetland and non-wetland


wetland_result <- run_knndm_diagnostics(
  dat_class = dat_wetland,
  area = area,
  class_name = "Wetland points",
  out_prefix = "wetland",
  seed_knndm = 1234
)

nonwetland_result <- run_knndm_diagnostics(
  dat_class = dat_nonwetland,
  area = area,
  class_name = "Non-wetland points",
  out_prefix = "nonwetland",
  seed_knndm = 1234
)

wetland_split <- wetland_result$split_obj
nonwetland_split <- nonwetland_result$split_obj

wetland_train <- wetland_result$train
wetland_test  <- wetland_result$test

nonwetland_train <- nonwetland_result$train
nonwetland_test  <- nonwetland_result$test


# 6. Final summary


cat("Saved wetland train:", nrow(wetland_train), "\n")
cat("Saved wetland test:", nrow(wetland_test), "\n")
cat("Saved non-wetland train:", nrow(nonwetland_train), "\n")
cat("Saved non-wetland test:", nrow(nonwetland_test), "\n")

cat("\nWetland train/test labels:\n")
print(table(wetland_train$label))
print(table(wetland_test$label))

cat("\nNon-wetland train/test labels:\n")
print(table(nonwetland_train$label))
print(table(nonwetland_test$label))

message("Done. All plots and class-specific train/test files saved in: ", out_dir)



# Execution time
end_time <- Sys.time()
execution_time <- end_time - start_time

cat("End time:      ", format(end_time), "\n")
cat("Elapsed time:  ", execution_time, "\n")
