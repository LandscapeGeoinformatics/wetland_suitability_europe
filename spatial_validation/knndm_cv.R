# ============================================================
# kNNDM spatial cross-validation diagnostics for b
# Reads train/test from previous kNNDM split
# Runs kNNDM CV only on training data
# Saves plots, CV RDS, train with folds, and final test set
# ============================================================


setwd("/path/to/spatial_validation/")

library(CAST)
library(sf)
library(terra)
library(ggplot2)
library(dplyr)
library(FNN)

set.seed(1234)

start_time <- Sys.time()


# 1. Paths

area <- rast("koppen_b.tif")

input_dir <- "knndm_outputs"
out_dir <- "knndm_outputs_cv"

dir.create(out_dir, showWarnings = FALSE)


# 2. Read train/test data from previous split

wetland_train <- st_read(file.path(input_dir, "wetland_train.gpkg"),quiet = TRUE)
nonwetland_train <- st_read(file.path(input_dir, "nonwetland_train.gpkg"),quiet = TRUE)

wetland_test <- st_read(file.path(input_dir, "wetland_test.gpkg"),quiet = TRUE)
nonwetland_test <- st_read(file.path(input_dir, "nonwetland_test.gpkg"),quiet = TRUE)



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

assign_cv_folds <- function(dat, cv_obj) {
  dat$fold <- NA_integer_
  
  for (i in seq_along(cv_obj$indx_test)) {
    dat$fold[cv_obj$indx_test[[i]]] <- i
  }
  
  dat$fold <- as.factor(dat$fold)
  return(dat)
}

make_random_folds <- function(dat, k, seed = 1234) {
  set.seed(seed)
  dat$random_fold <- sample(rep(1:k, length.out = nrow(dat)))
  dat$random_fold <- as.factor(dat$random_fold)
  return(dat)
}

fold_distances <- function(dat, fold_col) {
  
  folds <- sort(unique(dat[[fold_col]]))
  all_dist <- c()
  
  for (f in folds) {
    
    test_fold <- dat %>% filter(.data[[fold_col]] == f)
    train_fold <- dat %>% filter(.data[[fold_col]] != f)
    
    dist_f <- FNN::get.knnx(
      data = get_coords(train_fold),
      query = get_coords(test_fold),
      k = 1
    )$nn.dist[, 1]
    
    all_dist <- c(all_dist, dist_f)
  }
  
  return(all_dist)
}


# 4. Main function


run_knndm_cv <- function(train_data, area, class_name, out_prefix, seed_knndm = 1234) {
  
  message("Running kNNDM CV for: ", class_name)
  
  cv_start <- Sys.time()
  

  # A. Run kNNDM CV

  
  set.seed(seed_knndm)
  
  cv_obj <- knndm(
    tpoints = train_data,
    modeldomain = area,
    samplesize = 500,
    clustering = "kmeans"
  )
  
  saveRDS(
    cv_obj,
    file.path(out_dir, paste0(out_prefix, "_cv.RDS"))
  )
  
  print(cv_obj)
  print(length(cv_obj$indx_test))
  

  # B. Original training data map

  
  p_original <- ggplot(train_data) +
    geom_sf(size = 0.35, color = "grey30") +
    labs(
      title = paste0(class_name, ": Training data"),
      subtitle = "Input training points before cross-validation"
    ) +
    theme_bw()
  
  show_save(
    p_original,
    file.path(out_dir, paste0("01_", out_prefix, "_training_data.png"))
  )
  

  # C. Random CV folds map

  
  n_folds <- length(cv_obj$indx_test)
  
  train_random <- make_random_folds(
    dat = train_data,
    k = n_folds,
    seed = seed_knndm
  )
  
  p_random <- ggplot(train_random) +
    geom_sf(aes(color = random_fold), size = 0.35) +
    labs(
      title = paste0(class_name, ": Random CV folds"),
      subtitle = paste0("Random ", n_folds, "-fold cross-validation"),
      color = "Random fold"
    ) +
    theme_bw()
  
  show_save(
    p_random,
    file.path(out_dir, paste0("02_", out_prefix, "_random_cv_folds_map.png"))
  )
  

  # D. kNNDM CV folds map

  
  train_cv <- assign_cv_folds(train_data, cv_obj)
  
  p_knndm <- ggplot(train_cv) +
    geom_sf(aes(color = fold), size = 0.35) +
    labs(
      title = paste0(class_name, ": kNNDM CV folds"),
      subtitle = paste0("Spatial ", n_folds, "-fold cross-validation"),
      color = "kNNDM fold"
    ) +
    theme_bw()
  
  show_save(
    p_knndm,
    file.path(out_dir, paste0("03_", out_prefix, "_knndm_cv_folds_map.png"))
  )
  

  # E. kNNDM density plot

  
  p_density <- plot(cv_obj, type = "simple", stat = "density") +
    scale_x_log10(labels = round) +
    ggtitle(paste0(class_name, ": kNNDM CV distance density"))
  
  show_save(
    p_density,
    file.path(out_dir, paste0("04_", out_prefix, "_knndm_cv_density.png")),
    width = 10,
    height = 6
  )
  

  # F. kNNDM three-distance function plot

  
  p_distance <- plot(cv_obj, type = "simple") +
    ggtitle(paste0(class_name, ": kNNDM CV distance functions"))
  
  show_save(
    p_distance,
    file.path(out_dir, paste0("05_", out_prefix, "_knndm_cv_distance_functions.png")),
    width = 10,
    height = 6
  )
  

  # G. Random CV vs kNNDM CV distance density

  
  random_dist <- fold_distances(train_random, "random_fold")
  knndm_dist <- fold_distances(train_cv, "fold")
  
  dist_compare <- data.frame(
    distance = c(random_dist, knndm_dist),
    cv_type = c(
      rep("Random CV", length(random_dist)),
      rep("kNNDM CV", length(knndm_dist))
    )
  )
  
  saveRDS(
    dist_compare,
    file.path(out_dir, paste0(out_prefix, "_random_vs_knndm_cv_distances.RDS"))
  )
  
  p_compare_density <- ggplot(dist_compare, aes(x = distance, fill = cv_type)) +
    geom_density(alpha = 0.45) +
    scale_x_log10(labels = round) +
    labs(
      title = paste0(class_name, ": Random CV vs kNNDM CV distance density"),
      subtitle = "Distance from validation folds to nearest training point",
      x = "Nearest training-point distance (log scale)",
      y = "Density",
      fill = "CV type"
    ) +
    theme_bw()
  
  show_save(
    p_compare_density,
    file.path(out_dir, paste0("06_", out_prefix, "_random_vs_knndm_cv_density.png")),
    width = 10,
    height = 6
  )
  
  cv_end <- Sys.time()
  
  cat("\n-------------------------------------\n")
  cat(class_name, "\n")
  cat("Execution time:", cv_end - cv_start, "\n")
  cat("-------------------------------------\n\n")
  
  return(
    list(
      cv_obj = cv_obj,
      train_cv = train_cv
    )
  )
}


# 5. Run CV for wetland and non-wetland


wetland_cv_result <- run_knndm_cv(
  train_data = wetland_train,
  area = area,
  class_name = "Wetland points",
  out_prefix = "wetland",
  seed_knndm = 1234
)

nonwetland_cv_result <- run_knndm_cv(
  train_data = nonwetland_train,
  area = area,
  class_name = "Non-wetland points",
  out_prefix = "nonwetland",
  seed_knndm = 1234
)

wetland_cv <- wetland_cv_result$cv_obj
nonwetland_cv <- nonwetland_cv_result$cv_obj

wetland_train_cv <- wetland_cv_result$train_cv
nonwetland_train_cv <- nonwetland_cv_result$train_cv


# 6. Merge wetland + non-wetland training data by CV fold


train_knndm_with_folds <- rbind(
  wetland_train_cv,
  nonwetland_train_cv
)

saveRDS(
  train_knndm_with_folds,
  file.path(out_dir, "train_knndm_with_folds.RDS")
)

st_write(
  train_knndm_with_folds,
  file.path(out_dir, "train_knndm_with_folds.gpkg"),
  delete_dsn = TRUE
)

train_csv <- st_drop_geometry(train_knndm_with_folds)

write.csv(
  train_csv,
  file.path(out_dir, "train_knndm_with_folds.csv"),
  row.names = FALSE
)


# 7. Merge wetland + non-wetland test data
# No CV is applied to the external test set


test_knndm <- rbind(
  wetland_test,
  nonwetland_test
)

saveRDS(
  test_knndm,
  file.path(out_dir, "test_knndm.RDS")
)

st_write(
  test_knndm,
  file.path(out_dir, "test_knndm.gpkg"),
  delete_dsn = TRUE
)

test_csv <- st_drop_geometry(test_knndm)

write.csv(
  test_csv,
  file.path(out_dir, "test_knndm.csv"),
  row.names = FALSE
)


# 8. Final summary


cat("\nTrain with folds:", nrow(train_knndm_with_folds), "\n")
cat("Test:", nrow(test_knndm), "\n")

cat("\nTrain labels:\n")
print(table(train_knndm_with_folds$label))

cat("\nTest labels:\n")
print(table(test_knndm$label))

cat("\nCV folds in train:\n")
print(table(train_knndm_with_folds$fold, useNA = "ifany"))

end_time <- Sys.time()


#########time
cat("Start time:   ", format(start_time), "\n")
cat("End time:     ", format(end_time), "\n")
cat("Elapsed time: ", end_time - start_time, "\n")


message("Done. CV outputs saved in: ", out_dir)