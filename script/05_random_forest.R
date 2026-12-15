
############################################################
# PROJECT: Bank Marketing Classification
# MODEL 3: RANDOM FOREST
#
# 1. Fit a Random Forest classification model.
# 2. Tune the mtry parameter.
# 3. Evaluate classification performance.
# 4. Investigate variable importance.
############################################################


if (!requireNamespace("randomForest", quietly = TRUE)) {
  install.packages("randomForest")
}

library(randomForest)




train_data <- readRDS("results/train_data.rds")
test_data  <- readRDS("results/test_data.rds")

#ensure target variable has consistent factor level

train_data$y <- factor(train_data$y, levels = c("no", "yes"))
test_data$y  <- factor(test_data$y, levels = c("no", "yes"))

# Check dataset dimensions and class distributions

cat("TRAINING DATA DIMENSIONS:\n")
print(dim(train_data))

cat("\nTESTING DATA DIMENSIONS:\n")
print(dim(test_data))

cat("\nTRAINING CLASS DISTRIBUTION:\n")
print(table(train_data$y))

cat("\nTESTING CLASS DISTRIBUTION:\n")
print(table(test_data$y))



set.seed(123)

# Calculate the number of predictor variables
number_predictors <- ncol(train_data) - 1

# Create a selection of mtry values to investigate
mtry_values <- unique(
  pmax(
    1,
    pmin(
      number_predictors,
      c(
        2,
        floor(sqrt(number_predictors)),
        floor(number_predictors / 3),
        floor(number_predictors / 2),
        number_predictors
      )
    )
  )
)

mtry_values <- sort(mtry_values)

cat("\nMTRY VALUES TO TEST:\n")
print(mtry_values)

#Store the OOB error associated with each mtry value
tuning_results <- data.frame(
  mtry = mtry_values,
  OOB_Error = NA_real_
)

# a separate Random Forest for each mtry value
for (i in seq_along(mtry_values)) {
  
  set.seed(123)
  
  tuning_model <- randomForest(
    y ~ .,
    data = train_data,
    ntree = 300,
    mtry = mtry_values[i],
    importance = FALSE,
    classwt = c(no = 1, yes = 3)
  )
  
  # Record the finalerror
  
  tuning_results$OOB_Error[i] <-
    tuning_model$err.rate[300, "OOB"]
  
  cat(
    "\nmtry =", mtry_values[i],
    "| OOB Error =",
    round(tuning_results$OOB_Error[i], 4),
    "\n"
  )
}

#display the tuning results

cat("\nRANDOM FOREST TUNING RESULTS:\n")
print(tuning_results)

#mtry value with the lowest OOB error

best_mtry <- tuning_results$mtry[
  which.min(tuning_results$OOB_Error)
]

cat("\nBEST MTRY VALUE:", best_mtry, "\n")




set.seed(123)

rf_model <- randomForest(
  y ~ .,
  data = train_data,
  ntree = 500,
  mtry = best_mtry,
  importance = TRUE,
  classwt = c(no = 1, yes = 3)
)

# Display the fitted model
cat("\nFINAL RANDOM FOREST MODEL:\n")
print(rf_model)


rf_probabilities <- predict(
  rf_model,
  newdata = test_data,
  type = "prob"
)

#extract the probability of subscribing
rf_probability_yes <- rf_probabilities[, "yes"]

# Use a classification threshold of 0.5.
#
#probability of 0.5 or higher predicts subscription

rf_predicted_class <- ifelse(
  rf_probability_yes >= 0.5,
  "yes",
  "no"
)

rf_predicted_class <- factor(
  rf_predicted_class,
  levels = c("no", "yes")
)

#display a sample of predictions
cat("\nFIRST 10 RANDOM FOREST PREDICTIONS:\n")

print(
  data.frame(
    Actual = head(test_data$y, 10),
    Predicted = head(rf_predicted_class, 10),
    Probability_Yes = round(
      head(rf_probability_yes, 10), 4
    )
  )
)
#compare actual and predicted classifications

rf_confusion_matrix <- table(
  Actual = test_data$y,
  Predicted = rf_predicted_class
)

cat("\nRANDOM FOREST CONFUSION MATRIX:\n")
print(rf_confusion_matrix)

#extract the four confusion matrix values
TN <- rf_confusion_matrix["no", "no"]
FP <- rf_confusion_matrix["no", "yes"]
FN <- rf_confusion_matrix["yes", "no"]
TP <- rf_confusion_matrix["yes", "yes"]

#accuracy
accuracy <- (TP + TN) / (TP + TN + FP + FN)

#precision
precision <- ifelse(
  TP + FP == 0,
  0,
  TP / (TP + FP)
)



recall <- ifelse(
  TP + FN == 0,
  0,
  TP / (TP + FN)
)

# 
specificity <- ifelse(
  TN + FP == 0,
  0,
  TN / (TN + FP)
)

#f1 score
f1_score <- ifelse(
  precision + recall == 0,
  0,
  2 * (precision * recall) /
    (precision + recall)
)



actual_numeric <- ifelse(test_data$y == "yes", 1, 0)

number_positive <- sum(actual_numeric == 1)
number_negative <- sum(actual_numeric == 0)

probability_ranks <- rank(rf_probability_yes)

roc_auc <- (
  sum(probability_ranks[actual_numeric == 1]) -
    number_positive * (number_positive + 1) / 2
) / (number_positive * number_negative)



rf_metrics <- data.frame(
  Model = "Random Forest",
  Accuracy = accuracy,
  Precision = precision,
  Recall = recall,
  Specificity = specificity,
  F1_Score = f1_score,
  ROC_AUC = roc_auc
)

cat("\nRANDOM FOREST PERFORMANCE:\n")
print(rf_metrics)



rf_importance <- randomForest::importance(rf_model)

#create a table of the two importance measures
importance_results <- data.frame(
  Variable = rownames(rf_importance),
  MeanDecreaseAccuracy =
    rf_importance[, "MeanDecreaseAccuracy"],
  MeanDecreaseGini =
    rf_importance[, "MeanDecreaseGini"]
)

# Sort variables by mean decrease accuracy
importance_results <- importance_results[
  order(
    importance_results$MeanDecreaseAccuracy,
    decreasing = TRUE
  ),
]

cat("\nVARIABLE IMPORTANCE:\n")
print(importance_results)
#15 most important predictors.
cat("\nTOP 15 IMPORTANT VARIABLES:\n")
print(head(importance_results, 15))



top_variables <- head(importance_results, 15)

if (!dir.exists("results/plots")) {
  dir.create("results/plots", recursive = TRUE)
}
png(
  "results/plots/random_forest_variable_importance.png",
  width = 1200,
  height = 900,
  res = 120
)

par(mar = c(5, 12, 4, 2))

barplot(
  rev(top_variables$MeanDecreaseAccuracy),
  names.arg = rev(top_variables$Variable),
  horiz = TRUE,
  las = 1,
  main = "Random Forest: Variable Importance",
  xlab = "Mean Decrease in Accuracy"
)

dev.off()



saveRDS(
  rf_model,
  "results/random_forest_model.rds"
)

#save the selected tuning results
write.csv(
  tuning_results,
  "results/random_forest_tuning.csv",
  row.names = FALSE
)
#save the evaluation metrics
write.csv(
  rf_metrics,
  "results/random_forest_metrics.csv",
  row.names = FALSE
)

#save the confusion matrix
write.csv(
  as.data.frame.matrix(rf_confusion_matrix),
  "results/random_forest_confusion_matrix.csv"
)

#save variable importance results
write.csv(
  importance_results,
  "results/random_forest_variable_importance.csv",
  row.names = FALSE
)

rf_prediction_results <- data.frame(
  Actual = test_data$y,
  Predicted = rf_predicted_class,
  Probability_Yes = rf_probability_yes
)

write.csv(
  rf_prediction_results,
  "results/random_forest_predictions.csv",
  row.names = FALSE
)


cat("\nRANDOM FOREST ANALYSIS COMPLETED SUCCESSFULLY.\n")

cat("\nSelected mtry:", best_mtry, "\n")

cat("\nFiles saved:\n")
cat("- random_forest_model.rds\n")
cat("- random_forest_tuning.csv\n")
cat("- random_forest_metrics.csv\n")
cat("- random_forest_confusion_matrix.csv\n")
cat("- random_forest_variable_importance.csv\n")
cat("- random_forest_predictions.csv\n")
cat("- plots/random_forest_variable_importance.png\n")


