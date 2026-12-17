
############################################################
# PROJECT: Bank Marketing Classification
#
# SCRIPT: 07_model_comparison.R
# PURPOSE: Compare the performance of all four models
############################################################

# Load package
library(pROC)
library(PRROC)

# Load saved tests predictions from each model
logistic_predictions <- read.csv(
  "results/logistic_regression_predictions.csv"
)
lda_predictions <- read.csv(
  "results/lda_predictions.csv"
)
rf_predictions <- read.csv(
  "results/random_forest_predictions.csv"
)
nn_predictions <- read.csv(
  "results/neural_network_predictions.csv"
)

names(logistic_predictions)
names(lda_predictions)
names(rf_predictions)
names(nn_predictions)


#extracts the actual outcomes
actual_values <- factor(
  logistic_predictions$Actual,
  levels = c("no", "yes")
)
# Extract predicted probabilities for each model
logistic_prob <- logistic_predictions$Probability_Yes
lda_prob <- lda_predictions$Probability_Yes
rf_prob <- rf_predictions$Probability_Yes
nn_prob <- nn_predictions$Probability


# Calculates ROC curves for all four models
logistic_roc <- roc(
  actual_values,
  logistic_prob,
  levels = c("no", "yes"),
  direction = "<"
)

lda_roc <- roc(
  actual_values,
  lda_prob,
  levels = c("no", "yes"),
  direction = "<"
)
rf_roc <- roc(
  actual_values,
  rf_prob,
  levels = c("no", "yes"),
  direction = "<"
)

nn_roc <- roc(
  actual_values,
  nn_prob,
  levels = c("no", "yes"),
  direction = "<"
)

# SAVE ROC CURVE


png(
  "results/roc_curves.png",
  width = 1200,
  height = 900,
  res = 150
)

plot(
  logistic_roc,
  col = "blue",
  lwd = 2,
  main = "ROC Curves: Model Comparison"
)

plot(
  lda_roc,
  add = TRUE,
  lty = 2,
  col = "red",
  lwd = 2
)

plot(
  rf_roc,
  add = TRUE,
  lty = 3,
  col = "darkgreen",
  lwd = 2
)

plot(
  nn_roc,
  add = TRUE,
  lty = 4,
  col = "purple",
  lwd = 2
)

legend(
  "bottomright",
  legend = c("Logistic Regression", "LDA", "Random Forest", "Neural Network"),
  col = c("blue", "red", "darkgreen", "purple"),
  lty = 1:4,
  lwd = 2
)

dev.off()


positive_logistic <- logistic_prob[actual_values == "yes"]
negative_logistic <- logistic_prob[actual_values == "no"]

positive_lda <- lda_prob[actual_values == "yes"]
negative_lda <- lda_prob[actual_values == "no"]

positive_rf <- rf_prob[actual_values == "yes"]
negative_rf <- rf_prob[actual_values == "no"]

positive_nn <- nn_prob[actual_values == "yes"]
negative_nn <- nn_prob[actual_values == "no"]


# Generatse precision recall curves

logistic_pr <- pr.curve(
  scores.class0 = positive_logistic,
  scores.class1 = negative_logistic,
  curve = TRUE
)

lda_pr <- pr.curve(
  scores.class0 = positive_lda,
  scores.class1 = negative_lda,
  curve = TRUE
)

rf_pr <- pr.curve(
  scores.class0 = positive_rf,
  scores.class1 = negative_rf,
  curve = TRUE
)

nn_pr <- pr.curve(
  scores.class0 = positive_nn,
  scores.class1 = negative_nn,
  curve = TRUE
)



png(
  "results/precision_recall_curves.png",
  width = 1200,
  height = 900,
  res = 150
)

# Logistic Regression curve
plot(
  logistic_pr$curve[, 1],
  logistic_pr$curve[, 2],
  type = "l",
  col = "blue",
  lwd = 2,
  xlim = c(0, 1),
  ylim = c(0, 1),
  xlab = "Recall",
  ylab = "Precision",
  main = "Precision-Recall Curve Comparison"
)

# Add LDA, Random Forest and Neural Network curves
lines(
  lda_pr$curve[, 1],
  lda_pr$curve[, 2],
  lty = 2,
  col = "red",
  lwd = 2
)

lines(
  rf_pr$curve[, 1],
  rf_pr$curve[, 2],
  lty = 3,
  col = "darkgreen",
  lwd = 2
)

lines(
  nn_pr$curve[, 1],
  nn_pr$curve[, 2],
  lty = 4,
  col = "purple",
  lwd = 2
)

legend(
  "topright",
  legend = c(
    "Logistic Regression",
    "LDA",
    "Random Forest",
    "Neural Network"
  ),
  col = c("blue", "red", "darkgreen", "purple"),
  lty = 1:4,
  lwd = 2,
  cex = 0.8
)

dev.off()

model_auc_comparison <- data.frame(
  Model = c(
    "Logistic Regression",
    "LDA",
    "Random Forest",
    "Neural Network"
  ),
  
  ROC_AUC = c(
    as.numeric(auc(logistic_roc)),
    as.numeric(auc(lda_roc)),
    as.numeric(auc(rf_roc)),
    as.numeric(auc(nn_roc))
  ),
  
  PR_AUC = c(
    logistic_pr$auc.integral,
    lda_pr$auc.integral,
    rf_pr$auc.integral,
    nn_pr$auc.integral
  )
)

#display the comparison
cat("\nROC-AUC AND PR-AUC COMPARISON:\n")

print(
  round(model_auc_comparison[, -1], 4)
)

print(model_auc_comparison)

# Save results

write.csv(
  model_auc_comparison,
  "results/model_auc_comparison.csv",
  row.names = FALSE
)

cat("\nMODEL AUC COMPARISON SAVED SUCCESSFULLY.\n")



# Load the original training dataset
train_data <- readRDS("results/train_data.rds")

# sets a random seed to make the split reproducible
set.seed(456)

#split the training observations by target class
no_indices <- which(train_data$y == "no")
yes_indices <- which(train_data$y == "yes")
# 80% of each class for model training
train_no <- sample(
  no_indices,
  size = floor(0.8 * length(no_indices))
)

train_yes <- sample(
  yes_indices,
  size = floor(0.8 * length(yes_indices))
)

# Combine the selected training observations
new_train_indices <- c(train_no, train_yes)

threshold_train <- train_data[
  new_train_indices,
]

threshold_validation <- train_data[
  -new_train_indices,
]

# Check dimensions of both datasets
cat("\nTHRESHOLD TRAINING DATA:\n")
print(dim(threshold_train))

cat("\nTHRESHOLD VALIDATION DATA:\n")
print(dim(threshold_validation))

# Check the target distribution
cat("\nVALIDATION TARGET DISTRIBUTION:\n")
print(table(threshold_validation$y))

cat("\nVALIDATION DATASET CREATED SUCCESSFULLY.\n")



library(MASS)
library(randomForest)

#fits the logistic regression model
threshold_logistic <- glm(
  y ~ .,
  data = threshold_train,
  family = binomial(link = "logit")
)

threshold_logistic_prob <- predict(
  threshold_logistic,
  newdata = threshold_validation,
  type = "response"
)

# Fits the LDA model
threshold_lda <- lda(
  y ~ .,
  data = threshold_train
)

#Generate validation predictions
threshold_lda_predictions <- predict(
  threshold_lda,
  newdata = threshold_validation
)

threshold_lda_prob <- threshold_lda_predictions$posterior[, "yes"]

set.seed(123)

threshold_rf <- randomForest(
  y ~ .,
  data = threshold_train,
  ntree = 500,
  mtry = 16,
  classwt = c(no = 1, yes = 3),
  importance = TRUE
)

# generates validation probabilities
threshold_rf_prob <- predict(
  threshold_rf,
  newdata = threshold_validation,
  type = "prob"
)[, "yes"]

# Check the number of validation predictions

cat("\nRANDOM FOREST VALIDATION CHECK:\n")

cat(
  "Number of predictions:",
  length(threshold_rf_prob),
  "\n"
)

cat(
  "Selected mtry:",
  threshold_rf$mtry,
  "\n"
)

cat(
  "Number of trees:",
  threshold_rf$ntree,
  "\n"
)

# Stop if the model didnt produce the expected number of validation probabilities

if (length(threshold_rf_prob) != nrow(threshold_validation)) {
  stop("Random Forest validation predictions have an incorrect length.")
}


#display the OOB errors for each mtry value
rf_tuning_results <- data.frame(
  mtry = mtry_values,
  OOB_Error = rf_oob_errors
)

cat("\nRANDOM FOREST TUNING RESULTS:\n")
print(rf_tuning_results)

#pick mtry value with the lowest OOB error
best_mtry <- mtry_values[
  which.min(rf_oob_errors)
]

cat("\nBEST MTRY VALUE:", best_mtry, "\n")

# fit the final Random Forest model
set.seed(123)

threshold_rf <- randomForest(
  y ~ .,
  data = threshold_train,
  ntree = 500,
  mtry = best_mtry,
  classwt = c(no = 1, yes = 3),
  importance = TRUE
)

# Generate validation probabilities
threshold_rf_prob <- predict(
  threshold_rf,
  newdata = threshold_validation,
  type = "prob"
)[, "yes"]



# Check all three models produced probabilities
cat("\nVALIDATION PROBABILITY CHECK:\n")

cat(
  "Logistic Regression:",
  length(threshold_logistic_prob), "\n"
)

cat(
  "LDA:",
  length(threshold_lda_prob), "\n"
)

cat(
  "Random Forest:",
  length(threshold_rf_prob), "\n"
)

#PRint the first 6 probabilities from each model
cat("\nFIRST SIX LOGISTIC REGRESSION PROBABILITIES:\n")
print(head(threshold_logistic_prob))

cat("\nFIRST SIX LDA PROBABILITIES:\n")
print(head(threshold_lda_prob))

cat("\nFIRST SIX RANDOM FOREST PROBABILITIES:\n")
print(head(threshold_rf_prob))

cat("\nTHREE MODELS REFITTED SUCCESSFULLY.\n")




library(neuralnet)

#set a reproducible random seed
set.seed(123)
predictor_names <- setdiff(names(threshold_train), "y")
all_predictors <- rbind(
  threshold_train[, predictor_names],
  threshold_validation[, predictor_names]
)
nn_all_matrix <- model.matrix(
  ~ . - 1,
  data = all_predictors
)

nn_train_matrix <- nn_all_matrix[
  1:nrow(threshold_train),
  ,
  drop = FALSE
]

nn_validation_matrix <- nn_all_matrix[
  (nrow(threshold_train) + 1):nrow(nn_all_matrix),
  ,
  drop = FALSE
]

numeric_variables <- predictor_names[
  sapply(threshold_train[, predictor_names], is.numeric)
]

# Calculates means and standard deviations 
nn_means <- colMeans(
  nn_train_matrix[, numeric_variables, drop = FALSE]
)

nn_sds <- apply(
  nn_train_matrix[, numeric_variables, drop = FALSE],
  2,
  sd
)

#standardise the numerical training variabls
nn_train_matrix[, numeric_variables] <- scale(
  nn_train_matrix[, numeric_variables],
  center = nn_means,
  scale = nn_sds
)

nn_validation_matrix[, numeric_variables] <- scale(
  nn_validation_matrix[, numeric_variables],
  center = nn_means,
  scale = nn_sds
)


# Convert matrices into data frames
nn_train_data <- as.data.frame(nn_train_matrix)
nn_validation_data <- as.data.frame(nn_validation_matrix)

names(nn_train_data) <- make.names(
  names(nn_train_data),
  unique = TRUE
)

names(nn_validation_data) <- names(nn_train_data)

# Convert the target into numerical values .No = 0 and Yes = 1.
nn_train_data$y_numeric <- ifelse(
  threshold_train$y == "yes",
  1,
  0
)


# identifing observations belonging to each target class
nn_no_indices <- which(threshold_train$y == "no")
nn_yes_indices <- which(threshold_train$y == "yes")

# Select 7064 nonsubscribers and 936 subscribers
nn_sample_no <- sample(
  nn_no_indices,
  size = 7064
)

nn_sample_yes <- sample(
  nn_yes_indices,
  size = 936
)

# Combine selected observations
nn_sample_indices <- c(
  nn_sample_no,
  nn_sample_yes
)

# Create the 8000 observation training sample
train_nn_sample <- nn_train_data[
  nn_sample_indices,
  ,
  drop = FALSE
]

#Check the sample distribution
cat("\nNEURAL NETWORK TRAINING SAMPLE:\n")
print(table(train_nn_sample$y_numeric))


#creates the neural network formula
nn_predictor_names <- setdiff(
  names(train_nn_sample),
  "y_numeric"
)

nn_formula <- as.formula(
  paste(
    "y_numeric ~",
    paste(nn_predictor_names, collapse = " + ")
  )
)


# reproducible random seed
set.seed(123)

#Train the neural network again
threshold_nn <- neuralnet(
  formula = nn_formula,
  data = train_nn_sample,
  hidden = c(8, 4),
  act.fct = "logistic",
  err.fct = "ce",
  linear.output = FALSE,
  algorithm = "rprop+",
  threshold = 0.2,
  stepmax = 100000,
  lifesign = "minimal"
)

# Check the training results
cat("\nNEURAL NETWORK TRAINING RESULTS:\n")
print(threshold_nn$result.matrix)

# check if weights were generated
cat("\nNUMBER OF WEIGHT SETS:\n")
print(length(threshold_nn$weights))


# Makes it only continue if the model successfully generated weights
if (length(threshold_nn$weights) > 0) {
  
  threshold_nn_predictions <- compute(
    threshold_nn,
    nn_validation_data[, nn_predictor_names, drop = FALSE]
  )
  
  # get predicted probabilities
  threshold_nn_prob <- as.vector(
    threshold_nn_predictions$net.result
  )
  
  cat("\nVALIDATION PREDICTIONS GENERATED:\n")
  print(length(threshold_nn_prob))
  
  cat("\nFIRST SIX VALIDATION PROBABILITIES:\n")
  print(head(threshold_nn_prob))
  
  # Save trained model
  saveRDS(
    threshold_nn,
    "results/threshold_neural_network_model.rds"
  )
  
  cat("\nNEURAL NETWORK TRAINED AND SAVED SUCCESSFULLY.\n")
  
} else {
  
  cat("\nMODEL DID NOT GENERATE WEIGHTS. STOPPING.\n")
  
}

# Stops if the neural network failed to generate predictions
if (!exists("threshold_nn_prob")) {
  stop("Neural network validation predictions were not generated.")
}

#Set thresholds to invetigate
threshold_values <- c(0.2, 0.3, 0.4, 0.5)
# Store the actual validation outcomes
actual_validation <- threshold_validation$y
# Combine the probabilities from all four models
validation_probabilities <- list(
  "Logistic Regression" = threshold_logistic_prob,
  "LDA" = threshold_lda_prob,
  "Random Forest" = threshold_rf_prob,
  "Neural Network" = threshold_nn_prob
)

# An empty data frame to store results
threshold_results <- data.frame()

calculate_threshold_metrics <- function(actual, probability, threshold) {
  
  # Convert probabilities into predicted classes
  predicted <- factor(
    ifelse(probability >= threshold, "yes", "no"),
    levels = c("no", "yes")
  )
  # Calculate confusion matrix values
  TN <- sum(actual == "no" & predicted == "no")
  FP <- sum(actual == "no" & predicted == "yes")
  FN <- sum(actual == "yes" & predicted == "no")
  TP <- sum(actual == "yes" & predicted == "yes")
  # Calculate performance metrics
  accuracy <- (TP + TN) / (TP + TN + FP + FN)
  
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
  
  specificity <- ifelse(
    TN + FP == 0,
    0,
    TN / (TN + FP)
  )
  
  f1 <- ifelse(
    precision + recall == 0,
    0,
    2 * precision * recall / (precision + recall)
  )
  
  return(data.frame(
    Accuracy = accuracy,
    Precision = precision,
    Recall = recall,
    Specificity = specificity,
    F1 = f1
  ))
}


for (model_name in names(validation_probabilities)) {
  
  for (threshold in threshold_values) {
    
    # Calculate metrics for the current model and threshold
    current_metrics <- calculate_threshold_metrics(
      actual_validation,
      validation_probabilities[[model_name]],
      threshold
    )
    
    #Add model name and threshold to the results
    current_results <- data.frame(
      Model = model_name,
      Threshold = threshold,
      current_metrics
    )
    
    #add results to the main data frame
    threshold_results <- rbind(
      threshold_results,
      current_results
    )
  }
}


cat("\nCLASSIFICATION THRESHOLD COMPARISON:\n")

print(
  round(
    threshold_results[, -1],
    4
  )
)

# display the complete results
print(threshold_results)

# Save results
write.csv(
  threshold_results,
  "results/threshold_comparison.csv",
  row.names = FALSE
)

cat("\nTHRESHOLD COMPARISON SAVED SUCCESSFULLY.\n")



best_thresholds <- do.call(
  rbind,
  lapply(
    split(threshold_results, threshold_results$Model),
    function(model_results) {
      
      # Finding row with the highest F1score
      best_row <- model_results[
        which.max(model_results$F1),
      ]
      
      return(best_row)
    }
  )
)

cat("\nBEST THRESHOLD FOR EACH MODEL:\n")

print(best_thresholds)

# Save selected thresholds
write.csv(
  best_thresholds,
  "results/best_thresholds.csv",
  row.names = FALSE
)

cat("\nBEST THRESHOLDS SAVED SUCCESSFULLY.\n")


#loads the original test predictions from all four models
test_logistic <- read.csv(
  "results/logistic_regression_predictions.csv"
)

test_lda <- read.csv(
  "results/lda_predictions.csv"
)

test_rf <- read.csv(
  "results/random_forest_predictions.csv"
)

test_nn <- read.csv(
  "results/neural_network_predictions.csv"
)


# Stores actual outcomes from the original test dataset
actual_test <- factor(
  test_logistic$Actual,
  levels = c("no", "yes")
)

# Checks if all four models have the same test outcomes
stopifnot(
  identical(actual_test, factor(test_lda$Actual, levels = c("no", "yes"))),
  identical(actual_test, factor(test_rf$Actual, levels = c("no", "yes"))),
  identical(actual_test, factor(test_nn$Actual, levels = c("no", "yes")))
)

# Store the predicted probabilities from each 
test_probabilities <- list(
  "Logistic Regression" = test_logistic$Probability_Yes,
  "LDA" = test_lda$Probability_Yes,
  "Random Forest" = test_rf$Probability_Yes,
  "Neural Network" = test_nn$Probability
)

# Store the selected validation thresholds
selected_thresholds <- setNames(
  best_thresholds$Threshold,
  best_thresholds$Model
)

#print selected thresholds
cat("\nSELECTED CLASSIFICATION THRESHOLDS:\n")
print(selected_thresholds)



#calculate performance metrics
calculate_final_metrics <- function(actual, probability, threshold) {
  
  # Convert probabilities into predicted classes
  predicted <- factor(
    ifelse(probability >= threshold, "yes", "no"),
    levels = c("no", "yes")
  )
  
  # confusion matrix values
  
  TN <- sum(actual == "no" & predicted == "no")
  FP <- sum(actual == "no" & predicted == "yes")
  FN <- sum(actual == "yes" & predicted == "no")
  TP <- sum(actual == "yes" & predicted == "yes")
  
  # performance metrics
  
  accuracy <- (TP + TN) / (TP + TN + FP + FN)
  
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
  
  specificity <- ifelse(
    TN + FP == 0,
    0,
    TN / (TN + FP)
  )
  
  f1 <- ifelse(
    precision + recall == 0,
    0,
    2 * precision * recall / (precision + recall)
  )
  
  # Return metrics and confusion matrix values
  
  return(data.frame(
    Threshold = threshold,
    TN = TN,
    FP = FP,
    FN = FN,
    TP = TP,
    Accuracy = accuracy,
    Precision = precision,
    Recall = recall,
    Specificity = specificity,
    F1 = f1
  ))
}


# make a empty data frame for my final results

final_test_results <- data.frame()

# Store final predicted classes for each model

final_test_predictions <- data.frame(
  Actual = actual_test
)

# Calculate test performance using each models selected validation threshold

for (model_name in names(test_probabilities)) {
    current_threshold <- selected_thresholds[model_name]
  
  current_probabilities <- test_probabilities[[model_name]]

  current_metrics <- calculate_final_metrics(
    actual_test,
    current_probabilities,
    current_threshold
  )
  current_metrics$Model <- model_name
  
  final_test_results <- rbind(
    final_test_results,
    current_metrics
  )
  
  # Store the final predicted classes
  
  final_test_predictions[[model_name]] <- factor(
    ifelse(
      current_probabilities >= current_threshold,
      "yes",
      "no"
    ),
    levels = c("no", "yes")
  )
}


final_test_results <- final_test_results[
  ,
  c(
    "Model",
    "Threshold",
    "TN",
    "FP",
    "FN",
    "TP",
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1"
  )
]

cat("\nFINAL TEST PERFORMANCE COMPARISON:\n")

print(
  round(
    final_test_results[, -1],
    4
  )
)

cat("\nCOMPLETE FINAL TEST RESULTS:\n")

print(final_test_results)


cat("\nFINAL CONFUSION MATRICES:\n")

for (model_name in names(test_probabilities)) {
  
  cat("\n", model_name, "\n")
  
  print(
    table(
      Actual = actual_test,
      Predicted = final_test_predictions[[model_name]]
    )
  )
}


# Save the final performance comparison
write.csv(
  final_test_results,
  "results/final_test_model_comparison.csv",
  row.names = FALSE
)

#save the final predictions

write.csv(
  final_test_predictions,
  "results/final_test_predictions.csv",
  row.names = FALSE
)

cat("\nFINAL TEST RESULTS SAVED SUCCESSFULLY.\n")





comparison_metrics <- as.matrix(
  final_test_results[
    ,
    c("Accuracy", "Precision", "Recall", "F1")
  ]
)

# Set model names as row names.
rownames(comparison_metrics) <- final_test_results$Model

# Create a PNG file for the report.
png(
  "results/final_model_performance.png",
  width = 1200,
  height = 800,
  res = 120
)

# grouped bar chart
barplot(
  t(comparison_metrics),
  beside = TRUE,
  col = c("steelblue", "darkorange", "seagreen3", "mediumpurple"),
  ylim = c(0, 1),
  main = "Final Test Performance Comparison",
  ylab = "Performance score",
  xlab = "Evaluation metric",
  legend.text = rownames(comparison_metrics),
  args.legend = list(
    x = "topright",
    cex = 0.8,
    bty = "n"
  )
)

# Add a horizontal reference line at 0.5
abline(h = 0.5, lty = 2, col = "grey50")
dev.off()

cat("\nFINAL PERFORMANCE CHART SAVED SUCCESSFULLY.\n")

cat("\nSAVED PROJECT RESULTS:\n")

print(
  list.files("results")
)

cat("\nMODEL COMPARISON SCRIPT COMPLETED.\n")


#target variable dirstibution graph

library(ggplot2)

target_plot <- ggplot(
  bank_data,
  aes(x = y, fill = y)
) +
  geom_bar() +
  labs(
    title = "Distribution of Term Deposit Subscriptions",
    x = "Term Deposit Subscription",
    y = "Number of Customers"
  ) +
  scale_fill_manual(
    values = c("no" = "steelblue", "yes" = "darkorange")
  ) +
  theme_minimal() +
  theme(
    legend.position = "none"
  )

# Save graph
ggsave(
  "results/target_distribution.png",
  plot = target_plot,
  width = 8,
  height = 6,
  dpi = 300
)

cat("\nTARGET DISTRIBUTION GRAPH SAVED.\n")
