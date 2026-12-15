
############################################################
# PROJECT: Bank Marketing Classification
# MODEL 2: Linear Discriminant Analysis (LDA)
# Purpose:
# Fit an LDA model and evaluate its ability to predict
# whether customers subscribe to a term deposit.
############################################################


if (!requireNamespace("MASS", quietly = TRUE)) {
  install.packages("MASS")
}

library(MASS)


# Load the datasets created in script 02
train_data <- readRDS("results/train_data.rds")
test_data  <- readRDS("results/test_data.rds")

#eunsre the target variable has consistent factor levels
train_data$y <- factor(train_data$y, levels = c("no", "yes"))
test_data$y  <- factor(test_data$y, levels = c("no", "yes"))

#Check the dimensions of both datasets
cat("Training dataset dimensions:\n")
print(dim(train_data))
cat("\nTesting dataset dimensions:\n")
print(dim(test_data))
# Check the target variable distribution
cat("\nTraining target distribution:\n")
print(table(train_data$y))
cat("\nTesting target distribution:\n")
print(table(test_data$y))


lda_model <- MASS::lda(
  y ~ .,
  data = train_data
)

#display the fitted model
cat("\nLDA MODEL SUMMARY:\n")
print(lda_model)


lda_predictions <- predict(
  lda_model,
  newdata = test_data
)

# Extract the predicted probabilities for subscribing
lda_probabilities <- lda_predictions$posterior[, "yes"]

# used a classification threshold 0.5
     # probability of 0.5 or higher predicts subscription

lda_predicted_class <- ifelse(
  lda_probabilities >= 0.5,
  "yes",
  "no"
)

# Convert predictions into a factor with consistent levels
lda_predicted_class <- factor(
  lda_predicted_class,
  levels = c("no", "yes")
)

# Display sample of predicted probabilities and classes
cat("\nFIRST 10 PREDICTIONS:\n")

print(
  data.frame(
    Actual = head(test_data$y, 10),
    Predicted = head(lda_predicted_class, 10),
    Probability_Yes = round(head(lda_probabilities, 10), 4)
  )
)


#rows rep the actual classes
#columns rep predicted classes

lda_confusion_matrix <- table(
  Actual = test_data$y,
  Predicted = lda_predicted_class
)

cat("\nLDA CONFUSION MATRIX:\n")
print(lda_confusion_matrix)



#extract values from the confusion matrix
TN <- lda_confusion_matrix["no", "no"]
FP <- lda_confusion_matrix["no", "yes"]
FN <- lda_confusion_matrix["yes", "no"]
TP <- lda_confusion_matrix["yes", "yes"]

#accuracy(proportion of all predictions that are correct)
accuracy <- (TP + TN) / (TP + TN + FP + FN)
#Precision (proportion of predicted subscribers who actually subscribed)
precision <- TP / (TP + FP)

# Recall(proportion of actual subscribers correctly identified by the model)
recall <- TP / (TP + FN)

# Specificity(proportion of actual nonsubscribers correctly identified by the model)
specificity <- TN / (TN + FP)

# F1score
f1_score <- ifelse(
  precision + recall == 0,
  0,
  2 * (precision * recall) / (precision + recall)
)




actual_numeric <- ifelse(test_data$y == "yes", 1, 0)

number_positive <- sum(actual_numeric == 1)
number_negative <- sum(actual_numeric == 0)

probability_ranks <- rank(lda_probabilities)

roc_auc <- (
  sum(probability_ranks[actual_numeric == 1]) -
    number_positive * (number_positive + 1) / 2
) / (number_positive * number_negative)






lda_metrics <- data.frame(
  Model = "Linear Discriminant Analysis",
  Accuracy = accuracy,
  Precision = precision,
  Recall = recall,
  Specificity = specificity,
  F1_Score = f1_score,
  ROC_AUC = roc_auc
)

cat("\nLDA MODEL PERFORMANCE:\n")
print(lda_metrics)




# Display the prior probabilities assigned to each class
cat("\nCLASS PRIOR PROBABILITIES:\n")
print(lda_model$prior)


cat("\nLDA DISCRIMINANT COEFFICIENTS:\n")
print(lda_model$scaling)




# Save the fitted LDA model
saveRDS(
  lda_model,
  "results/lda_model.rds"
)

#save the evaluation metrics
write.csv(
  lda_metrics,
  "results/lda_metrics.csv",
  row.names = FALSE
)

#save the confusion matrix
write.csv(
  as.data.frame.matrix(lda_confusion_matrix),
  "results/lda_confusion_matrix.csv"
)

#save the discriminant coefficients
write.csv(
  as.data.frame(lda_model$scaling),
  "results/lda_coefficients.csv"
)

# Save actual outcomes, predicted classes and probabilities
lda_prediction_results <- data.frame(
  Actual = test_data$y,
  Predicted = lda_predicted_class,
  Probability_Yes = lda_probabilities
)

write.csv(
  lda_prediction_results,
  "results/lda_predictions.csv",
  row.names = FALSE
)

#check
cat("\nLDA ANALYSIS COMPLETED SUCCESSFULLY.\n")

cat("\nFiles saved:\n")
cat("- lda_model.rds\n")
cat("- lda_metrics.csv\n")
cat("- lda_confusion_matrix.csv\n")
cat("- lda_coefficients.csv\n")
cat("- lda_predictions.csv\n")
