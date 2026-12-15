
# ============================================================
# 03_logistic_regression.R
# Bank Marketing Classification Project
#
# Purpose:
# Fit and evaluate a Logistic Regression classification model
# to predict whether a customer subscribes to a term deposit.
# ============================================================


#load the training and testing datasets createdbefore
train_data <- readRDS("results/train_data.rds")
test_data  <- readRDS("results/test_data.rds")

#check the dimensions of both datasets
cat("Training dataset dimensions:\n")
print(dim(train_data))

cat("\nTesting dataset dimensions:\n")
print(dim(test_data))
str(train_data$y)

# Make sure the target has the intended class order
# "no" is the negative class and "yes" is the positive class
train_data$y <- factor(train_data$y, levels = c("no", "yes"))
test_data$y  <- factor(test_data$y, levels = c("no", "yes"))



logistic_model <- glm(
  y ~ .,
  data = train_data,
  family = binomial(link = "logit")
)

# model summary
cat("\nLOGISTIC REGRESSION MODEL SUMMARY\n")
print(summary(logistic_model))



#predict the probability that each test customer subscribes
# type = "response" returns probabilities between 0- 1
predicted_probabilities <- predict(
  logistic_model,
  newdata = test_data,
  type = "response"
)

# 0.5  the initial classification threshold
#probability >= 0.5 is classified as yes
#probability < 0.5 is classified as no

predicted_class <- ifelse(
  predicted_probabilities >= 0.5,
  "yes",
  "no"
)

#convert predictions into a factor with matching levels
predicted_class <- factor(
  predicted_class,
  levels = c("no", "yes")
)



#comparing the actual test outcomes with predicted outcomes

confusion_matrix <- table(
  Actual = test_data$y,
  Predicted = predicted_class
)

cat("\nCONFUSION MATRIX\n")
print(confusion_matrix)

#extract the four confusion matrix values
# True Negative (TN): Correctly predicted no
# False Positive (FP): Predicted yes, but actual outcome was no
# False Negative (FN) Predicted no, but actual outcome was yes
# True Positive (TP):crrectly predicted yes

TN <- confusion_matrix["no", "no"]
FP <- confusion_matrix["no", "yes"]
FN <- confusion_matrix["yes", "no"]
TP <- confusion_matrix["yes", "yes"]


accuracy <- (TP + TN) / sum(confusion_matrix)
precision <- TP / (TP + FP)
recall <- TP / (TP + FN)
specificity <- TN / (TN + FP)

# F1score 
#harmonic mean of precision and recall
f1_score <- 2 * (precision * recall) / (precision + recall)



actual_numeric <- ifelse(test_data$y == "yes", 1, 0)

number_positive <- sum(actual_numeric == 1)
number_negative <- sum(actual_numeric == 0)

#Calculate the ranks of predicted probs
probability_ranks <- rank(predicted_probabilities)

# Rank based AUC calc
roc_auc <- (
  sum(probability_ranks[actual_numeric == 1]) -
    number_positive * (number_positive + 1) / 2
) / (number_positive * number_negative)



model_metrics <- data.frame(
  Model = "Logistic Regression",
  Accuracy = as.numeric(accuracy),
  Precision = as.numeric(precision),
  Recall = as.numeric(recall),
  Specificity = as.numeric(specificity),
  F1_Score = as.numeric(f1_score),
  ROC_AUC = as.numeric(roc_auc)
)

cat("\nLOGISTIC REGRESSION PERFORMANCE\n")
print(model_metrics)




coefficient_table <- data.frame(
  Variable = names(coef(logistic_model)),
  Coefficient = as.numeric(coef(logistic_model)),
  Odds_Ratio = exp(as.numeric(coef(logistic_model)))
)

cat("\nMODEL COEFFICIENTS AND ODDS RATIOS\n")
print(coefficient_table)


#SAVE RESULTS

# Save the fitted model 
saveRDS(
  logistic_model,
  "results/logistic_regression_model.rds"
)

# Save model performance
write.csv(
  model_metrics,
  "results/logistic_regression_metrics.csv",
  row.names = FALSE
)

# Save coefficient and odds ratio results
write.csv(
  coefficient_table,
  "results/logistic_regression_coefficients.csv",
  row.names = FALSE
)

#save actual outcomes predicted classes and probabilities
prediction_results <- data.frame(
  Actual = test_data$y,
  Predicted = predicted_class,
  Probability_Yes = predicted_probabilities
)

write.csv(
  prediction_results,
  "results/logistic_regression_predictions.csv",
  row.names = FALSE
)

cat("\nLogistic Regression analysis completed successfully.\n")
cat("Results have been saved in the results folder.\n")
