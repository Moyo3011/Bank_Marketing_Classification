
############################################################
# PROJECT: Bank Marketing Classification
#
# SCRIPT 06: DEEP NEURAL NETWORK
#
# Purpose:
# Develop and evaluate a multilayer feed forward neural
# network for binary classification
############################################################


if (!require(neuralnet)) {
  install.packages("neuralnet")
  library(neuralnet)
} else {
  library(neuralnet)
}



train_data <- readRDS("results/train_data.rds")

test_data <- readRDS("results/test_data.rds")


cat("\nTRAINING DATA DIMENSIONS:\n")
print(dim(train_data))
cat("\nTESTING DATA DIMENSIONS:\n")
print(dim(test_data))


#checktarget variable distribution
cat("\nTRAINING TARGET DISTRIBUTION:\n")
print(table(train_data$y))
cat("\nTESTING TARGET DISTRIBUTION:\n")
print(table(test_data$y))


#check structure of training dataset
cat("\nTRAINING DATA STRUCTURE:\n")
str(train_data)




# Encode
#no  = 0 yes= 1
train_data$y_numeric <- ifelse(
  train_data$y == "yes",
  1,
  0
)

test_data$y_numeric <- ifelse(
  test_data$y == "yes",
  1,
  0
)


# numerical target distribution
cat("\nNUMERICAL TRAINING TARGET:\n")
print(table(train_data$y_numeric))
# remove original target and numerical target from predictor datasets
train_predictors <- train_data[
  , !(names(train_data) %in% c("y", "y_numeric"))
]

test_predictors <- test_data[
  , !(names(test_data) %in% c("y", "y_numeric"))
]


train_matrix <- model.matrix(
  ~ .,
  data = train_predictors
)[, -1, drop = FALSE]


# testing fake variables using the same formula
test_matrix <- model.matrix(
  ~ .,
  data = test_predictors
)[, -1, drop = FALSE]


#checking the training and testing matrices contain exact same predictor columns
#and in same order
test_matrix <- test_matrix[
  ,
  colnames(train_matrix),
  drop = FALSE
]


# Check the dimensions 
cat("\nTRAINING MATRIX DIMENSIONS:\n")
print(dim(train_matrix))

cat("\nTESTING MATRIX DIMENSIONS:\n")
print(dim(test_matrix))


#identify numerical predictors in original training data
numeric_variables <- names(train_data)[
  sapply(train_data, is.numeric)
]

numeric_variables <- setdiff(
  numeric_variables,
  "y_numeric"
)

#numerical variables retain their original names
numeric_columns <- intersect(
  numeric_variables,
  colnames(train_matrix)
)


# Calculate training means and standard deviations
training_means <- colMeans(
  train_matrix[, numeric_columns, drop = FALSE]
)

training_sds <- apply(
  train_matrix[, numeric_columns, drop = FALSE],
  2,
  sd
)

training_sds[training_sds == 0] <- 1


#standardise training numerical predictors
train_matrix[, numeric_columns] <- scale(
  train_matrix[, numeric_columns],
  center = training_means,
  scale = training_sds
)



test_matrix[, numeric_columns] <- scale(
  test_matrix[, numeric_columns],
  center = training_means,
  scale = training_sds
)


cat("\nPREPROCESSED TRAINING DIMENSIONS:\n")
print(dim(train_matrix))

cat("\nPREPROCESSED TESTING DIMENSIONS:\n")
print(dim(test_matrix))


cat("\nMISSING VALUES IN TRAINING MATRIX:\n")
print(sum(is.na(train_matrix)))
cat("\nMISSING VALUES IN TESTING MATRIX:\n")
print(sum(is.na(test_matrix)))


#print the numerical predictor columns being checked
cat("\nNUMERICAL PREDICTORS:\n")
print(numeric_columns)

# calculate the mean of each standardised numerical column
cat("\nSTANDARDISED TRAINING MEANS:\n")
print(
  round(
    colMeans(train_matrix[, numeric_columns, drop = FALSE]),
    3
  )
)

# Calculate the standard deviation of each column
cat("\nSTANDARDISED TRAINING STANDARD DEVIATIONS:\n")
print(
  round(
    apply(
      train_matrix[, numeric_columns, drop = FALSE],
      2,
      sd
    ),
    3
  )
)


#convert the predictor matrices into data frames
train_nn <- as.data.frame(train_matrix)
test_nn <- as.data.frame(test_matrix)


# make all predictor names valid rvariable names
#
names(train_nn) <- make.names(
  names(train_nn),
  unique = TRUE
)

names(test_nn) <- make.names(
  names(test_nn),
  unique = TRUE
)

# 0 = Customer did not subscribe
# 1 = Customer subscribed
train_nn$y_numeric <- train_data$y_numeric
test_nn$y_numeric <- test_data$y_numeric

#create the neural network formula using the cleaned names
nn_formula <- as.formula(
  paste(
    "y_numeric ~",
    paste(
      names(train_nn)[names(train_nn) != "y_numeric"],
      collapse = " + "
    )
  )
)

cat("\nTRAINING DATA DIMENSIONS:\n")
print(dim(train_nn))

cat("\nTESTING DATA DIMENSIONS:\n")
print(dim(test_nn))

cat("\nNUMBER OF INPUT VARIABLES:\n")
print(length(names(train_nn)) - 1)

cat("\nNEURAL NETWORK FORMULA:\n")
print(nn_formula)




set.seed(123)

#Calculate the number of observations from each class
n_no <- round(8000 * mean(train_nn$y_numeric == 0))
n_yes <- 8000 - n_no

#randomly sample observations from each class
sample_no <- sample(
  which(train_nn$y_numeric == 0),
  n_no
)

sample_yes <- sample(
  which(train_nn$y_numeric == 1),
  n_yes
)

sample_indices <- sample(c(sample_no, sample_yes))

train_nn_sample <- train_nn[sample_indices, ]

# Check sampled class distribution
cat("\nSAMPLED TRAINING DATA:\n")
print(dim(train_nn_sample))
print(table(train_nn_sample$y_numeric))


set.seed(123)

nn_model <- neuralnet(
  formula = nn_formula,
  data = train_nn_sample,
  hidden = c(8, 4),
  act.fct = "logistic",
  err.fct = "ce",
  linear.output = FALSE,
  algorithm = "rprop+",
  threshold = 0.1,
  stepmax = 20000,
  lifesign = "minimal"
)



cat("\nNEURAL NETWORK TRAINING RESULTS:\n")

# Check whether the model has a valid result matrix
if (is.null(nn_model$result.matrix) ||
    !("error" %in% rownames(nn_model$result.matrix))) {  cat("\nTraining results are unavailable.\n")
  
} else {
  
  print(nn_model$result.matrix)
  
  cat("\nTRAINING ERROR:\n")
  print(nn_model$result.matrix["error", ])
  
  cat("\nNUMBER OF TRAINING STEPS:\n")
  print(nn_model$result.matrix["steps", ])
  
}

# Save the trained model
saveRDS(
  nn_model,
  "results/neural_network_model.rds"
)




if (is.null(nn_model$result.matrix) ||
    !("error" %in% rownames(nn_model$result.matrix))) {
  
  stop("Neural network training was unsuccessful.")
  
}


nn_predictors <- test_nn[
  ,
  names(test_nn) != "y_numeric"
]

#generates predicted probabilities

nn_probabilities <- compute(
  nn_model,
  nn_predictors
)$net.result

# Converts probabilities into a numeric vector
nn_probabilities <- as.vector(nn_probabilities)

# Classifys customers using a 0.5 threshold

nn_predictions <- ifelse(
  nn_probabilities >= 0.5,
  "yes",
  "no"
)

#converts predictions into a factor

nn_predictions <- factor(
  nn_predictions,
  levels = c("no", "yes")
)

# display the first six prediction

cat("\nFIRST SIX PREDICTED CLASSES:\n")
print(head(nn_predictions))

cat("\nFIRST SIX PREDICTED PROBABILITIES:\n")
print(head(nn_probabilities))


# Compares predicted classes with the actual test outcomes
actual_values <- test_data$y

#generates the confusion matrix
nn_confusion_matrix <- table(
  Actual = actual_values,
  Predicted = nn_predictions
)

cat("\nNEURAL NETWORK CONFUSION MATRIX:\n")
print(nn_confusion_matrix)



# Extract values from the confusion matrix.

TN <- nn_confusion_matrix["no", "no"]
FP <- nn_confusion_matrix["no", "yes"]
FN <- nn_confusion_matrix["yes", "no"]
TP <- nn_confusion_matrix["yes", "yes"]


# Calculates accuracy
nn_accuracy <- (TP + TN) / sum(nn_confusion_matrix)
# Calculatess precision
nn_precision <- TP / (TP + FP)
#Calculates recall (sensitivity)
nn_recall <- TP / (TP + FN)
#calculates specificity
nn_specificity <- TN / (TN + FP)
#calculates F1score
nn_f1 <- 2 * (
  nn_precision * nn_recall
) / (
  nn_precision + nn_recall
)



if (!require(pROC)) {
  install.packages("pROC")
  library(pROC)
} else {
  library(pROC)
}

# Calculate ROC curve and AUC using predicted probabilities
nn_roc <- roc(
  response = actual_values,
  predictor = nn_probabilities,
  levels = c("no", "yes"),
  direction = "<"
)

nn_auc <- as.numeric(auc(nn_roc))



nn_metrics <- data.frame(
  Model = "Deep Neural Network",
  Accuracy = nn_accuracy,
  Precision = nn_precision,
  Recall = nn_recall,
  Specificity = nn_specificity,
  F1 = nn_f1,
  ROC_AUC = nn_auc
)

cat("\nNEURAL NETWORK PERFORMANCE METRICS:\n")

print(
  round(nn_metrics[, -1], 4)
)

#save

write.csv(
  nn_metrics,
  "results/neural_network_metrics.csv",
  row.names = FALSE
)

write.csv(
  as.data.frame.matrix(nn_confusion_matrix),
  "results/neural_network_confusion_matrix.csv"
)

nn_prediction_results <- data.frame(
  Actual = actual_values,
  Predicted = nn_predictions,
  Probability = nn_probabilities
)

write.csv(
  nn_prediction_results,
  "results/neural_network_predictions.csv",
  row.names = FALSE
)

cat("\nNEURAL NETWORK RESULTS SAVED SUCCESSFULLY.\n")

