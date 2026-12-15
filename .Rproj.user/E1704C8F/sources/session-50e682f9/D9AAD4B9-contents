
############################################################
# PROJECT: Bank Marketing Classification
#
# SCRIPT: 02_data_preprocessing.R
# PURPOSE: Prepare the dataset for classification modelling
############################################################


#import the original dataset
bank_data <- read.csv2("data/bank-full.csv",
                       header = TRUE,
                       stringsAsFactors = FALSE)
bank_prepared <- bank_data

#Remove duration from the predictors
bank_prepared$duration <- NULL

#check the remaining variables and the new number of columns
names(bank_prepared)
dim(bank_prepared)

#make a new variable to identify whether a customer had previously been contacted
bank_prepared$previously_contacted <- ifelse(
  bank_prepared$pdays == -1,
  "no",
  "yes"
)

#convert the new variable into a factor and the new variable
bank_prepared$previously_contacted <- factor(
  bank_prepared$previously_contacted,
  levels = c("no", "yes")
)

#examine the new variable
table(bank_prepared$previously_contacted)



# Check the unknown categories that remain
sapply(bank_prepared, function(x) {
  sum(x == "unknown", na.rm = TRUE)
})


#identify character variables
categorical_variables <- names(bank_prepared)[
  sapply(bank_prepared, is.character)
]

# Convert character variables into factors
bank_prepared[categorical_variables] <- lapply(
  bank_prepared[categorical_variables],
  factor
)


# no is the negative outcome and "yes" is the positive outcome



bank_prepared$y <- factor(
  bank_prepared$y,
  levels = c("no", "yes")
)

#examine the updated variable types
str(bank_prepared)



# Check the dataset dimensions and check for missing vals
dim(bank_prepared)
colSums(is.na(bank_prepared))

#check target variable distribution
table(bank_prepared$y)
#check % of each target category
round(
  prop.table(table(bank_prepared$y)) * 100,
  2
)

#Check that duration has been removed
"duration" %in% names(bank_prepared)


#set a random seed to make the split reproducible
set.seed(123)



training_indices <- unlist(
  lapply(levels(bank_prepared$y), function(class) {
    
    #Find the observations belonging to this class
    class_indices <- which(bank_prepared$y == class)
    
    #randomly select 80% of the observations
    sample(
      class_indices,
      size = floor(0.80 * length(class_indices))
    )
  })
)

# Create the training dataset
train_data <- bank_prepared[training_indices, ]

# Create the testing dataset using the remaining observations
test_data <- bank_prepared[-training_indices, ]
##

#Check no. of observations in each dataset
dim(train_data)
dim(test_data)

#check subscription distribution in the training dataset
table(train_data$y)

round(
  prop.table(table(train_data$y)) * 100,
  2
)

# Check subs distribution in the testing dataset
table(test_data$y)

round(
  prop.table(table(test_data$y)) * 100,
  2
)



# Check the structure of the training dataset
str(train_data)

# Check the structure of the testing dataset
str(test_data)




saveRDS(
  train_data,
  "results/train_data.rds"
)
saveRDS(
  test_data,
  "results/test_data.rds"
)


write.csv(
  train_data,
  "results/train_data.csv",
  row.names = FALSE
)

write.csv(
  test_data,
  "results/test_data.csv",
  row.names = FALSE
)


