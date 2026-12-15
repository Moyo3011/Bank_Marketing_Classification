
############################################################
# PROJECT: Bank Marketing Classification
#
# Research Question:
# To what extent can customer characteristics and previous
# marketing campaign information predict whether a bank
# customer will subscribe to a term deposit?
#
# SCRIPT: 01_data_exploration.R
# PURPOSE: Import and explore the original dataset
############################################################


#import the Bank Marketing dataset
bank_data <- read.csv2("data/bank-full.csv",
                       header = TRUE,
                       stringsAsFactors = FALSE)


# show first six observations
head(bank_data)

# show last six observations
tail(bank_data)

# find number of rows and columns
dim(bank_data)
# Find number of observations (customers)
nrow(bank_data)
# Find the number of variables
ncol(bank_data)

# show all variable names
names(bank_data)
#examine the structure and data types of each variable
str(bank_data)

#count missing values in each column
colSums(is.na(bank_data))

#calc the total number of missing values
sum(is.na(bank_data))

# Calc the percentage of missing values per column
round(colMeans(is.na(bank_data)) * 100, 2)
# Count customers in each target category
table(bank_data$y)
# Calculate the percentage of each category
round(prop.table(table(bank_data$y)) * 100, 2)
# the distribution of subscription outcomes
barplot(table(bank_data$y),
        main = "Distribution of Term Deposit Subscriptions",
        xlab = "Term Deposit Subscription",
        ylab = "Number of Customers",
        col = "skyblue")

# Identify numerical variables in the dataset
numeric_variables <- names(bank_data)[
  sapply(bank_data, is.numeric)
]
#display summary statistics
summary(bank_data[numeric_variables])

#calculate mean of numerical variables
sapply(bank_data[numeric_variables], mean)

#calculate the standard deviation of numerical variables
sapply(bank_data[numeric_variables], sd)





#identify categorical variables
categorical_variables <- names(bank_data)[
  sapply(bank_data, function(x) is.character(x) || is.factor(x))
]

  #Count the number of unique categories in each variable
sapply(bank_data[categorical_variables], function(x) {
  length(unique(x))
})

#display frequency tables for categorical variables
for (variable in categorical_variables) {
  cat("\nFrequency table for:", variable, "\n")
  print(table(bank_data[[variable]]))
}


# Count unknown entries in each variable
unknown_counts <- sapply(bank_data, function(x) {
  sum(x == "unknown", na.rm = TRUE)
})

# Calculate the percentage of unknown entries
unknown_percentages <- round(
  sapply(bank_data, function(x) {
    mean(x == "unknown", na.rm = TRUE) * 100
  }),
  2
)

# Combine counts and percentages into one table
unknown_summary <- data.frame(
  Variable = names(unknown_counts),
  Unknown_Count = as.numeric(unknown_counts),
  Unknown_Percentage = as.numeric(unknown_percentages)
)

#display the unknown value summary
unknown_summary




#compare average numerical characteristics between customers who subscribed and those who didnt

aggregate(
  bank_data[numeric_variables],
  by = list(Subscription = bank_data$y),
  FUN = mean
)



# graph the distribution of customer ages
hist(bank_data$age,
     main = "Distribution of Customer Ages",
     xlab = "Age",
     ylab = "Frequency",
     col = "lightblue",
     border = "white")

# Compare customer ages by subscription outcome
boxplot(age ~ y,
        data = bank_data,
        main = "Customer Age by Subscription Outcome",
        xlab = "Term Deposit Subscription",
        ylab = "Age",
        col = c("lightblue", "lightgreen"))


# the distribution of customer account balances
hist(bank_data$balance,
     main = "Distribution of Account Balances",
     xlab = "Account Balance",
     ylab = "Frequency",
     col = "lightblue",
     border = "white")



# Examine the number of previous contacts
table(bank_data$previous)

#Examine the number of days since the previous contact
table(bank_data$pdays)

#examine the outcomes of previous marketing campaigns
table(bank_data$poutcome)



# Save numerical summary stats
write.csv(
  as.data.frame(summary(bank_data[numeric_variables])),
  "results/numerical_summary.csv",
  row.names = TRUE
)

#saving unknown value summary
write.csv(
  unknown_summary,
  "results/unknown_summary.csv",
  row.names = FALSE
)
