# Credit Card Customer Churn Prediction

## 1. Project Overview

This project focuses on analyzing customer behavior and developing a machine learning model to predict customer churn in the credit card industry.

The objective is to identify patterns and factors associated with customer attrition and build a predictive model that can help financial institutions identify customers who are at risk of leaving.

## 2. Business Problem

Customer churn is a significant challenge for credit card companies. Losing existing customers can affect revenue and increase customer acquisition costs.

Understanding the characteristics and behavior of customers who leave can help businesses develop effective customer retention strategies.

This project uses historical customer data to explore factors associated with attrition and eventually build a machine learning model to predict customer churn.

## 3. Project Objectives

- Perform exploratory data analysis (EDA).
- Identify important patterns associated with customer attrition.
- Analyze relationships between numerical and categorical variables.
- Prepare the dataset for machine learning.
- Build and evaluate classification models.
- Identify the factors that contribute to customer churn.

## 4. Dataset Description

The dataset contains information about credit card customers.

| Description | Details |
|---|---|
| Total records | 10,127 |
| Original features | 23 |
| Target variable | Attrition_Flag |
| Problem type | Binary Classification |

### Target Variable Distribution

| Customer Type | Count | Percentage |
|---|---:|---:|
| Existing Customer | 8,500 | 83.94% |
| Attrited Customer | 1,627 | 16.06% |

The target variable is imbalanced, with existing customers representing approximately 84% of the dataset.

## 5. Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook
- VS Code
- Git and GitHub

## 6. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer characteristics, distributions, patterns and relationships between variables.

### 6.1 Numerical Feature Analysis

Analyzed numerical features include:

- Customer_Age
- Credit_Limit
- Months_on_book
- Dependent_count
- Months_Inactive_12_mon
- Total_Relationship_Count
- Contacts_Count_12_mon
- Total_Revolving_Bal
- Avg_Utilization_Ratio
- Avg_Open_To_Buy
- Total_Amt_Chng_Q4_Q1
- Total_Trans_Amt
- Total_Trans_Ct
- Total_Ct_Chng_Q4_Q1

Key observations:

- Attrited customers generally have lower transaction counts and transaction amounts.
- Attrited customers show higher inactivity and contact counts.
- Attrited customers have lower average revolving balances and utilization ratios.
- Customers with fewer existing relationships tend to show higher attrition.
- Customer age and months on book show relatively small differences between existing and attrited customers.

### 6.2 Categorical Feature Analysis

Analyzed categorical features:

- Gender
- Education_Level
- Marital_Status
- Income_Category
- Card_Category

Key observations:

- Female customers have a slightly higher attrition rate than male customers.
- Education level shows relatively small differences in attrition rates.
- Marital status also shows relatively small differences.
- Income category does not show a clear increasing or decreasing trend in attrition.
- Platinum cardholders show a higher observed attrition rate, but the category has very few observations, so the result should be interpreted cautiously.

### 6.3 Correlation Analysis

A correlation heatmap was created to understand relationships between numerical variables.

Important observations:

- Customer_Age and Months_on_book have a strong positive correlation of approximately 0.79.
- Total_Trans_Amt and Total_Trans_Ct have a strong positive correlation of approximately 0.81.
- Credit_Limit and Avg_Open_To_Buy have an almost perfect positive correlation of approximately 1.00.
- Total_Revolving_Bal and Avg_Utilization_Ratio have a positive correlation of approximately 0.62.

These relationships may indicate redundant information between certain features and will be investigated further during model development.

### 6.4 Correlation with Customer Attrition

The target variable was encoded as:

- Existing Customer = 0
- Attrited Customer = 1

Important correlations:

| Feature | Correlation |
|---|---:|
| Total_Trans_Ct | -0.371 |
| Total_Ct_Chng_Q4_Q1 | -0.290 |
| Total_Revolving_Bal | -0.263 |
| Contacts_Count_12_mon | +0.204 |
| Avg_Utilization_Ratio | -0.178 |
| Total_Trans_Amt | -0.169 |
| Months_Inactive_12_mon | +0.152 |

Key interpretation:

- Higher transaction counts are associated with lower customer attrition.
- Higher contact counts are associated with higher customer attrition.
- More inactive months are associated with higher customer attrition.

Correlation indicates association, not causation.

## 7. Key EDA Findings

The exploratory analysis suggests that customer transaction behavior, inactivity, revolving balance and customer relationship count are associated with attrition.

Transaction count and transaction count change show particularly notable negative correlations with attrition.

These findings will help guide feature selection and subsequent model development.

## 8. Project Structure

```text
credit-card-customer-churn-prediction/
│
├── data/
│   └── BankChurners.csv
│
├── notebooks/
│   └── 01_Data_Understanding.ipynb
│
├── .gitignore
└── README.md
```

## 9. Project Status

| Phase | Status |
|---|---|
| Project Setup | Completed |
| Data Understanding | Completed |
| Exploratory Data Analysis | Completed |
| Data Preprocessing | Pending |
| Feature Engineering | Pending |
| Model Building | Pending |
| Model Evaluation | Pending |

## 10. Dataset Source and Attribution

Dataset: BankChurners – Credit Card Customers.

The original dataset was obtained from Kaggle.

The dataset is used for educational and machine learning project purposes.