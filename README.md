# Credit Card Customer Churn Prediction

## 1. Project Overview

Customer churn is an important business challenge in the banking and financial services industry.

Acquiring new customers can be expensive, so identifying customers who are likely to leave is important for improving customer retention.

This project aims to analyse credit card customer data and develop a machine learning model to predict customer attrition.

## 2. Business Problem

Banks and financial institutions need to identify customers who are likely to discontinue their credit card services.

The objective is to understand customer behaviour and identify patterns associated with attrition so that banks can take proactive steps to improve customer retention.

## 3. Project Objectives

- Perform Exploratory Data Analysis (EDA) to understand customer behaviour.
- Identify patterns and factors associated with customer attrition.
- Prepare the dataset for machine learning.
- Build classification models to predict customer attrition.
- Evaluate and compare model performance.
- Derive meaningful business insights from the results.

## 4. Dataset Description

The project uses the original Credit Card Customers dataset.

- Total records: 10,127
- Total columns: 23
- Target variable: `Attrition_Flag`

### Target Variable Distribution

| Customer Category | Number of Customers | Percentage |
|---|---:|---:|
| Existing Customer | 8,500 | 83.94% |
| Attrited Customer | 1,627 | 16.06% |
| Total | 10,127 | 100% |

The dataset has an imbalanced target distribution, with existing customers representing approximately 84% of the records.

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

EDA was performed to understand the dataset, explore customer behaviour and identify relationships between features and customer attrition.

### 6.1 Dataset Overview

- Examined dataset dimensions, column names and data types.
- Checked missing values and duplicate records.
- Analysed numerical and categorical descriptive statistics.
- Examined the distribution of the target variable.

### 6.2 Numerical Feature Analysis

The numerical features were analysed using descriptive statistics, distributions and comparisons between existing and attrited customers.

Key findings:

**1. Months_Inactive_12_mon**

Customer attrition rates vary across different levels of inactivity. Among categories with substantial observations, customers inactive for four months show a relatively high attrition rate.

**2. Total_Relationship_Count**

Customers with fewer banking products or relationships generally show higher attrition rates than customers with more relationships.

**3. Contacts_Count_12_mon**

Higher contact frequency is associated with higher customer attrition. Customers with six contacts show a 100% attrition rate in this dataset.

**4. Total_Revolving_Bal**

Approximately 54.89% of attrited customers have zero revolving balance, compared with 18.55% of existing customers.

**5. Avg_Utilization_Ratio**

Existing customers have a higher average utilization ratio (29.64%) than attrited customers (16.25%).

The median utilization ratio is 0 for attrited customers and 21.1% for existing customers.

**6. Credit_Limit**

Existing customers have a slightly higher average credit limit (8,726.88) compared with attrited customers (8,136.04).

The difference between the groups is relatively modest.

**7. Customer_Age**

The average age of attrited customers is 46.66 years, compared with 46.26 years for existing customers. Both groups have similar median ages.

This suggests that customer age does not show a substantial difference between the two groups.

**8. Months_on_book**

The average relationship duration is 36.18 months for attrited customers and 35.88 months for existing customers. Both groups have an identical median of 36 months.

This indicates that relationship duration does not show a substantial difference between the two groups.

**9. Dependent_count**

The average dependent count is 2.40 for attrited customers and 2.34 for existing customers. Both groups have a median of 2 dependents.

This suggests that the number of dependents does not show a substantial difference between the groups.

**10. Total_Amt_Chng_Q4_Q1**

Attrited customers have a lower average transaction amount change ratio (0.6943) compared with existing customers (0.7725).

This suggests an association between lower transaction amount change ratios and customer attrition.

**11. Total_Trans_Amt**

Existing customers have a higher average transaction amount (4,654.66) compared with attrited customers (3,095.03).

The median transaction amount is also higher for existing customers (4,100) than for attrited customers (2,329).

This indicates an association between higher transaction amounts and customer retention.

**12. Total_Trans_Ct**

Existing customers have a higher average transaction count (68.67) compared with attrited customers (44.93).

The median transaction count is also considerably higher for existing customers (71) than for attrited customers (43).

This indicates a noticeable association between transaction frequency and customer attrition.

**13. Total_Ct_Chng_Q4_Q1**

Attrited customers have a lower average transaction count change ratio (0.5544) compared with existing customers (0.7424).

This indicates an association between lower transaction count change ratios and customer attrition.

**14. Avg_Open_To_Buy**

The average available credit is very similar for attrited customers (7,463.22) and existing customers (7,470.27).

This suggests that available credit alone does not show a substantial difference between the two groups.

### 6.3 Categorical Feature Analysis

Five categorical features were analysed using frequency distributions, proportions and attrition rates.

Features analysed:

1. `Gender`
2. `Education_Level`
3. `Marital_Status`
4. `Income_Category`
5. `Card_Category`

Key findings:

- **Gender:** Female customers have a higher attrition rate (17.36%) than male customers (14.62%).
- **Education_Level:** Doctorate customers show the highest attrition rate (21.06%), although this category has relatively few observations.
- **Marital_Status:** Customers with unknown marital status show a slightly higher attrition rate (17.22%), while married customers show the lowest rate (15.13%).
- **Income_Category:** Customers earning $120K or more (17.33%) and those earning less than $40K (17.19%) show relatively higher attrition rates.
- **Card_Category:** Platinum customers show a 25% attrition rate, but this category contains only 20 customers. Therefore, the result should be interpreted cautiously.

The categorical analysis shows variations in attrition rates across customer groups, but these differences do not establish causal relationships.

### 6.4 Correlation Analysis

Correlation analysis was performed to understand relationships between numerical features and identify potential multicollinearity.

**Strong positive correlations between numerical features:**

| Feature 1 | Feature 2 | Correlation |
|---|---|---:|
| Total_Trans_Amt | Total_Trans_Ct | 0.81 |
| Customer_Age | Months_on_book | 0.79 |
| Total_Revolving_Bal | Avg_Utilization_Ratio | 0.62 |

**Negative correlations between numerical features:**

| Feature 1 | Feature 2 | Correlation |
|---|---|---:|
| Avg_Open_To_Buy | Avg_Utilization_Ratio | -0.54 |
| Credit_Limit | Avg_Utilization_Ratio | -0.48 |

**Potential multicollinearity:**

- `Credit_Limit` and `Avg_Open_To_Buy` have a correlation of approximately 1.00.
- `Total_Trans_Amt` and `Total_Trans_Ct` have a correlation of 0.81.
- `Customer_Age` and `Months_on_book` have a correlation of 0.79.

These relationships will be considered during preprocessing and feature selection.

### 6.5 Correlation with Customer Attrition

The target variable was encoded as:

- Existing Customer = 0
- Attrited Customer = 1

Pearson correlation was calculated between numerical features and the encoded target.

Important findings:

| Feature | Correlation with Attrition |
|---|---:|
| Total_Trans_Ct | -0.371 |
| Total_Ct_Chng_Q4_Q1 | -0.290 |
| Total_Revolving_Bal | -0.263 |
| Contacts_Count_12_mon | +0.204 |
| Avg_Utilization_Ratio | -0.178 |
| Total_Trans_Amt | -0.169 |
| Months_Inactive_12_mon | +0.152 |

Key observations:

- Transaction frequency has the strongest negative correlation with attrition.
- Customer service contact frequency has a positive correlation with attrition.
- Customer inactivity is positively associated with attrition.
- Higher transaction activity is generally associated with lower attrition.

These correlations indicate associations rather than causation. Correlation values alone do not determine the predictive importance of features.

### 6.6 Overall EDA Observations

The EDA revealed several patterns associated with customer attrition:

- Lower transaction activity is associated with higher attrition.
- Higher customer service contact frequency is associated with higher attrition.
- Greater customer inactivity is associated with higher attrition.
- Existing customers generally demonstrate higher transaction activity and utilization.
- Some numerical features exhibit strong correlations, indicating potential multicollinearity.
- The target variable is imbalanced, with attrited customers representing 16.06% of the dataset.

These observations will guide the next stages of data preparation and model development.

## 7. Project Status

**Current stage: Exploratory Data Analysis (EDA) – Completed.**

Completed:
- Dataset understanding and inspection.
- Missing value and duplicate checks.
- Numerical feature analysis.
- Categorical feature analysis.
- Attrition analysis.
- Correlation analysis.

Next steps:
- Data preprocessing.
- Feature selection and preparation.
- Model development.
- Model evaluation and comparison.
- Business recommendations.

## 8. Dataset Source and Attribution

The original dataset source and its attribution will be retained and acknowledged here.