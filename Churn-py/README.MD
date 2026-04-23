## Project Overview

In this project, I analyzed a telecom customer dataset to understand the main factors behind customer churn.

My main goal was not only to find the churn rate, but also to answer these questions:

- Which customer groups are more likely to churn?
- What behaviors or service patterns are related to churn?
- Can the findings from EDA also be supported by a machine learning model?

---

## Dataset Information

The dataset includes customer-related information such as:

- Demographic features
- Service subscriptions
- Contract type
- Billing and payment details
- Customer tenure
- Monthly and total charges
- Churn status

Target variable:

- `Churn`

---

## Project Steps

### 1. Data Loading and Inspection

I first loaded the dataset and checked:

- first rows of the data
- shape of the dataset
- column names and data types
- missing value structure

### 2. Data Cleaning

During the cleaning process:

- I converted the `TotalCharges` column to numeric format
- I checked null values after conversion
- I removed missing values before modeling

### 3. Exploratory Data Analysis (EDA)

I performed EDA step by step and built the analysis around hypotheses instead of checking columns randomly.

The main analyses included:

- overall churn rate
- churn by contract type
- tenure differences between churned and retained customers
- monthly charges analysis
- price-based segmentation
- technical support effect
- high-risk customer profile identification

### 4. Feature Engineering

To support the analysis, I created new segment-based features:

- `charge_group`
- `tenure_group`

These features helped me better interpret customer behavior by grouping continuous variables into meaningful categories.

### 5. Data Visualization

I added visualizations to support the main EDA findings:

- churn rate by contract type
- churn rate by price segment for month-to-month customers
- churn rate by technical support for month-to-month customers
- correlation heatmap

### 6. Modeling

After completing EDA, I built a Random Forest classification model to check whether the important drivers found during analysis were also supported by machine learning.

Steps:

- prepared data for modeling
- encoded categorical variables
- split the data into train and test sets
- trained a Random Forest model
- evaluated the model with classification report
- analyzed feature importance

---

## Key Findings

### 1. Churn Rate

The overall churn rate is around **26%**.

This means nearly 1 out of every 4 customers leaves the company, which makes churn a meaningful business problem.

### 2. Contract Type is the Main Driver

Customers with **Month-to-month** contracts have the highest churn rate, around **42%**.

This suggests that flexible contracts make it easier for customers to leave.

### 3. Churn Happens Earlier in the Customer Lifecycle

Customers who churn generally have lower tenure values compared to retained customers.

For month-to-month customers, churned customers stayed for a shorter time on average than non-churned customers.

This indicates that churn is more concentrated in earlier customer periods.

### 4. Higher Charges are Linked to Higher Churn

Within the month-to-month segment, churn increases as the monthly charge segment increases.

This suggests that price sensitivity is an important factor for this customer group.

### 5. Technical Support Matters

Among month-to-month customers, churn is significantly higher for customers who do not have technical support.

This indicates that support-related services may play an important role in customer retention.

### 6. High-Risk Customer Segment

The highest-risk customer profile identified in this project is:

- Month-to-month contract
- High monthly charges
- No technical support
- Fiber optic internet service

This segment showed a churn rate of around **57%**.

---

## Modeling Insight

The Random Forest model was added after EDA as a supporting step.

The purpose of the model was not to make the project fully model-driven, but to validate whether the important variables found during EDA were also important for prediction.

Feature importance results supported the EDA findings, especially around:

- contract-related features
- monthly charges
- support-related features

This helped connect business-focused analysis with a machine learning perspective.

---

## Tools and Libraries

This project was developed using:

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

## What I Learned

With this project, I practiced:

- step-by-step exploratory data analysis
- hypothesis-based thinking
- customer segmentation
- feature engineering
- data visualization
- basic classification modeling
- interpreting machine learning results together with business insights

---

## Conclusion

This project helped me understand churn not only as a target variable, but as a customer behavior problem.

Instead of jumping directly into modeling, I focused first on understanding the data, identifying risky customer groups, and finding actionable churn drivers.

The final model supported the main EDA findings and made the project stronger from both an analytical and predictive perspective.
