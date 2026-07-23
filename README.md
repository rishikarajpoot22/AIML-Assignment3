# Salary Prediction using Polynomial Regression

## Objective

The objective of this project is to develop a Polynomial Regression model to predict employee salaries based on their position level. Since the relationship between position level and salary is non-linear, Polynomial Regression is used to improve prediction accuracy.

## Dataset Link

https://www.kaggle.com/datasets/akram24/position-salaries

## Libraries Used

- pandas
- numpy
- matplotlib
- scikit-learn

## Methodology

1. Loaded the Position Salaries dataset using Pandas.
2. Displayed the first five records.
3. Identified the input feature (Level) and target variable (Salary).
4. Displayed dataset information and summary statistics.
5. Checked for missing values.
6. Selected the feature and target variable.
7. Split the dataset into 80% training and 20% testing sets.
8. Transformed the input feature using Polynomial Features (Degree = 3).
9. Trained a Polynomial Regression model.
10. Predicted salaries for the test dataset.
11. Evaluated the model using MAE, MSE, and R² Score.
12. Visualized the original data and Polynomial Regression curve.

## Results

- Mean Absolute Error (MAE): **70635.25**
- Mean Squared Error (MSE): **6263853282.86**
- R² Score: **0.8763**

The Polynomial Regression model achieved an **R² Score of 0.8763**, indicating a good fit for the non-linear relationship between position level and salary.

## Conclusion

This project successfully developed a Polynomial Regression model to predict employee salaries based on position level. The dataset was preprocessed by checking for missing values, selecting the input and target variables, and splitting the data into training and testing sets. Polynomial Features of degree 3 captured the non-linear relationship between position level and salary effectively. The model achieved an R² Score of **0.8763**, demonstrating good predictive performance. Unlike Linear Regression, which fits only a straight line, Polynomial Regression models curved relationships and is therefore more suitable for this dataset. Its ability to capture non-linear patterns results in more accurate salary predictions.
