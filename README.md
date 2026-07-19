# Ames Housing Price Prediction with Linear Regression

## Overview
This project applies **multiple linear regression** to the Ames Housing dataset to predict house sale prices. The dataset contains detailed attributes about homes in Ames, Iowa, collected between 2006 and 2010.  

The goal is to uncover relationships between housing features and sale prices, and to build a predictive model that can support real estate professionals in pricing, taxation, and investment decisions.

---

## Tools & Technologies
- Python 3  
- Jupyter Notebook  
- Pandas & NumPy for data manipulation  
- Matplotlib & Seaborn for visualization  
- Scikit-learn for regression modelling and evaluation  

---

## Data Preparation
- Loaded the Ames dataset (`ames.csv`).  
- Cleaned and prepared data (handled missing values, ensured correct data types).  
- Selected independent variables:
  - `Gr_Liv_Area` (above grade living area in square feet)  
  - `Garage_Area` (garage size in square feet)  
- Defined dependent variable:
  - `SalePrice`  

---

## Model Workflow
1. **Exploratory Data Analysis (EDA)**  
   - Visualized distributions of features and sale prices.  
   - Generated scatter plots to explore relationships between predictors and target.  

2. **Train-Test Split**  
   - Split dataset into training (75%) and test (25%) sets.  

3. **Model Training**  
   - Built a multiple linear regression model using `Gr_Liv_Area` and `Garage_Area`.  
   - Printed intercept and coefficients.  

4. **Prediction & Evaluation**  
   - Generated predictions on the test set.  
   - Evaluated performance using Mean Squared Error (MSE) and Root Mean Squared Error (RMSE).  
   - Visualized residuals with an error plot.  

---

## Example Code
```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Features and target
X = df[['Gr_Liv_Area', 'Garage_Area']]
y = df['SalePrice']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
print("RMSE:", rmse)

```

---

## Key Insights
- Living area size (`Gr_Liv_Area`) and garage size (`Garage_Area`) both positively influence sale price.  
- Larger homes with bigger garages tend to sell for higher prices.  
- Residual plots show prediction errors are relatively balanced, but adding more features improves accuracy.  

---

## What I Learned
- How to apply multiple linear regression to real-world housing data.  
- The importance of train-test splits for unbiased evaluation.  
- How to interpret regression coefficients in a business context.  
- How to visualize residuals to assess model fit.  

---

## Future Improvements
- Add more predictors (e.g., `Overall_Qual`, `Year_Built`, `Total_Bsmt_SF`).  
- Compare performance using R² and RMSE.  
- Build advanced models (Random Forest, Gradient Boosting) for better accuracy.  
- Deploy as a web app for real estate professionals.  

---

## References
- Ames Housing dataset (De Cock, 2011).  
- Scikit-learn documentation on LinearRegression.  


---

## Author
**Emmanus**  
Aspiring Data Scientist | Python Developer | Educator  

