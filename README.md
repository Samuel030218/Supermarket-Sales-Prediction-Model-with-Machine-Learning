#  Supermarket Sales Prediction Model with Machine Learning

In today’s competitive retail landscape, supermarkets generate massive amounts of transactional data every single day. Hidden within those rows of receipts and product lines are powerful insights that can help businesses forecast sales, optimize promotions, and improve customer experience.
I recently built a Supermarket Sales Prediction Model that leverages machine learning to predict total sales and explain the drivers behind each prediction. This project combines data preprocessing, feature engineering, model training, and interpretability tools like SHAP — all wrapped in an interactive Streamlit app.

 How I Built It
1.	Data Preparation
-	Parsed transaction dates and times to extract features like Month, Day of Week, and Hour of Purchase.
-	Engineered categorical features such as Branch, City, Customer Type, and Payment Method.
-	Created numerical features like Quantity and Unit Price.

2.	Model Training
-	Built a preprocessing pipeline using ColumnTransformer with OneHotEncoder for categorical variables and StandardScaler for numeric ones.
-	Trained multiple models including ElasticNet, Random Forest, and XGBoost.
-	Evaluated performance using MAE, RMSE, and MAPE across time series splits to ensure robustness.

3.	Best Model Selection
-	The Random Forest Regressor delivered the most balanced performance, capturing non linear relationships in the data.
-	Saved the full pipeline with preprocessing + model using joblib, ensuring seamless deployment.

4.	Interpretability with SHAP
-	Integrated SHAP (SHapley Additive exPlanations) to explain predictions.
-	Visualized how features like Promotion, Basket Size, and Customer Type influence sales outcomes.
-	This transparency builds trust and helps stakeholders understand why the model makes certain predictions.

## Interactive Streamlit App
To make the model accessible, I built a Streamlit dashboard where users can:
-	Input supermarket features (e.g., number of customers, basket size, promotions).
-	Instantly see predicted total sales.
-	Explore SHAP visualizations that explain the prediction in plain language.
This turns a technical model into a business decision tool that managers can use daily.

 ## Key Takeaways
-	Data is powerful when transformed into actionable insights.
-	Machine learning pipelines ensure reproducibility and scalability.
-	Model interpretability is just as important as accuracy — stakeholders need to trust predictions.
-	Deploying with Streamlit bridges the gap between technical work and real world usability.

## Why This Matters
Sales prediction models empower supermarkets to:
-	Forecast demand more accurately.
-	Optimize staffing and inventory.
-	Tailor promotions to maximize impact.
-	Enhance customer satisfaction by ensuring product availability.
In a world where margins are tight, predictive analytics can be the difference between thriving and merely surviving.

## Final Thoughts
This project reflects my passion for data science, machine learning, and practical deployment. By combining technical rigor with business context, I created a tool that not only predicts sales but also explains them in a way that decision makers can trust.
