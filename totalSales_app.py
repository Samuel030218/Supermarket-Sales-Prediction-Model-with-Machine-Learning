import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Cache dataset loading
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\Samuel\Desktop\SupermarketSales_Prediction\SuperMarket Analysis.csv")

    # If Month column is missing, derive it from Date
    if "Month" not in df.columns and "Date" in df.columns:
        df["Month"] = pd.to_datetime(df["Date"]).dt.month_name()

    # If DayOfWeek column is missing, derive it from Date
    if "DayOfWeek" not in df.columns and "Date" in df.columns:
        df["DayOfWeek"] = pd.to_datetime(df["Date"]).dt.day_name()

    # If Hour column is missing, derive it from Time
    if "Hour" not in df.columns and "Time" in df.columns:
        df["Hour"] = pd.to_datetime(df["Time"]).dt.hour

    return df

data = load_data()

# Try to load model safely
try:
    model = joblib.load("Total_Sales_model.pkl")
except Exception as e:
    st.error(f"Model could not be loaded. Please check scikit-learn version. Error: {e}")
    st.stop()

st.title("🛒 Supermarket Total Sales Prediction")

st.sidebar.header("Input Features")

# Sidebar inputs using unique values from dataset
branch = st.sidebar.selectbox("Branch", sorted(data["Branch"].unique()))
month = st.sidebar.selectbox("Month", sorted(data["Month"].unique()))
payment = st.sidebar.selectbox("Payment Method", sorted(data["Payment"].unique()))
city = st.sidebar.selectbox("City", sorted(data["City"].unique()))
gender = st.sidebar.selectbox("Gender", sorted(data["Gender"].unique()))
quantity = st.sidebar.number_input("Quantity", int(data["Quantity"].min()), int(data["Quantity"].max()), int(data["Quantity"].mean()))
unit_price = st.sidebar.number_input("Unit Price ($)", float(data["Unit price"].min()), float(data["Unit price"].max()), float(data["Unit price"].mean()))
customer_type = st.sidebar.selectbox("Customer Type", sorted(data["Customer type"].unique()))
day_of_week = st.sidebar.selectbox("Day of Week", sorted(data["DayOfWeek"].unique()))
hour = st.sidebar.slider("Hour of Purchase", int(data["Hour"].min()), int(data["Hour"].max()), int(data["Hour"].mean()))
product_line = st.sidebar.selectbox("Product Line", sorted(data["Product line"].unique()))



# Create input dataframe with all required columns
input_data = pd.DataFrame({
    "Branch": [branch],
    "Month": [month],
    "Payment": [payment],
    "City": [city],
    "Gender": [gender],
    "Quantity": [quantity],
    "Unit price": [unit_price],
    "Customer type": [customer_type],
    "DayOfWeek": [day_of_week],
    "Hour": [hour],
    "Product line": [product_line]
})

if st.button("Predict Total Sales"):
    prediction = model.predict(input_data)
    predicted_sales = prediction[0]
    st.success(f"Predicted Total Sales: ${predicted_sales:,.2f}")

    
    st.subheader("SHAP Explanation")
    try:
        # Separate preprocessing and model
        preprocessor = model.named_steps['prep']
        final_model = model.named_steps['model']

        # Transform input data
        X_transformed = preprocessor.transform(input_data)

        # SHAP explanation for tree-based model
        explainer = shap.TreeExplainer(final_model)
        shap_values = explainer.shap_values(X_transformed)

        st.write("Feature impact on this prediction:")
        fig, ax = plt.subplots()
        shap.summary_plot(shap_values, X_transformed, show=False)
        st.pyplot(fig)

    except Exception as e:
        st.warning(f"SHAP explanation not available: {e}")
