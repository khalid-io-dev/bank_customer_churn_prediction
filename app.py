import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml.pipeline import PipelineModel
from pyspark.sql import Row

# ----------------------------
# 1) Initialize Spark session
# ----------------------------
spark = SparkSession.builder \
    .appName("CustomerChurnPrediction") \
    .getOrCreate()

# ----------------------------
# 2) Load the trained model
# ----------------------------
model_save_path = "/tmp/spark_ml_best_model"
pipeline_model = PipelineModel.load(model_save_path)

# ----------------------------
# 3) Streamlit UI
# ----------------------------
st.title("Customer Churn Prediction")

st.write("Enter customer details:")

credit_score = st.number_input("Credit Score", min_value=0, max_value=1000, value=600)
geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=18, max_value=100, value=35)
tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=3)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
num_products = st.number_input("Number of Products", min_value=1, max_value=10, value=2)
has_cr_card = st.selectbox("Has Credit Card?", [0, 1])
is_active_member = st.selectbox("Is Active Member?", [0, 1])
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

# ----------------------------
# 4) Create Spark DataFrame for prediction
# ----------------------------
input_df = spark.createDataFrame([Row(
    CreditScore=int(credit_score),
    Geography=geography,
    Gender=gender,
    Age=int(age),
    Tenure=int(tenure),
    Balance=float(balance),
    NumOfProducts=int(num_products),
    HasCrCard=int(has_cr_card),
    IsActiveMember=int(is_active_member),
    EstimatedSalary=float(estimated_salary)
)])

# ----------------------------
# 5) Predict churn
# ----------------------------
prediction = pipeline_model.transform(input_df).collect()[0]
pred_label = int(prediction['prediction'])
probability = prediction['probability'][1]  # probability of Exited=1

st.write(f"Predicted Churn: **{pred_label}**")
st.write(f"Probability of Churn: **{probability:.2%}**")
