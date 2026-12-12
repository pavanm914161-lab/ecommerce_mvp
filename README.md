# E-Commerce Order Cancellation & Inventory Analytics MVP

An interactive data science and predictive analytics web application built with Python and Streamlit to analyze e-commerce order trends, track inventory levels, and predict order cancellations.

## Key Features
* *Order & Sales Analytics:* Explores historical order patterns, fulfillment status, and revenue trends.
* *Inventory Monitoring:* Tracks stock levels and product availability using processed inventory records.
* *Cancellation Risk Prediction:* Uses a trained machine learning model (cancel_model.joblib) to estimate order cancellation probability in real time.

## Project Structure
* prep.py — Data cleaning, preprocessing, and feature engineering script that outputs optimized Parquet datasets.
* app.py — Interactive Streamlit web dashboard for data visualization and live cancellation prediction.
* cancel_model.joblib — Serialized machine learning model trained for order cancellation classification.
* clean_orders.parquet — Cleaned order records dataset.
* clean_inventory.parquet — Cleaned product inventory dataset.

## Tech Stack
* *Language:* Python
* *Web App:* Streamlit
* *Data Processing:* Pandas, PyArrow
* *Machine Learning:* Scikit-Learn, Joblib

## How to Run Locally

1. *Clone the repository:*
   ```bash
   git clone [https://github.com/pavanm914161-lab/ecommerce_mvp.git](https://github.com/pavanm914161-lab/ecommerce_mvp.git)
   cd ecommerce_mvp
