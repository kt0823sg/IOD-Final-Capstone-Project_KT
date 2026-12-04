# Procurement Intelligence Platform

An interactive Streamlit app that uses machine learning on product data to support procurement and supply-chain decisions: estimating price, assigning categories and predicting popularity from catalogue attributes.

Capstone project, Institute of Data (Data Science & AI), May 2026. Author: Katharine Tsang.

## What the app does

| Page | Purpose | Model | Test result |
|---|---|---|---|
| Dashboard | Overview of the 22,002-product catalogue and model performance | – | – |
| Price Predictor | Estimate a product's price from weight, images, text detail and ratings | Random Forest regressor (log price) | R² 0.46 |
| Category Classifier | Suggest one of the top 10 product categories | Random Forest classifier | 81.8% accuracy |
| Popularity Predictor | Predict whether a product will be above the median review count | Gradient Boosting classifier | 64.4% accuracy |
| Data Explorer | Self-service statistics, distributions and correlations for any numeric column | – | – |

Results are measured on a 20% hold-out test set (random_state = 42).

## Data

A cleaned sample of 22,002 products from the EMMa dataset (Stanford), saved as `emma_cleaned.csv`. Features include price, mass, number of images, title and description length, material keywords, average rating and rating count.

## Limitations

This is a proof of concept. Because of memory limits, only the first part of the 6.7 GB EMMa file was read, so the sample is dominated by clothing, textiles and household goods. That is why price and weight are so closely linked here, and why the category classifier faces an easier problem than a real procurement catalogue would. Extracting the full dataset and adding free-text product descriptions to the category classifier are the next steps.

## Run it locally

```
pip install streamlit -r requirements.txt
streamlit run app.py
```

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit
