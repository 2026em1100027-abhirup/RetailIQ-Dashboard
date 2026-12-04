# RetailIQ — Retail Performance Intelligence

An interactive business intelligence dashboard developed
for Assignment 1: From Raw Data to Business Decisions.

## Academic Information

- Institution: BITS Pilani Digital
- Programme: MSc Data Science & Artificial Intelligence
- Course: Data Visualization and Storytelling
- Analysis Period: 2024–2026

## Dashboard Features

- Dynamic financial KPI indicators
- Interactive global filters
- Executive business overview
- Sales trends and seasonality analysis
- Regional performance analysis
- Product portfolio analysis
- Discount effectiveness analysis
- Evidence-based strategic recommendations
- Interactive break-even discount simulator

## Technology Stack

Python, Streamlit, Pandas, NumPy, SciPy and Plotly.

## Installation

pip install -r requirements.txt

## Run Locally

streamlit run app.py

## Data Source

BITS Retail datasets for 2024–2026.

The dashboard uses the cleaned and integrated dataset
generated through the accompanying Jupyter Notebook.

## Financial Conventions

Net Sales = Quantity × Unit Price × (1 - Discount Rate)

Profit = Net Sales - Product Cost - Shipping Cost

Aggregate Profit Margin = Total Profit / Total Net Sales × 100

## Analytical Limitations

The analysis is descriptive rather than causal.
Calculated profit represents transaction-level contribution,
excluding unavailable corporate operating expenses.
