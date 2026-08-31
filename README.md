# Predictive Modeling and Optimization in Logistics Systems

## Week 4 Task

A Python-based logistics analytics project that predicts shipment delivery time and uses predictive insights to propose operational optimization strategies.

### Project Objectives
- Simulate a realistic logistics shipment dataset.
- Predict delivery time using machine learning.
- Compare Linear Regression and Random Forest Regression.
- Evaluate models using MAE, RMSE, and R².
- Validate the model with cross-validation.
- Tune Random Forest hyperparameters with GridSearchCV.
- Demonstrate a prediction-driven logistics optimization scenario.
- Document actionable recommendations for route planning, dispatch, warehouse load balancing, and resource allocation.

## Dataset

The project uses a simulated dataset containing **1,200 shipment records**.

| Feature | Description |
|---|---|
| Distance_km | Shipment travel distance |
| Shipment_Weight_kg | Shipment weight |
| Traffic_Level | Low, Medium, or High |
| Weather | Clear, Rain, or Storm |
| Vehicle_Type | Van, Truck, or Heavy Truck |
| Priority | Standard or Express |
| Number_of_Stops | Number of delivery stops |
| Warehouse_Load_pct | Warehouse utilization/load |
| Weekday | Day of the week |
| Delivery_Time_min | Target variable: delivery time in minutes |

> The dataset is simulated for academic purposes and does not represent real company data.

## Models

### 1. Linear Regression
Used as an interpretable baseline.

### 2. Random Forest Regression
Used as the primary nonlinear ensemble model because logistics delivery time can depend on interactions between distance, traffic, weather, stops, vehicle type, and warehouse conditions.

### 3. Hyperparameter Tuning
GridSearchCV evaluates combinations of:
- Number of trees
- Maximum tree depth
- Minimum samples per leaf

## Evaluation

The project uses:
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **R²** — Coefficient of Determination
- **5-fold Cross-Validation**

The tuned Random Forest achieved approximately:

| Metric | Test Result |
|---|---:|
| MAE | 9.53 minutes |
| RMSE | 11.79 minutes |
| R² | 0.751 |

These results are based on simulated data and should not be interpreted as real-world production performance.

## Optimization Strategy

The prediction model is converted into operational decisions:

1. Flag shipments with high predicted delivery times.
2. Reduce unnecessary delivery stops through route consolidation.
3. Balance warehouse dispatch loads.
4. Mitigate high-traffic exposure through route or time-window changes.
5. Add weather-based buffers and proactive customer notifications.
6. Match vehicle type to shipment requirements.
7. Monitor KPIs and retrain the model when operating conditions change.

### Decision Flow

```text
Shipment Data
     ↓
Data Preprocessing
     ↓
Delivery-Time Prediction
     ↓
High-Risk Shipment Detection
     ↓
Route / Dispatch Optimization
     ↓
Execution
     ↓
KPI Monitoring
     ↓
Model Retraining
```

## Repository Structure

```text
week4-logistics-predictive-modeling/
│
├── data/
│   └── simulated_logistics_dataset.csv
│
├── src/
│   ├── generate_dataset.py
│   └── predictive_model.py
│
├── notebooks/
│   └── Week4_Logistics_Predictive_Modeling.ipynb
│
├── outputs/
│   ├── model_performance.png
│   ├── actual_vs_predicted.png
│   ├── optimization_impact.png
│   └── traffic_impact.png
│
├── reports/
│   └── Week_4_Predictive_Modeling_Optimization_Logistics.docx
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/YOUR-USERNAME/week4-logistics-predictive-modeling.git
cd week4-logistics-predictive-modeling
pip install -r requirements.txt
```

## Run the Project

```bash
python src/generate_dataset.py
python src/predictive_model.py
```

For the notebook:

```bash
jupyter notebook
```

Open:

```text
notebooks/Week4_Logistics_Predictive_Modeling.ipynb
```

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- python-docx

## Academic Note

This repository was prepared as a Week 4 academic project demonstrating predictive modeling and optimization concepts in logistics systems. The optimization cost scenario is illustrative and should be replaced with actual operational cost data for production use.
