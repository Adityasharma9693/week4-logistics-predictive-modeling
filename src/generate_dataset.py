import numpy as np
import pandas as pd

np.random.seed(42)
n = 1200

distance = np.clip(np.random.gamma(2.2, 90, n) + 10, 10, 600)
weight = np.clip(np.random.lognormal(3.0, 0.55, n), 2, 300)
traffic = np.random.choice(["Low", "Medium", "High"], n, p=[.35, .45, .20])
weather = np.random.choice(["Clear", "Rain", "Storm"], n, p=[.70, .23, .07])
vehicle = np.random.choice(["Van", "Truck", "Heavy Truck"], n, p=[.35, .45, .20])
priority = np.random.choice(["Standard", "Express"], n, p=[.78, .22])
stops = np.random.poisson(3, n) + 1
warehouse = np.random.uniform(35, 100, n)
weekday = np.random.choice(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], n)

traffic_effect = {"Low": 0, "Medium": 12, "High": 28}
weather_effect = {"Clear": 0, "Rain": 14, "Storm": 30}
vehicle_effect = {"Van": 6, "Truck": 2, "Heavy Truck": 0}
priority_effect = {"Standard": 10, "Express": -5}

delivery = (
    18 + .105 * distance + .065 * weight
    + np.array([traffic_effect[x] for x in traffic])
    + np.array([weather_effect[x] for x in weather])
    + np.array([vehicle_effect[x] for x in vehicle])
    + np.array([priority_effect[x] for x in priority])
    + 4.2 * stops + .22 * warehouse
    + np.random.normal(0, 10, n)
)
delivery = np.clip(delivery, 20, None)

df = pd.DataFrame({
    "Distance_km": distance.round(1),
    "Shipment_Weight_kg": weight.round(1),
    "Traffic_Level": traffic,
    "Weather": weather,
    "Vehicle_Type": vehicle,
    "Priority": priority,
    "Number_of_Stops": stops,
    "Warehouse_Load_pct": warehouse.round(1),
    "Weekday": weekday,
    "Delivery_Time_min": delivery.round(1)
})

df.to_csv("data/simulated_logistics_dataset.csv", index=False)
print("Created data/simulated_logistics_dataset.csv")
