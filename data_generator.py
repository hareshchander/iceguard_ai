import pandas as pd
import numpy as np
import os

def generate_data(n_samples=10000, seed=42):
    np.random.seed(seed)
    
    # Generate base features
    day_of_year = np.random.randint(1, 366, n_samples)
    
    # Season derivation
    # 1: Winter, 2: Spring, 3: Summer, 4: Autumn
    season = np.zeros(n_samples, dtype=int)
    for i in range(n_samples):
        day = day_of_year[i]
        if day <= 60 or day >= 335: season[i] = 1 # Winter
        elif 61 <= day <= 152: season[i] = 2 # Spring
        elif 153 <= day <= 244: season[i] = 3 # Summer
        else: season[i] = 4 # Autumn

    # Air temperature: colder in winter
    air_temp_base = np.array([
        -10 if s == 1 else 5 if s == 2 else 20 if s == 3 else 5
        for s in season
    ])
    air_temp = air_temp_base + np.random.normal(0, 8, n_samples)
    
    # Water temperature: lags behind air temp, minimum ~0
    water_temp = np.maximum(0.1, (air_temp * 0.2 + 2) + np.random.normal(0, 1, n_samples))
    
    # River flow rate (m3/s): lower in winter/summer, higher in spring
    flow_rate_base = np.array([
        100 if s == 1 else 250 if s == 2 else 120 if s == 3 else 150
        for s in season
    ])
    river_flow_rate = np.maximum(10, flow_rate_base + np.random.normal(0, 30, n_samples))
    
    # Wind speed (m/s)
    wind_speed = np.maximum(0, np.random.normal(5, 3, n_samples))
    
    # Humidity (%)
    humidity = np.clip(np.random.normal(70, 15, n_samples), 10, 100)
    
    # Atmospheric pressure (hPa)
    pressure = np.random.normal(1013, 10, n_samples)
    
    # Historical ice event (Lag feature simulation)
    # Probability increases if air_temp is low
    historical_ice_event = (air_temp < -5).astype(int)
    
    # --- TARGET LOGIC (Physics-based) ---
    # Logit = b0 + b1*air_temp + b2*water_temp + b3*flow + b4*wind + b5*humidity
    # Lower temp -> higher risk (negative coefficients)
    # Lower flow -> higher risk (negative coefficient)
    # Higher wind -> higher risk (positive coefficient)
    
    logit = (
        -0.5 * air_temp +
        -2.0 * water_temp +
        -0.01 * river_flow_rate +
        0.2 * wind_speed +
        0.05 * humidity +
        -5.0 # Bias
    )
    
    # Probability using sigmoid
    prob = 1 / (1 + np.exp(-logit))
    
    # Binary target
    anchor_ice_formation = (np.random.random(n_samples) < prob).astype(int)
    
    df = pd.DataFrame({
        'air_temperature': air_temp,
        'water_temperature': water_temp,
        'river_flow_rate': river_flow_rate,
        'wind_speed': wind_speed,
        'humidity': humidity,
        'atmospheric_pressure': pressure,
        'day_of_year': day_of_year,
        'season': season,
        'historical_ice_event': historical_ice_event,
        'anchor_ice_risk': anchor_ice_formation
    })
    
    return df

if __name__ == "__main__":
    df = generate_data()
    output_path = os.path.join(os.path.dirname(__file__), "anchor_ice_data.csv")
    df.to_csv(output_path, index=False)
    print(f"Generated synthetic dataset with {len(df)} rows at {output_path}")
    print(df['anchor_ice_risk'].value_counts(normalize=True))
