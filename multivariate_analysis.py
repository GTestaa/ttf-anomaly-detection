# pip install influxdb-client pandas numpy scikit-learn python-dotenv

import os
import pandas as pd
import numpy as np
from influxdb_client import InfluxDBClient
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
from dotenv import load_dotenv

warnings.filterwarnings('ignore')

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# Configuration - Load from environment variables
# ============================================================================
# All connection parameters via api token (loaded from .env)
URL = os.getenv("INFLUXDB_URL")
ORG = os.getenv("INFLUXDB_ORG")
TOKEN = os.getenv("INFLUXDB_TOKEN")
BUCKET = os.getenv("INFLUXDB_BUCKET")

# Dynamic parameters
MEASUREMENT = os.getenv("INFLUXDB_MEASUREMENT")
ROOM = os.getenv("LOCATION")

# Validate required credentials
if not all([TOKEN, URL, ORG, BUCKET, MEASUREMENT, ROOM]):
    raise ValueError("Missing required environment variables. Please set all values in .env file")                    

#Flux query 
flux = f'''
from(bucket: "{BUCKET}")
  |> range(start: -1h)
  |> filter(fn: (r) => r._measurement == "{MEASUREMENT}")
  |> filter(fn: (r) =>
      r._field == "Current" or
      r._field == "Flow" or
      r._field == "Humidity" or
      r._field == "Lux_Value" or
      r._field == "Pressure" or
      r._field == "Temperature" or
      r._field == "Totaliser" or
      r._field == "Unbalance" or
      r._field == "a_Peak_Time" or
      r._field == "a_RMS_Freq" or
      r._field == "v_RMS_Freq"
  )
  |> filter(fn: (r) => r.location == "{ROOM}")
  |> aggregateWindow(every: 10s, fn: mean, createEmpty: false)
  |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
  |> sort(columns: ["_time"])
'''

# HTTP request to get data from InfluxDBv2
with InfluxDBClient(url=URL, token=TOKEN, org=ORG) as client:
    df = client.query_api().query_data_frame(flux)

# If query returns multiple tables merge into single DataFrame
if isinstance(df, list):
    df = pd.concat(df, ignore_index=True)

# ============================================================================
# STEP 0: DEBUG - Initial Data Inspection
# ============================================================================
print("DataFrame shape:", df.shape)
print("Available columns:", df.columns.tolist())
print("\nFirst few rows:")
print(df.head())

# Check what is empty in dataframe
if df.empty:
    print("\nERROR: No data returned from InfluxDB!")
    print("Check that:")
    print(f"  - Measurement '{MEASUREMENT}' exists")
    print(f"  - Location '{ROOM}' has data")
    print("  - Data exists in the time range (last 1 hour)")
    exit(1)

# Check if '_time' column exists
if "_time" not in df.columns:
    print("\nERROR: '_time' column not found!")
    print("Available columns:", df.columns.tolist())
    exit(1)


# ============================================================================
# STEP 1: Data Preprocessing
# ============================================================================

# Pivoted data is now in wide format: rows = timestamps, columns = sensor readings
df = df.sort_values("_time")

# Preserve metadata columns if they exist
metadata_cols = {}
for col in ['sensor', 'sensor_id']:
    if col in df.columns:
        metadata_cols[col] = df.groupby('_time')[col].first()

df = df.set_index("_time") # set time as index

# Keep only sensor columns you care about
sensor_cols = [
    "Current", "Flow", "Humidity", "Lux_Value",
    "Pressure", "Temperature", "Totaliser", "Unbalance",
    "a_Peak_Time", "a_RMS_Freq", "v_RMS_Freq"
]
sensor_cols = [c for c in sensor_cols if c in df.columns]

# Aggregate by timestamp - group by time and take mean where timestamps overlap
df_agg = df[sensor_cols].groupby(level=0).mean()
df = df_agg.astype(float)

print(f"\nAggregated data shape: {df.shape}")
print(f"Time range: {df.index.min()} to {df.index.max()}")
print(f"Available sensors: {sensor_cols}\n")


# ============================================================================
# STEP 2: Missing Data Handling
# ============================================================================

#If any missing data fill/interpolate 
print("Handling missing data...")
# Forward fill for short gaps (up to 5 timestamps = 50 seconds)
df_filled = df.fillna(method='ffill', limit=5)

# Then use linear interpolation for remaining gaps
df_filled = df_filled.interpolate(method='linear', limit_direction='both')

# Drop rows with remaining NaNs (likely at the start/end)
initial_rows = len(df_filled)
df_filled = df_filled.dropna()
print(f"Dropped {initial_rows - len(df_filled)} rows with insufficient data")
print(f"Final data shape: {df_filled.shape}\n")

if len(df_filled) < 50:
    print("ERROR: Insufficient data for analysis (need at least 50 timestamps)")
    exit(1)

# ============================================================================
# STEP 3: Feature Engineering
# ============================================================================

print("Engineering features...")
features = pd.DataFrame(index=df_filled.index) 

''' 
Rolling window should be changed based on desired data view:
- smaller window = to view sensitive to short-term changes. i.e transient anomalies (20-30 seconds)
- medium window = to view room/system level changes for most IoT data i.e normal behaviour (100-200 seconds)
- larger window = to view long-term trends and seasonal patterns. i.e trend monitoring and degradation detection (8-12 minutes)
'''
ROLLING_WINDOW = 12  # 120 seconds (12 × 10s)
# can implement feature specific windows for more a detailed view

for col in sensor_cols:
    # 1. Raw sensor value
    features[f'{col}_raw'] = df_filled[col]
    
    # 2. Rolling mean of sensor value
    features[f'{col}_rolling_mean'] = df_filled[col].rolling(
        window=ROLLING_WINDOW, min_periods=1
    ).mean()
    
    # 3. Rolling standard deviation (volatility)
    features[f'{col}_rolling_std'] = df_filled[col].rolling(
        window=ROLLING_WINDOW, min_periods=1
    ).std()
    
    # 4. First difference (rate of change)
    features[f'{col}_diff'] = df_filled[col].diff()

# FUTURE WORK: Implement interaction features between sensors i.e v_RMS_Freq and (air)flow sensors 

# Drop first few rows where rolling/diff features may be incomplete
features = features.iloc[ROLLING_WINDOW:]
print(f"Feature matrix shape: {features.shape}")
print(f"Total features: {len(features.columns)}\n")

# remove any NaN/inf from feature engineering
features = features.replace([np.inf, -np.inf], np.nan)
features = features.fillna(method='ffill').fillna(method='bfill')
features = features.dropna()

if len(features) < 20:
    print("ERROR: Insufficient data after feature engineering")
    exit(1)

# ============================================================================
# STEP 4: Train Isolation Forest Model
# ============================================================================

print("Training Isolation Forest model...")

# standardises and scales features to mean=0, std=1 beacuse all features must contribute equally and no single feature dominates due to scale (totaliser would dominate otherwise)
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Train Isolation Forest
'''
An Isolaion Forest is an unsupervised learning algorithm effective for anomaly detection in high-dimensional data.
Because the data distribution is not uniform, most data points lie in a dense central region, with fewer points in the tails.

The random split divides the data into two subsets, and the point follows the branch it belongs to. This process repeats recursively until the point is isolated.

Points in dense regions require many splits to isolate, resulting in deeper trees, while points in sparse regions require fewer splits and result in shallower trees.

For each point, the isolation depth is averaged across many random trees. This average depth is then normalised by the expected path length of a random binary tree of the same sample size.

A monotonic transformation is applied, producing a single anomaly score for that point, where higher scores indicate faster isolation and greater anomaly.


Isolation Forest parameters can be tuned based on data characteristics:
- n_estimators: More trees = better coverage but slower. 100-300 is typical
- contamination: Set to expected anomaly fraction (e.g., 0.01 for 1%) or 'auto' to estimate from data
- random_state: For reproducibility
- n_jobs: Use -1 to utilize all CPU cores for faster training
'''
iso_forest = IsolationForest(
    n_estimators=100,
    contamination='auto',
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(features_scaled)

# Get anomaly scores (negative scores = anomalies)
anomaly_scores_raw = iso_forest.score_samples(features_scaled)

# Convert to positive scale (higher = more anomalous)
anomaly_scores = -anomaly_scores_raw
# print (f"anomaly score: {anomaly_scores}") # anomaly scores for each timestamp

print(f"Anomaly score range: [{anomaly_scores.min():.4f}, {anomaly_scores.max():.4f}]")

# ============================================================================
# STEP 5: Post-Processing and Anomaly Flagging
# ============================================================================

#Use Statistical deviation to identify and explain anomalies
print("\nPost-processing anomaly scores...")

# Create results dataframe
results = pd.DataFrame(index=features.index)
results['anomaly_score'] = anomaly_scores

# Smooth scores as care about event not point with rolling median (window = 3 timestamps = 30 seconds)
results['anomaly_score_smoothed'] = results['anomaly_score'].rolling(
    window=3, center=True, min_periods=1
).median()

# Flag anomalies using 99.5th percentile threshold
threshold = np.percentile(results['anomaly_score_smoothed'], 99.5)
results['is_anomaly'] = (results['anomaly_score_smoothed'] > threshold).astype(int)

# Calculate statistics
num_anomalies = results['is_anomaly'].sum()
anomaly_rate = (num_anomalies / len(results)) * 100

print(f"Anomaly threshold: {threshold:.4f}")
print(f"Detected anomalies: {num_anomalies} ({anomaly_rate:.2f}%)")

# ============================================================================
# STEP 6: Feature Contribution Analysis
# ============================================================================

print("\nAnalyzing feature contributions for anomalies...")
# For each anomaly, identify top contributing features
if num_anomalies > 0:
    # Get only the actual flagged anomalies (those exceeding threshold)
    actual_anomalies = results[results['is_anomaly'] == 1].sort_values('anomaly_score_smoothed', ascending=False)
    
    print(f"\nDetected anomalous timestamps (exceeding threshold {threshold:.4f}):")
    
    for idx, (timestamp, row) in enumerate(actual_anomalies.iterrows(), 1):
        print(f"\n{idx}. Time: {timestamp}")
        
        # Display metadata if available
        for meta_name, meta_series in metadata_cols.items():
            if timestamp in meta_series.index:
                print(f"   {meta_name}: {meta_series.loc[timestamp]}")
        
        print(f"   Anomaly score (smoothed): {row['anomaly_score_smoothed']:.4f}")
        print(f"   Anomaly score (raw): {row['anomaly_score']:.4f}")
        
        # Get feature values at this timestamp
        feature_values = features.loc[timestamp]
        
        # Find features with highest deviation from mean
        feature_deviations = (feature_values - features.mean()) / (features.std() + 1e-6)
        top_features = feature_deviations.abs().nlargest(5)
        
        print(f"   Top contributing features:")
        for feat_name, deviation in top_features.items():
            actual_value = feature_values[feat_name]
            mean_value = features[feat_name].mean()
            print(f"     - {feat_name}: {actual_value:.3f} (mean: {mean_value:.3f}, deviation: {deviation:.2f}σ)")

# ============================================================================
# STEP 7: Save Results
# ============================================================================

print("\nSaving results...")
# Combine original data with anomaly scores
output = df_filled.loc[results.index].copy()
output['anomaly_score'] = results['anomaly_score']
output['anomaly_score_smoothed'] = results['anomaly_score_smoothed']
output['is_anomaly'] = results['is_anomaly']

# Save to CSV
output_file = "sensor_anomaly_detection_results.csv"
output.to_csv(output_file)
print(f"Results saved to: {output_file}")

# Save only anomalies
if num_anomalies > 0:
    anomalies_file = "detected_anomalies.csv"
    output[output['is_anomaly'] == 1].to_csv(anomalies_file)
    print(f"Anomalies saved to: {anomalies_file}")

# Save feature matrix for further analysis
features_file = "engineered_features.csv"
features.to_csv(features_file)
print(f"Features saved to: {features_file}")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print(f"Total timestamps analyzed: {len(results)}")
print(f"Anomalies detected: {num_anomalies} ({anomaly_rate:.2f}%)")
print(f"Anomaly threshold (99.5th percentile): {threshold:.4f}")
print(f"Features used: {len(features.columns)}")
print("="*60)