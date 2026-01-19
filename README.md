# IoT Sensor Anomaly Detection

Multivariate time-series anomaly detection system for IoT sensor data using Isolation Forest machine learning algorithm. Connects to InfluxDB for real-time data analysis and identifies anomalous behavior across multiple sensor streams.

## Features

- **Multivariate Analysis**: Analyzes 11+ sensor types simultaneously
- **Real-time Detection**: Processes live data from InfluxDB
- **Feature Engineering**: Generates 44+ features including rolling statistics and rate of change
- **Explainable Results**: Identifies which sensors contribute most to each anomaly
- **Configurable Sensitivity**: Adjustable rolling windows and contamination thresholds

## Sensor Types Analyzed

- Electrical: Current, Unbalance, v_RMS_Freq, a_RMS_Freq, a_Peak_Time
- Environmental: Temperature, Humidity, Pressure, Lux_Value
- Flow Monitoring: Flow, Totaliser

## Installation

### Prerequisites

- Python 3.8+
- InfluxDB v2.x instance with sensor data
- Access token for InfluxDB

### Setup

1. Clone the repository:
```bash
git clone <your-repo-url>
cd TTF
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your credentials
```

## Configuration

Edit `.env` file with your InfluxDB connection details:

```env
INFLUXDB_URL=http://your-influx-server:8086
INFLUXDB_ORG=your-organization
INFLUXDB_TOKEN=your-access-token
INFLUXDB_BUCKET=your-bucket-name
INFLUXDB_MEASUREMENT=your-measurement-name
LOCATION=your-location-filter
```

### Analysis Parameters

Adjust in the script:
- `ROLLING_WINDOW`: Sensitivity window (default: 12 = 120 seconds)
  - Small (2-3): Transient anomalies (20-30 seconds)
  - Medium (10-20): Room/system level changes (100-200 seconds)
  - Large (48-72): Long-term trends (8-12 minutes)
- `contamination`: Expected anomaly rate (default: 'auto')
- `threshold_percentile`: Anomaly threshold (default: 99.5th percentile)

## Usage

### Basic Anomaly Detection

```bash
python multivariate_analysis.py
```

### Output Files

The script generates three CSV files:

1. `sensor_anomaly_detection_results.csv` - Full results with anomaly scores
2. `detected_anomalies.csv` - Only flagged anomalies
3. `engineered_features.csv` - Feature matrix for further analysis

### Understanding Results

Each anomaly displays:
- **Timestamp**: When the anomaly occurred
- **Anomaly Score**: Raw and smoothed scores (higher = more anomalous)
- **Top Contributing Features**: Sensors with highest statistical deviation
- **Deviation (σ)**: Standard deviations from mean behavior

Example output:
```
1. Time: 2026-01-19 12:56:10+00:00
   Anomaly score (smoothed): 0.5176
   Anomaly score (raw): 0.5276
   Top contributing features:
     - Lux_Value_rolling_std: 6.112 (mean: 1.517, deviation: 4.10σ)
     - Current_rolling_std: 0.012 (mean: 0.003, deviation: 4.10σ)
```

## Algorithm Details

### Isolation Forest

The system uses scikit-learn's Isolation Forest, an unsupervised learning algorithm that:

1. **Isolates points** through random recursive partitioning
2. **Measures depth** required to isolate each point
3. **Scores anomalies** - points in sparse regions require fewer splits
4. **Normalizes scores** using expected path length

### Feature Engineering

For each sensor, generates:
- **Raw values**: Original sensor readings
- **Rolling mean**: Smoothed trend (window size configurable)
- **Rolling std**: Volatility/stability measure
- **First difference**: Rate of change between timestamps

### Post-Processing

- **Smoothing**: 3-timestamp rolling median to focus on events vs. single points
- **Thresholding**: 99.5th percentile of smoothed scores
- **Deviation analysis**: Statistical significance of each feature

## Project Structure

```
TTF/
├── multivariate_analysis.py     # Anomaly detection script
├── .env.example                 # Example configuration
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── .gitignore                   # Git ignore rules
```

## Troubleshooting

### No data returned from InfluxDB
- Verify measurement name and location filter
- Check time range has data (`range(start: -1h)`)
- Confirm InfluxDB credentials and network access

### Insufficient data errors
- Minimum 50 timestamps required
- Check for missing sensor data in time range
- Verify sensors are actively reporting

### High false positive rate
- Increase `ROLLING_WINDOW` for less sensitivity
- Adjust threshold percentile (99.5 → 99.9)
- Review `contamination` parameter

## Future Enhancements

- [ ] Implement sensor interaction features (cross-correlation)
- [ ] Add feature-specific rolling windows
- [ ] Support for multiple locations simultaneously
- [ ] Real-time alerting integration
- [ ] Historical trend analysis
- [ ] Automated threshold tuning

## License

Proprietary - © THALES UK. All rights reserved.

## Contributors

Giorgio Testa

## Support

For issues or questions, please open an issue in the GitHub repository.
