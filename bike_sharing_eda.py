import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load datasets
day = pd.read_csv('day.csv')
hour = pd.read_csv('hour.csv')

print("=== 1. SHAPE & COLUMNS ===")
print(f"day.csv shape: {day.shape}")
print(f"hour.csv shape: {hour.shape}")

# 2. Data Quality Checks
print("\n=== 2. MISSING VALUES & DUPLICATES ===")
print("Missing values in day.csv:\n", day.isnull().sum()[day.isnull().sum() > 0])
print("Missing values in hour.csv:\n", hour.isnull().sum()[hour.isnull().sum() > 0])
print("Duplicate instant keys (day / hour):", day['instant'].duplicated().sum(), "/", hour['instant'].duplicated().sum())
print("Duplicate (dteday, hr) pairs in hour.csv:", hour.duplicated(subset=['dteday', 'hr']).sum())

# 3. Rollup & Internal Consistency Checks
print("\n=== 3. CONSISTENCY & ROLLUP CHECKS ===")
day_sum_check = (day['cnt'] == day['casual'] + day['registered']).all()
hour_sum_check = (hour['cnt'] == hour['casual'] + hour['registered']).all()
print(f"day.csv cnt == casual + registered: {day_sum_check}")
print(f"hour.csv cnt == casual + registered: {hour_sum_check}")

hr_rollup = hour.groupby('dteday')[['casual', 'registered', 'cnt']].sum().reset_index()
merged = day.merge(hr_rollup, on='dteday', suffixes=('_day', '_hr'))
rollup_exact = (merged['cnt_day'] == merged['cnt_hr']).all()
print(f"Exact match between day.csv and hourly sum across all {len(merged)} days: {rollup_exact}")

# 4. Missing Hours & Sensor Anomaly Detection
print("\n=== 4. INCOMPLETE DAYS & SENSOR ANOMALIES ===")
hr_counts = hour.groupby('dteday')['hr'].count()
incomplete_days = hr_counts[hr_counts < 24]
print(f"Days with fewer than 24 hourly records: {len(incomplete_days)} out of {len(hr_counts)}")
print("Sample incomplete days (date: logged hours):\n", incomplete_days.head(10))

zero_hum_hr = hour[hour['hum'] == 0]
print(f"\nHourly rows with humidity == 0.0: {len(zero_hum_hr)} (affecting dates: {zero_hum_hr['dteday'].unique().tolist()})")
print(f"Hourly rows with windspeed == 0.0: {(hour['windspeed'] == 0).sum()}")

# 5. Summary Statistics & Extreme Events
print("\n=== 5. SUMMARY STATISTICS (day.csv) ===")
print(day[['temp', 'atemp', 'hum', 'windspeed', 'casual', 'registered', 'cnt']].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(3))

print("\nLowest 5 Demand Days (Extreme Shocks / Weather Events):")
print(day.nsmallest(5, 'cnt')[['dteday', 'weathersit', 'temp', 'hum', 'windspeed', 'casual', 'registered', 'cnt']])

print("\nHighest 5 Demand Days (Peak Demand):")
print(day.nlargest(5, 'cnt')[['dteday', 'weathersit', 'temp', 'hum', 'windspeed', 'casual', 'registered', 'cnt']])

# 6. Year-over-Year & Workingday Segmentation
print("\n=== 6. DEMAND SEGMENTATION ===")
print("Year-over-Year Mean Daily Rentals (0=2011, 1=2012):")
print(day.groupby('yr')[['casual', 'registered', 'cnt']].mean().round(1))

print("\nWorking Day vs. Non-Working Day Mean Daily Rentals (0=Weekend/Holiday, 1=Working Day):")
print(day.groupby('workingday')[['casual', 'registered', 'cnt']].mean().round(1))

# 7. Hourly Demand Profile (Commuter vs. Leisure)
hourly_profile = hour.groupby(['workingday', 'hr'])[['casual', 'registered', 'cnt']].mean().reset_index()

plt.figure(figsize=(11, 5))
sns.lineplot(
    data=hourly_profile,
    x='hr',
    y='cnt',
    hue='workingday',
    marker='o',
    palette={0: '#e67e22', 1: '#1f77b4'}
)
plt.title('Average Hourly Bike Rentals: Working Days (1) vs. Non-Working Days (0)', fontsize=13, fontweight='bold')
plt.xlabel('Hour of Day (0–23)')
plt.ylabel('Average Rentals per Hour (cnt)')
plt.xticks(range(0, 24))
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title='Working Day', labels=['Non-Working Day (0)', 'Working Day (1)'])
plt.tight_layout()
plt.savefig('hourly_demand_profile.png', dpi=150)
plt.show()
