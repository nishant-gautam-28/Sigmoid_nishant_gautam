import pandas as pd
import numpy as np


def build_features(hour_path: str = 'hour.csv', day_path: str = 'day.csv') -> pd.DataFrame:
    """
    Cleans data quality anomalies and engineers domain, cyclical, and lag
    features for hourly bike-sharing demand modeling.
    """
    hour = pd.read_csv(hour_path)
    day = pd.read_csv(day_path)

    df = hour.copy()
    df['dteday'] = pd.to_datetime(df['dteday'])
    df = df.sort_values(['dteday', 'hr']).reset_index(drop=True)

    # 1. Data Quality Flags & Sensor Imputation
    df['is_zero_hum_anomaly'] = (df['hum'] == 0).astype(int)
    df['hum_clean'] = df['hum'].replace(0, np.nan).interpolate(method='linear').bfill()
    df['is_zero_wind'] = (df['windspeed'] == 0).astype(int)

    # 2. Denormalized Physical Weather & Thermal Comfort Features 
    df['temp_c'] = df['temp'] * 41.0
    df['atemp_c'] = df['atemp'] * 50.0
    df['hum_pct'] = df['hum_clean'] * 100.0
    df['wind_kmh'] = df['windspeed'] * 67.0
    df['temp_feel_gap'] = df['atemp_c'] - df['temp_c']
    df['discomfort_index'] = (
        0.81 * df['temp_c'] + 0.01 * df['hum_pct'] * (0.99 * df['temp_c'] - 14.3) + 46.3
    )
    df['is_ideal_weather'] = (
        (df['weathersit'] == 1) & (df['temp_c'].between(18, 30)) & (df['hum_pct'] < 75)
    ).astype(int)

    # 3. Cyclical Time Encodings & Behavioral Regime Flags
    df['hr_sin'] = np.sin(2 * np.pi * df['hr'] / 24.0)
    df['hr_cos'] = np.cos(2 * np.pi * df['hr'] / 24.0)
    df['mnth_sin'] = np.sin(2 * np.pi * df['mnth'] / 12.0)
    df['mnth_cos'] = np.cos(2 * np.pi * df['mnth'] / 12.0)
    df['dow_sin'] = np.sin(2 * np.pi * df['weekday'] / 7.0)
    df['dow_cos'] = np.cos(2 * np.pi * df['weekday'] / 7.0)

    df['is_commute_peak'] = ((df['workingday'] == 1) & (df['hr'].isin([7, 8, 9, 17, 18, 19]))).astype(int)
    df['is_am_commute'] = ((df['workingday'] == 1) & (df['hr'].isin([7, 8, 9]))).astype(int)
    df['is_pm_commute'] = ((df['workingday'] == 1) & (df['hr'].isin([17, 18, 19]))).astype(int)
    df['is_leisure_peak'] = ((df['workingday'] == 0) & (df['hr'].between(10, 17))).astype(int)
    df['is_night_low'] = (df['hr'].between(0, 5)).astype(int)

    # 4. Past Demand Lags & Rolling Averages (on sorted rows)
    df['cnt_lag_1h'] = df['cnt'].shift(1)
    df['cnt_lag_2h'] = df['cnt'].shift(2)
    df['cnt_lag_24h'] = df['cnt'].shift(24)
    df['cnt_lag_168h'] = df['cnt'].shift(168)
    df['cnt_roll_3h_mean'] = df['cnt'].shift(1).rolling(3, min_periods=1).mean()
    df['cnt_roll_24h_mean'] = df['cnt'].shift(1).rolling(24, min_periods=1).mean()

    # 5. Previous-Day Operational Skewness (lagged by 1 day)
    daily_stats = df.groupby('dteday').agg(
        daily_cnt=('cnt', 'sum'),
        daily_peak_hr_cnt=('cnt', 'max'),
        daily_mean_hr_cnt=('cnt', 'mean'),
        daily_casual_share=('casual', lambda s: s.sum() / df.loc[s.index, 'cnt'].sum()),
    ).reset_index()
    daily_stats['peak_to_mean_ratio'] = (
        daily_stats['daily_peak_hr_cnt'] / daily_stats['daily_mean_hr_cnt']
    )
    daily_stats['prev_day_peak_to_mean'] = daily_stats['peak_to_mean_ratio'].shift(1)
    daily_stats['prev_day_casual_share'] = daily_stats['daily_casual_share'].shift(1)

    obs = df.merge(
        daily_stats[['dteday', 'prev_day_peak_to_mean', 'prev_day_casual_share']],
        on='dteday',
        how='left',
    )
    return obs


if __name__ == '__main__':
    featured_df = build_features()
    print(f"Engineered dataset shape: {featured_df.shape}")
    featured_df.to_csv('hour_featured.csv', index=False)
    print("Saved hour_featured.csv successfully.")


