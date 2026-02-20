import pandas as pd
import numpy as np

CSV_PATH      = "CAISOHourlyLoadCSV.csv"
CUTOFF        = pd.Timestamp("2026-02-19 23:59:59")
SPRING_MONTHS = {2, 3, 4, 10, 11}
N_DAYS_TARGET = 31
N_SIM         = 200_000
RNG_SEED      = 42
ORIGIN        = pd.Timestamp("2024-11-01 00:00:00")

def load_data(path: str) -> pd.Series:
    raw = (pd.read_csv(path)
             .assign(Date=lambda d: pd.to_datetime(d["Date"]))
             .assign(Timestamp=lambda d: d["Date"] + pd.to_timedelta(d["Hour"] - 1, unit="h"))
             .drop_duplicates(subset=["Timestamp"])
             .sort_values("Timestamp")
             .set_index("Timestamp"))
    raw = raw.loc[raw.index <= CUTOFF]

    load = (raw["CAISO Load (MW)"]
              .resample("h").mean()
              .interpolate(method="linear"))
    load.name = "load"
    return load

#ADDITIVE DECOMPOSITION
def abs_hour_index(idx: pd.DatetimeIndex) -> np.ndarray:
    return ((idx - ORIGIN).total_seconds() // 3600).astype(int)

def fit_monthly_seasonal(load: pd.Series) -> pd.Series:
    mu = load.mean()
    S_mon = load.groupby(load.index.month).mean() - mu
    return S_mon

def fit_trend(load: pd.Series, S_monthly: pd.Series) -> tuple[float, float]:
    S_t = load.index.to_series().map(lambda ts: float(S_monthly.get(ts.month, 0.0)))
    S_t.index = load.index

    y_deseason = load - S_t
    t = abs_hour_index(load.index).astype(float)

    beta, alpha = np.polyfit(t, y_deseason.values, 1)
    return float(beta), float(alpha)

def fit_diurnal(load: pd.Series,
                beta: float,
                alpha: float,
                S_monthly: pd.Series,
                exclude_month: int | None = None) -> dict:

    t = abs_hour_index(load.index).astype(float)
    T_t = pd.Series(alpha + beta * t, index=load.index)

    S_t = load.index.to_series().map(lambda ts: float(S_monthly.get(ts.month, 0.0)))
    S_t.index = load.index

    resid = load - T_t - S_t

    D_by_month = {}
    months = sorted(load.index.month.unique())
    for m in months:
        if exclude_month is not None and m == exclude_month:
            continue
        m_res = resid[resid.index.month == m]
        D_by_month[m] = m_res.groupby([m_res.index.hour, m_res.index.dayofweek]).mean()

    return D_by_month

def predict_hourly(timestamps: pd.DatetimeIndex,
                   beta: float,
                   alpha: float,
                   S_monthly: pd.Series,
                   D_by_month: dict) -> np.ndarray:

    t = abs_hour_index(timestamps).astype(float)
    T = alpha + beta * t
    S = np.array([float(S_monthly.get(ts.month, 0.0)) for ts in timestamps])

    # D lookup with safe fallback to 0
    D = np.array([
        float(D_by_month.get(ts.month, pd.Series(dtype=float)).get((ts.hour, ts.dayofweek), 0.0))
        for ts in timestamps
    ])

    return T + S + D

def compute_daily_eps(load: pd.Series,
                      beta: float,
                      alpha: float,
                      S_monthly: pd.Series,
                      D_by_month: dict) -> pd.Series:

    L_hat = pd.Series(
        predict_hourly(load.index, beta, alpha, S_monthly, D_by_month),
        index=load.index
    )
    pred_daily = L_hat.resample("D").max()
    act_daily  = load.resample("D").max()
    eps_daily  = (act_daily - pred_daily).dropna()
    return eps_daily

def bootstrap_expected_max(eps_daily: pd.Series,
                           n_days: int,
                           n_sim: int = N_SIM,
                           seed: int = RNG_SEED) -> dict:

    rng = np.random.default_rng(seed)
    sample = eps_daily.values
    if len(sample) < 30:
        raise ValueError("Not enough daily residual samples for stable bootstrap (need >= ~30).")

    draws = rng.choice(sample, size=(n_sim, n_days), replace=True)
    mx = draws.max(axis=1)

    return {
        "E_max": float(mx.mean()),
        "p10": float(np.percentile(mx, 10)),
        "p50": float(np.percentile(mx, 50)),
        "p90": float(np.percentile(mx, 90)),
        "n_sample": int(len(sample))
    }

#BACKTEST (leave-March-out)

def run_backtest(load: pd.Series) -> float:

    print("BACKTEST")
    load_tr = load[load.index.month != 3]

    S_tr = fit_monthly_seasonal(load_tr)
    beta, alpha = fit_trend(load_tr, S_tr)
    D_tr = fit_diurnal(load_tr, beta, alpha, S_tr)

    S_tr.loc[3] = (float(S_tr.get(2, 0.0)) + float(S_tr.get(4, 0.0))) / 2.0

    def interp_D(ts: pd.DatetimeIndex) -> np.ndarray:
        D_feb = D_tr.get(2, pd.Series(dtype=float))
        D_apr = D_tr.get(4, pd.Series(dtype=float))
        out = []
        for t in ts:
            out.append((float(D_feb.get((t.hour, t.dayofweek), 0.0)) +
                        float(D_apr.get((t.hour, t.dayofweek), 0.0))) / 2.0)
        return np.array(out, dtype=float)

    mar25_idx = pd.date_range("2025-03-01", "2025-03-31 23:00", freq="h")
    t_abs = abs_hour_index(mar25_idx).astype(float)
    T = alpha + beta * t_abs
    S = float(S_tr.loc[3])
    D = interp_D(mar25_idx)
    L_hat = T + S + D
    cond_peak = float(L_hat.max())
    cond_peak_ts = mar25_idx[int(L_hat.argmax())]

    eps_daily = compute_daily_eps(load_tr, beta, alpha, S_tr, D_tr)
    mask = eps_daily.index.month.isin(SPRING_MONTHS) & (eps_daily.index.month != 3)
    eps_spring = eps_daily[mask].dropna()

    boot = bootstrap_expected_max(eps_spring, n_days=31)

    pred_Lstar = cond_peak + boot["E_max"]
    actual_Lstar = float(load.loc["2025-03"].max())
    err = pred_Lstar - actual_Lstar
    ape = abs(err) / actual_Lstar

    print(f"\nStage 1 (conditional mean): {cond_peak:,.0f} MW "
          f"(peak at {cond_peak_ts.strftime('%Y-%m-%d')} HE{cond_peak_ts.hour+1})")
    print(f"Stage 2 (bootstrap E[max ε] over 31 days): {boot['E_max']:+,.0f} MW "
          f"[P10 {boot['p10']:+,.0f}, P50 {boot['p50']:+,.0f}, P90 {boot['p90']:+,.0f}] "
          f"(n={boot['n_sample']} daily eps)")
    print(f"\nPredicted L*: {pred_Lstar:,.0f} MW")
    print(f"Actual    L*: {actual_Lstar:,.0f} MW")
    print(f"Error        : {err:+,.0f} MW  (APE {ape*100:.2f}%)\n")

    return ape

# SECTION 5 – FINAL FORECAST (March 2026)
def final_forecast(load: pd.Series) -> dict:

    print("FINAL FORECAST")

    S = fit_monthly_seasonal(load)
    beta, alpha = fit_trend(load, S)
    D = fit_diurnal(load, beta, alpha, S)

    mar26_idx = pd.date_range("2026-03-01", "2026-03-31 23:00", freq="h")
    L_hat = predict_hourly(mar26_idx, beta, alpha, S, D)
    cond_peak = float(L_hat.max())
    cond_peak_ts = mar26_idx[int(L_hat.argmax())]

    daily_cond = pd.Series(L_hat, index=mar26_idx).resample("D").max()
    d_star_day = daily_cond.idxmax()
    day_hours = pd.Series(L_hat, index=mar26_idx).loc[d_star_day.strftime("%Y-%m-%d")]
    d_star_hour_ts = day_hours.idxmax()
    d_star_he = int(d_star_hour_ts.hour + 1)

    eps_daily = compute_daily_eps(load, beta, alpha, S, D)
    mask = eps_daily.index.month.isin(SPRING_MONTHS)
    eps_spring = eps_daily[mask].dropna()

    boot = bootstrap_expected_max(eps_spring, n_days=N_DAYS_TARGET)

    L_star = cond_peak + boot["E_max"]

    print(f"\nStage 1 (conditional mean max_t L̂_t): {cond_peak:,.0f} MW "
          f"(at {cond_peak_ts.strftime('%Y-%m-%d')} HE{cond_peak_ts.hour+1})")

    print(f"Stage 2 (bootstrap E[max ε] over {N_DAYS_TARGET} days): {boot['E_max']:+,.0f} MW "
          f"[P10 {boot['p10']:+,.0f}, P50 {boot['p50']:+,.0f}, P90 {boot['p90']:+,.0f}] "
          f"(n={boot['n_sample']} daily eps)")

    print("\n")
    print(f"1a. Point Forecast (L*): {L_star:,.2f} MW")
    print(f"1b. Forecasted Date (d*): {d_star_day.strftime('%Y-%m-%d')} ({d_star_day.day_name()})")
    print(f"    Forecasted Hour: HE {d_star_he}")

    print("\nUncertainty (conditional peak + bootstrap quantiles):")
    print(f"  P10 scenario: {cond_peak + boot['p10']:,.0f} MW")
    print(f"  P50 scenario: {cond_peak + boot['p50']:,.0f} MW")
    print(f"  P90 scenario: {cond_peak + boot['p90']:,.0f} MW")

    return {
        "L_star": L_star,
        "d_star": d_star_day.strftime("%Y-%m-%d"),
        "d_star_he": d_star_he,
        "cond_peak": cond_peak,
        "E_max_eps": boot["E_max"],
        "P10_eps": boot["p10"],
        "P50_eps": boot["p50"],
        "P90_eps": boot["p90"],
        "beta_MW_per_hour": beta,
        "alpha": alpha,
    }

# MAIN

if __name__ == "__main__":
    load = load_data(CSV_PATH)
    print(f"\nDataset: {load.index.min()} → {load.index.max()}  ({len(load):,} hours)")
    print(f"Historical max load: {load.max():,.0f} MW\n")

    _ape = run_backtest(load)
    _res = final_forecast(load)
