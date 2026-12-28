# Solar and battery dispatch optimizer

When should a battery save stored solar energy for the evening peak? This Python tool chooses a 24-hour schedule using linear programming. It compares solar alone with different battery sizes under the same load, solar generation and hourly prices.

![Simulated grid import with no storage, 200 kWh and 300 kWh. The larger battery flattens the evening peak to 59.6 kW.](docs/dispatch.svg)

[Optimization code](dispatch.py) · [Hourly schedule](docs/plan_300.csv) · [Full comparison](docs/comparison.json) · [Constraint tests](tests/test_dispatch.py)

## Example results

This is a **synthetic retail day** with a 100 kW battery inverter. The load comes directly from the [day-ahead forecasting project](https://github.com/shub2789/day-ahead-load-forecast). Solar output and hourly prices are illustrative inputs.

| Storage capacity | Peak grid import | Imported energy | Battery delivery | Unused solar |
| --- | ---: | ---: | ---: | ---: |
| Solar only | 120.57 kW | 764.21 kWh | 0.00 kWh | 591.41 kWh |
| 200 kWh | 74.83 kW | 612.21 kWh | 152.00 kWh | 422.99 kWh |
| 300 kWh | 59.63 kW | 536.21 kWh | 228.00 kWh | 338.78 kWh |

In this example, the 300 kWh case starts discharging at 17:00, before the 18:00 price increase. Waiting for the expensive hours would leave a large grid peak at 17:00. The objective penalizes both energy purchases and the highest hourly import. Set `--peak-weight 0` to see the trade-off.

## Run locally

Use Python 3.12 from the repository root. No battery, inverter or API key is required.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python dispatch.py
python dispatch.py --sizes 100 200 300 --power 75 --peak-weight 0 --out out/energy-only
python -m unittest discover -s tests -v
```

The default run writes `out/comparison.json` and one hourly plan per size. Solar only is always included. Compare the two cases using the same power setting to isolate the peak penalty.

## Model

SciPy calls the HiGHS solver with 73 decision variables. There are 24 each for charge, discharge and stored energy, plus one variable for maximum grid import. Direct solar serves demand first. Only surplus can charge the battery, and only residual demand can absorb discharge. These bounds prevent simultaneous charging and discharging without binary variables.

For one-hour intervals, the stored energy update is

```text
energy[t] = energy[t-1] + efficiency × charge[t] − discharge[t] / efficiency
grid[t]   = max(load[t] − solar[t], 0) − discharge[t]
peak      ≥ grid[t] for every hour
```

The objective minimizes grid energy charges plus discharge wear and a weighted daily peak. The constant solar-only energy cost drops out of the solver coefficients and is included in reported totals.

| Parameter | Default | Interpretation |
| --- | ---: | --- |
| `--sizes` | 200 300 | Nominal kWh with 10–90% operating limits |
| `--power` | 100 | Maximum charge or discharge kW |
| `--efficiency` | 0.95 | Each direction, giving 90.25% round-trip efficiency |
| `--wear` | 0.50 | Illustrative INR per kWh delivered |
| `--peak-weight` | 10 | Illustrative INR per kW of daily peak |

The battery starts and finishes at 10% to avoid crediting free stored energy. At 300 kWh, the usable window is 240 kWh. Multiplying by 95% yields the observed 228 kWh delivered. The model checks site power balance and the battery energy update after solving.

## Replace the forecast

The load CSV must contain exactly 24 consecutive local hours beginning at midnight, with `timestamp,load_kw`. The [site file](data/site.csv) uses `hour,solar_kw,price_inr_per_kwh` with hours 0–23. Values must be finite and nonnegative.

```sh
python dispatch.py --load ../day-ahead-load-forecast/out/forecast.csv --site data/site.csv
```

This is a planning experiment with a known input trajectory. It excludes grid charging, exports, capital costs, monthly billing rules and forecast uncertainty. Multiple charging schedules can have the same objective. The demo does not establish an economic battery size or control a live asset.
