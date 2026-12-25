# Dam health monitoring: physics model, forecast, early warning, remaining life

A gravity dam is modelled from first principles, the model is combined with 15 years of real
readings, and the result is used to raise early-warning alarms and estimate remaining life.

    pip install -r ../requirements.txt
    python run_all.py

## 1. Finite element model of a gravity dam

![Dam mesh and stress](results/dam_section.png)

The code (`fem.py`, 2D quadratic elements, dam and rock foundation) is checked first on Koyna Dam:

| Check | This code | Reference |
|---|---|---|
| Natural frequencies 1-4 (rad/s) | 18.92, 50.46, 68.20, 99.78 | Abaqus manual: 18.86, 49.97, 68.16, 98.27 |
| Horizontal and vertical reactions | match | hand calculation |
| Vertical stress at 33 m, two faces (kPa) | -1116, -841 | gravity method: -1116, -840 |

All four frequencies are within 1.6% of Abaqus and 2.1% of Chopra & Chakrabarti (1973).

The same code then models an 85.83 m dam with the published height and crest level of Wuqiangxi
Dam. Its cross-section and material values are **assumed**, because the real ones are not public.
The model turns daily water level and air temperature into daily crest settlement, including heat
flow through the concrete. Without any fitting it has the right shape (correlation 0.49-0.73 with the
readings) but only about a third of the measured range, so it is used as an input to the
forecast and not as a forecast by itself.

## 2. Forecast of crest settlement, 2018-2020

![Forecast at J33](results/forecast.png)

XGBoost on the finite element results, air temperature history and age. Mean of 5 points:

| Model | RMSE (mm) | R² |
|---|---|---|
| Stepwise regression, trained once ([benchmark](../README.md)) | 3.40 | 0.13 |
| PINN, trained once (benchmark) | 2.58 | 0.50 |
| This model, trained once | 2.34 | 0.59 |
| Same day last year (no model) | 1.88 | 0.74 |
| This model, updated every month | 1.55 | 0.81 |
| **This model, updated every month, offset corrected** | **1.41** | **0.85** |

- Most of the gain comes from monthly updating: the dam readings shift upward after 2017, and a model
  trained once cannot follow. The updated models see more data than the ones trained once, but
  never a reading from the last 30 days.
- The finite element inputs replace six water-level terms and are only about 1-2% better than those terms.
- Water level and temperature on the day are inputs. This is normal for monitoring, which asks what the
  dam should read today; it is not a forecast of future weather.

## 3. Early-warning alarms

![Alarm rules](results/alarms.png)

The final rule compares each point with its forecast and with the other four points, waits for 3 of 5
readings and has a deadband. Against a fixed limit it finds 92% instead of 28% of 3 mm steps
within 30 days, with 68% fewer alarms when there is no fault (1.4 instead of 4.3 per point per year).

- The faults are **simulated** and added to real readings: 200 per point and type. The data holds no known damage.
- Forecast errors are shared between the points (correlation 0.91 in 2018-2020). So the shift after 2017 is
  common to all of them: whole-dam movement or a shift of the instrument's reference. Only a site check can tell.
- Because shared shifts cancel out, this rule finds local movement only. Keep the plain model limit for the whole dam.

## 4. Remaining life

![Remaining life](results/remaining_life.png)

10,000 Monte Carlo runs of sliding safety under IS 6512, with strength loss and drains that clog.
Remaining life ends when the code's safety margin is used up, which is not the same as collapse.

**The strengths and loss rates are assumed, so the years are a demonstration and not a finding about
any real dam.** The ranking is the useful part: base friction and the loss of cohesion matter most, so
those are what to measure first. Earthquake loading is not included.

## Data and sources

Readings: Wuqiangxi Dam, published with Yang et al. (2022), CMES 131(1). Koyna values: Abaqus Example Problems
Manual 2.1.15. Sliding rule: IS 6512 (1984).
