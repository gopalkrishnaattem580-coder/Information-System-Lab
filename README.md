# Dam displacement prediction

Predicts vertical dam displacement from water level, season and age, and compares a
physics-informed neural network (PINN) with statistical and machine-learning models.
The method follows Yang et al. (2022, CMES) on Wuqiangxi Dam.

**Data:** about 23,000 daily readings at 5 measuring points (J23, J33, J35, J37, J39), 2006-2020.
**Split:** train on 2006-2017, test on 2018-2020.

**Next step:** [`dam_health/`](dam_health/README.md) adds a finite element model of a gravity dam, a monthly
updated forecast (RMSE 1.41 mm), early-warning alarms and a remaining-life estimate.

## Results on the test years

Mean over the 5 points. Models with a random start are averaged over 5 seeds.

| Model | Test RMSE (mm) | Test R² |
|---|---|---|
| XGBoost | **2.385** | **0.574** |
| ANN (same network, no physics loss) | 2.524 | 0.522 |
| PINN | 2.582 | 0.497 |
| Random Forest | 2.589 | 0.484 |
| PLS | 2.768 | 0.425 |
| Stepwise regression | 3.402 | 0.132 |

- XGBoost has the lowest average error, 30% below stepwise regression.
- The PINN is 24% below stepwise regression. Its physics loss does not lower the test error
  compared with the same network without it.
- Train error is about 0.3-0.6 mm for the machine-learning models, far below the test error,
  so they fit the training years much better than later years.
- The notebook trains the PINN once (seed 42) and gets 2.425 mm. Other seeds are higher.
  Its LSTM, also trained once, gets 2.781 mm and is not repeated in the benchmark.

## Files

| File | What it is |
|---|---|
| `dam_model_prediction.ipynb` | Original study: PINN, LSTM, PLS, stepwise regression and plots |
| `dam_model.py` | Data loading, features and models taken from the notebook |
| `benchmark_models.py` | Comparison of the six models above |
| `results/` | Every run, and the summary |

## Run

    pip install -r requirements.txt
    python benchmark_models.py

It takes about 3 minutes on 4 cores.
