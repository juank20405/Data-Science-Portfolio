# ML-05 · Demand forecast and replenishment: how much to order for every product in every store

The project answers that question and doubles as a tour of forecasting: sixteen ways of forecasting a series, from
"tomorrow will be like today" to three recurrent networks, each applied to the same series, compared with a test and
kept or discarded with a stated reason; and three ways of deciding an order, from a rule of thumb to agents that learn
by trial and error. Every step states why it is done, what a good and a bad result look like, what came out, and the
same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
notebooks/ml05_demand_inventory.py  the notebook as plain Python (jupytext "percent" format): the single source
ml/p05_demand/
    data_gen/simulate.py           the simulator: 20 stores x 25 products x 1,092 days of till records, with what
                                   customers wanted on every day (which the till does not record when the shelf is
                                   empty), promotions, prices, a competitor, holidays, and the flaws of a till file
    src/prepare.py                 cleaning the till file, the store x product x day panel, a Poisson regression that
                                   treats sold-out days as "at least this many", and the repair of the history
    src/features.py                lags, rolling windows and calendar columns for one model over all series, and the
                                   windows the recurrent networks read; everything uses the past only
    src/league.py                  ETS, Holt-Winters, ARIMA, SARIMA, ARIMAX and Prophet, one series at a time
    topics.py                      the 79 topics this project must demonstrate, and what each means here
    requirements.txt               exact library versions
ml/mlkit/                          shared kit; this project adds
    forecast.py                    MAE, RMSE, MAPE, sMAPE, WAPE, MASE, bias, pinball loss, interval coverage, the
                                   benchmarks, Croston's method, the demand classes, six ways of filling a lost day
    timeseries.py                  ADF, Phillips-Perron and KPSS read together, Ljung-Box, Granger causality,
                                   Engle-Granger and Johansen cointegration, the Chow test and a scan for breaks with
                                   a simulated threshold, Diebold-Mariano
    repeated.py                    sign test, Wilcoxon signed-rank, repeated-measures ANOVA with Mauchly's test and the
                                   Greenhouse-Geisser correction, Friedman and Nemenyi
    inventory.py                   an order-up-to run with lost sales, fill rate, OTIF, turnover and days of inventory,
                                   and a one-product shop solved exactly, with the (s, S) rule, Q-learning and policy gradients
    recurrent.py                   RNN, LSTM and GRU forecasters in PyTorch, with early stopping
```

## What the simulator plants on purpose

- **Demand that the till does not see.** When a shelf sells out, the till records what was sold, not what was wanted.
  Under today's ordering rule 13% of the demand of promotion days is lost that way.
- **Promotions that multiply sales by about two**, followed by a dip the week after, and a promotion plan known in advance.
- **A competitor that opens next to five stores in week 88** and takes a quarter of their sales.
- **Prices that follow the competitor's** (cointegrated), and a diesel index that only looks related.
- **Products that sell a few units a week**, where most days are zero.
- **The flaws of a real till file**: records lost at random, records lost more often on old tills at weekends,
  duplicated rows, and sold-out days.

The analysis never reads the planted truth. It is used only to score.

## Run it

```
pip install -r ml/p05_demand/requirements.txt
cd notebooks && jupytext --to ipynb ml05_demand_inventory.py --execute
```

The notebook runs top to bottom in about two and a half minutes on two cores and ends with its own tests: the
simulator is reproducible, today's rule run again reproduces what the till recorded, the hand-written tests match
statsmodels, arch, pingouin and scikit-posthocs, the repair and the features use the past only, every topic is
demonstrated, and the figures of the summary are the ones the code produced. The first run of Prophet downloads and
compiles its Stan model, which takes a few more minutes once.

## What came out

- Ordering from a LightGBM forecast with safety stock sized from its own misses costs $1,571 a week in empty shelves
  and stock, against $2,994 with today's rule (13 days of the 28-day average), over 25 weeks no model saw. The fill
  rate goes from 97.1% to 99.4% with 5.7 days of inventory instead of 7.6.
- What separates the forecasts is what they know. The seven models that are told the promotion plan score a MASE of
  0.73 to 0.77; the nine that are not, 0.88 to 1.11. ETS, Holt-Winters and ARIMA do not beat a 28-day average.
- A Poisson regression fitted one product at a time ties LightGBM series by series; LightGBM is kept because its orders
  cost $103 a week less, by a rule stated before looking. RNN, LSTM and GRU are behind both.
- Taking sales as demand puts a promotion at 1.76 times normal sales; treating sold-out days as "at least this many"
  gives 2.03; the simulator planted 2.04.
- In a toy shop solved exactly, Q-learning beats the classic (s, S) rule by 0.7% after two million simulated days, and
  two policy-gradient agents do not reach it. The rule stays.
