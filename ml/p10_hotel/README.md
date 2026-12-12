# ML-10 · Cancellations and revenue management: how many bookings above capacity, and at what price

The project follows one question through its whole chain. The hotels' own KPIs (occupancy, ADR, RevPAR) and what moves
rates and cancellations, with a two-way ANOVA and the effect sizes that go with each test. A classifier that gives
every booking on the books a chance of not arriving, asked again as the arrival approaches, built as a ladder (base
rate, spreadsheet table, logistic regression, CatBoost) and corrected until its probabilities can be added up. An
overbooking rule that counts expected guests and takes its safety margin from what an empty room and a walked guest
cost. A price elasticity estimated three ways, of which only one is right. And the profit and loss account of the two
hotels with and without the two decisions. Every step states why it is done, what a good and a bad result look like,
what came out, and the same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
notebooks/ml10_hotel_revenue.py    the notebook as plain Python (jupytext "percent" format): the single source
ml/p10_hotel/
    data_gen/simulate.py           the simulator: every booking request that could reach two hotels in three years
                                   (also the ones turned away), the guest's patience and sensitivity to price, the
                                   true daily chance of cancelling, and a booking engine compiled with numba that
                                   plays the same requests again under any rule for accepting bookings or any price
    src/bookings.py                cleaning the reservations export, the hotels' scorecard, the learning table with
                                   one row per booking and checkpoint, the models (spreadsheet table, logistic
                                   regression, CatBoost) and the calibration by sales channel
    src/revenue.py                 the rules for accepting bookings (today's, a flat limit, expected guests with any
                                   set of probabilities, perfect knowledge), the safety margin from the two costs, a
                                   Monte Carlo of one night, the price regressions, and the profit and loss account
    topics.py                      the 25 topics this project must demonstrate, and what each means here
    requirements.txt               exact library versions
ml/mlkit/                          shared kit; this project adds
    factorial.py                   two-way ANOVA with interaction (Type III sums of squares), its assumptions, a
                                   version that does not need equal variances (HC3), and simple effects
```

## What the simulator plants on purpose

- **A constant risk per day.** Every booking has a small chance of being cancelled on each day it waits, which
  depends on the deposit, the channel, the guest's history and the rate. For a flexible booking each of the last two
  days counts three to ten times, and a share of guests never turns up: those are the rooms nobody can sell again.
- **Two kinds of full night in each hotel.** Conference weeks in the city, held by travel agencies without a deposit,
  and holiday weeks at the airport, sold as prepaid packages. One percentage above capacity cannot be right for both.
- **A change nobody announced.** For stays from July 2025 the bookings of the online agencies cancel more. A model
  trained before that counts too many guests.
- **A price history that lies.** The revenue manager raises the rate when a night looks busy, so in the history dear
  nights are busy nights and a regression finds that higher prices bring more guests. For 16 weeks the price of each
  night was moved by a draw: the only clean evidence.
- **A dirty export**: 950 bookings exported twice, 170 rates without their decimal point, 210 lead times that
  contradict the dates, 420 bookings without a number of children, and four columns filled in after the outcome.

The analysis never reads the planted truth. It is used only to score, and to replay the requests under other rules.

## Run it

```
pip install -r ml/p10_hotel/requirements.txt
cd notebooks && jupytext --to ipynb ml10_hotel_revenue.py --execute
```

The notebook runs top to bottom in a few minutes on two cores and ends with its own tests: the simulator is
reproducible, the planted flaws were found and repaired, the scorecard rebuilt from the bookings matches the
simulator night by night, the two-way ANOVA agrees with statsmodels, the planted lead-time curve is in the data, the
learning table only holds bookings that were alive, no input comes from the future, the corrected probabilities can be
counted, the booking engine agrees with a slow reference written the obvious way, every replay respects its rule, the
safety margin follows the costs, the price test recovers the planted elasticities and the history does not, the
accounts add up, every topic is demonstrated, and the figures of the summary are the ones the code produced.

## What came out

- 120,364 bookings, of which 28.4% never became a guest. On the nights that turn requests away the hotels end with
  rooms empty: 8.4% of all bookings disappear on the last two days or never turn up.
- The season means opposite things in the two hotels (two-way ANOVA, interaction with a partial eta squared of 0.89):
  summer is the cheap season in the city and the dear one at the airport.
- A logistic regression with inputs prepared from the data is at least as good as CatBoost on a year neither had seen
  (AUC 0.853 against 0.849) and the two earn the same in the replay, so the simpler model is kept. Its probabilities
  needed a correction for the one channel that changed; after it they are 0.68% away from what happened on average,
  and two days ahead the count of arrivals is off by 1.5 guests on a typical night.
- Replayed on 2026, a flat percentage above capacity adds $95,479 and walks 145 guests; counting expected guests with
  the model adds $139,369 and walks 73 (difference $43,890, 95% interval $28,731 to $59,722). A spreadsheet table fed
  to the same rule gets $121,258: most of the gain is in counting expected guests at all.
- The hotels' price history gives an elasticity of +1.26; the price test, -0.58 at the city hotel and -1.25 at the
  airport. A rate 10% higher at the city hotel is worth $329,730 a year.
- Together the two decisions take the EBITDA of 2026 from $1,818,282 to $2,314,606 (95% interval of the gain $444,016
  to $546,041) and the net margin from 9.6% to 13.8%, with 60 guests walked. With every uncertain assumption moved
  against the plan at once the gain is $421,907.
- A real hotel cannot replay its past. Judged on weekly revenue a pilot would need decades; judged on rooms left empty
  on the nights that turn requests away, about 32 weeks.
