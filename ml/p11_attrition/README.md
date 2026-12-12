# ML-11 · Staff attrition: who is likely to resign, why, and how to act without discriminating

The project follows one question through its whole chain. The five indicators an HR department reports (turnover,
time to hire, cost per hire, absenteeism, eNPS), each with its definition. Three questions HR asked, each answered
with the test that fits it: Fisher's exact test for a department of 23 people, Hotelling's T² (with Box's M) for the
profile of the people who resign, and a paired t-test for a wellbeing programme, followed by the comparison that
separates the programme from regression to the mean. A ladder of six ways to choose whom HR talks to, from today's
rule to a random forest, scored on a year none of them saw. Five ways of explaining the choice (the model's own
weights, SHAP, partial dependence and ICE, LIME, counterfactuals), each checked against the simulator. An audit of
the list by gender and age (demographic parity, the four-fifths rule, equal opportunity), with what each remedy
costs. The money, from a randomised pilot. And a model card. Every step states why it is done, what a good and a bad
result look like, what came out, and the same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
notebooks/ml11_attrition.py  the notebook as plain Python (jupytext "percent" format): the single source
ml/p11_attrition/
    data_gen/simulate.py           the simulator: 19 years of a company played month by month over a fixed set of
                                   positions (hires, pay against a moving market, promotions, reviews, absences,
                                   a survey, resignations, dismissals, vacancies), and what its HR systems export
    src/people.py                  cleaning the exports, the HR indicators, and the table a model learns from: one
                                   row per person and prediction date, built only from files closed before the date
    src/retention.py               the pipelines (logistic regression, short tree, random forest), folds that go
                                   forward in time, today's rule and the spreadsheet benchmark, list quality, what a
                                   resignation and a conversation cost, and the reading of the pilot
    topics.py                      the 34 topics this project must demonstrate, and what each means here
    requirements.txt               exact library versions
ml/mlkit/                          shared kit; this project adds
    multivariate.py                Hotelling's T² (pooled and with a covariance matrix per group), a permutation
                                   version, Mahalanobis distance and the profile of differences
    equity.py                      audit of a selection by group: selection rate, impact ratio, recall, with
                                   intervals by resampling people, and cut-offs per group shown as an option
    explain.py                     LIME written out step by step with a stability check, and counterfactual search
                                   over the inputs a company controls
```

## What the simulator plants on purpose

- **Resigning takes two steps.** A person first starts looking for another job (that is what pay, career, manager,
  overtime and commute move) and only months later resigns. While they look they are absent more and book more
  single days off: the only trace in the data, and what the models end up reading.
- **Pay drifts.** The market moves every year and the merit budget follows late, so long-serving people slide below
  the market while new colleagues are hired at it. Taken alone, pay seems unrelated to leaving; with tenure in the
  same equation it is one of the causes.
- **Causes nobody records.** The quality of each manager and each person's own inclination to move are in no export.
- **One small department where something changed**, among seven too small for a percentage to mean anything.
- **A wellbeing programme people join on a bad day**, so that before-and-after overstates it.
- **Managers who do not expect women to leave**: their flight-risk mark is informative and biased.
- **A rule that changes in the exam year**: from January 2026 hybrid staff come to the office four days a week.
- **A randomised pilot** of stay conversations, the only clean evidence of what a conversation changes.
- **Dirty exports**: rows exported twice, birth years of 1900, hire dates after the exit, thirteen spellings of the
  reason for leaving (and "involuntary" contains "vol"), salaries typed per month, and four columns filled in after
  somebody leaves. Three kinds of missing value: by accident, by department, and by choice (the survey).

The analysis never reads the planted truth. It is used only to score.

## How realistic it is

Rates and delays were set so that the company's totals stay near public statistics for the United States (BLS Job
Openings and Labor Turnover, BLS Employee Tenure, BLS absence tables, SHRM recruiting benchmarks); the notebook
prints the comparison and the references are listed in `src/people.py`. They are national figures used for
orientation. No data of any real company was used.

## Run it

```
pip install -r ml/p11_attrition/requirements.txt
cd notebooks && jupytext --to ipynb ml11_attrition.py --execute
```

It takes about a minute and a half and ends with 19 tests; if one fails, the run stops there.
