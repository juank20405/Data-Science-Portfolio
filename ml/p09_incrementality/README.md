# ML-09 · Campaign incrementality and lead scoring: who to contact, and who to call first

The project has two halves. The first is a campaign: an experiment with a random control group inside each lifecycle
segment, why its obvious reading is wrong (Cochran-Mantel-Haenszel and Breslow-Day), a model of who upgrades, and four
uplift learners (S, T, X and class transformation) scored with uplift and Qini curves and then in money. The second is
a sales pipeline: funnel, win rate, sales cycle, cost per lead and customer acquisition cost, a lead score against the
team's own points rule, and the order in which leads are called. Every step states why it is done, what a good and a
bad result look like, what came out, and the same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
notebooks/ml09_incrementality_leads.py  the notebook as plain Python (jupytext "percent" format): the single source
ml/p09_incrementality/
    data_gen/simulate.py           the simulator: 200,000 accounts with the chance of upgrading alone and if contacted
                                   (the true effect of the campaign on each one), random assignment inside five
                                   segments with a different share held out in each, and the CRM export with its
                                   flaws; 30,000 leads with the date of every stage, the marketing spend by month and
                                   channel, and the true chance of winning each lead if called fast or late
    src/campaign.py                cleaning the export, the three-way split, the inputs known before the campaign,
                                   the base models (logistic regression, LightGBM), and the campaign's scorecard:
                                   CPA, cost per incremental response, ROAS, incremental ROAS, ROI
    src/leads.py                   cleaning the pipeline export, the funnel, the split in time, the team's points
                                   rule, the lead score, and a replay of the call list under any order
    topics.py                      the 35 topics this project must demonstrate, and what each means here
    requirements.txt               exact library versions
ml/mlkit/                          shared kit; this project adds
    strata.py                      one 2x2 table per stratum: Cochran-Mantel-Haenszel test, Mantel-Haenszel common
                                   odds ratio and risk ratio, Breslow-Day test with Tarone's correction, and the
                                   effect standardised to the whole population
    uplift.py                      S-, T- and X-learner and class transformation behind one interface; uplift, Qini
                                   and profit curves weighted by the design; AUUC and Qini coefficient; a paired
                                   bootstrap for comparing rankings and targeting rules
```

## What the simulator plants on purpose

- **A hidden truth.** For every account, the chance of upgrading alone and the chance if contacted. Accounts over their
  plan's allowance upgrade anyway; accounts close to it, or curious about a Pro feature, or new and engaged, upgrade
  when asked, if the campaign reaches them; accounts with several support tickets upgrade less after being contacted.
- **A design that fools a dashboard.** The share of accounts contacted goes from 30% to 70% by segment, so the
  contacted group holds more of the accounts that upgrade alone: the pooled difference is +4.21 points and the true
  effect +2.46.
- **Columns from the future**: e-mails opened, call answered, logins during the campaign, the plan afterwards.
- **A dirty export**: 1,400 accounts exported twice, 320 negative tenures, a satisfaction score missing for two
  accounts in three (and not at random).
- **A pipeline with the habits of a real CRM**: channels spelled several ways, people entered twice, dates typed in
  each other's box, leads still open on the day of the export, and a points rule that rewards the largest companies
  when the plan sells best to mid-sized ones.
- **A fast first call that matters**, given by the hour a lead arrives and not by how good it is.

The analysis never reads the planted truth. It is used only to score.

## Run it

```
pip install -r ml/p09_incrementality/requirements.txt
cd notebooks && jupytext --to ipynb ml09_incrementality_leads.py --execute
```

The notebook runs top to bottom in about a minute on two cores and ends with its own tests: the simulator is
reproducible, the planted flaws were found and repaired, the assignment follows the design, the stratified tests agree
with statsmodels, the fair reading of the experiment contains the true effect and the pooled one does not, no model saw
the future or the truth, the measured uplift curves agree with the true ones, the money adds up, the replay keeps the
number of fast calls, every topic is demonstrated, and the figures of the summary are the ones the code produced.

## What came out

- Compared inside each segment, the campaign adds +2.40 points to the upgrade rate (95% interval +2.18 to +2.63); the
  dashboard reading says +4.21. Of the 9,291 upgrades made by contacted accounts, about 2,504 exist because of it.
- The effect differs by segment (Breslow-Day): the segment with the highest response, 20.5% of contacted accounts, is
  the one the campaign barely moves (19.7% upgrade alone).
- The propensity model is good at its own question (AUC 0.852) and its first tenth is mostly accounts that upgrade
  anyway. On 89,999 test accounts the one-model S-learner has an AUUC of 0.0227 against 0.0187 (paired bootstrap,
  significant after Holm's correction) and recovers 93% of a perfect ranking's Qini against 59%.
- The T- and X-learner could not be told apart from the S-learner, so the simplest one is used. A plain logistic
  S-learner is a propensity ranking by construction; the class transformation without weights learns the design of the
  experiment instead of the effect.
- Contacting the accounts where a contact is expected to pay for itself takes the profit of a campaign from $651,000
  to $1,490,000: $839,000 more (95% interval $608,000 to $1,093,000). Today's list has a CPA of $27.70 and a cost per
  incremental response of $104.15; an attributed ROAS of 19.9 and an incremental one of 4.0.
- In the pipeline the win rate is 40%, the median sales cycle 42 days and the customer acquisition cost $2,894; two
  channels with cheap leads cost more per customer than the first-year contract.
- A logistic lead score ranks future customers with an AUC of 0.812 on later months against 0.734 for the team's points
  rule; LightGBM adds nothing. Giving the same number of fast calls to the leads with the highest score x expected
  contract brings an estimated +20% of first-year revenue, which only a test with real calls can confirm.
