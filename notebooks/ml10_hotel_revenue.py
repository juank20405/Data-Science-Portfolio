# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Cancellations and revenue management: how many bookings above capacity, and at what price
#
# **Question.** A small company runs two hotels, one in the city centre and one by the airport. More than a quarter
# of its bookings never become a guest: they are cancelled, or the guest does not turn up. On the nights that
# matter the hotels stop selling when the last room is booked, and then open the doors with empty rooms. How many
# bookings should they accept above the number of rooms, and at what price, given the chance that each booking
# falls through?
#
# **How this notebook is written.** It is a story in 15 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# Chapters 3 to 5 look at the hotels' data before any model. Chapters 6 to 8 build a model that gives every booking
# on the books a chance of not arriving, and check that those chances can be added up. Chapter 9 turns them into a
# rule for accepting bookings above capacity, chapter 10 measures how demand answers to price, and chapters 11 and
# 12 put both decisions into the hotels' profit and loss account. Chapter 14 is a glossary of all 25 terms, defined
# by what they did here.
#
# All data is simulated. The simulator is part of the project, so every request the hotels received (also the ones
# they turned away), the true chance that each booking is cancelled and the true answer of demand to price are
# known, and every method can be checked against them. Nothing comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, precision_recall_curve, roc_auc_score, roc_curve

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p10_hotel)
from mlkit import calibration as cal  # noqa: E402
from mlkit import compare, factorial, groups, stats, story  # noqa: E402
from mlkit import diagnostics as diag  # noqa: E402
from mlkit import repeated as rep  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p10_hotel.data_gen import simulate as sim  # noqa: E402
from p10_hotel.src import bookings as bk  # noqa: E402
from p10_hotel.src import revenue as rv  # noqa: E402
from p10_hotel.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.width", 170, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
usd2 = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.2f}"  # noqa: E731
susd = lambda v: ("-$" if v < 0 else "+$") + f"{abs(v):,.0f}"  # noqa: E731  a change in money, with its sign
pts = lambda v: f"{100 * v:+.1f} points"  # noqa: E731  a difference between two rates, in percentage points
pct_axis = lambda v, _: f"{v:.0%}"  # noqa: E731
usd_axis = lambda v, _: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
HOTELS, SEASONS, CHANNELS, DEPOSITS = sim.HOTELS, sim.SEASONS, sim.CHANNELS, sim.DEPOSITS
DOWNTOWN, AIRPORT = HOTELS
HOTEL_COLOUR = {DOWNTOWN: BLUE, AIRPORT: ORANGE}
YEAR = 2026  # the year kept apart: every rule and every price is scored on its nights
ROOMS = dict(zip(HOTELS, sim.ROOMS))

world = (
    sim.simulate()
)  # the reservations export and the night log as the hotels' systems give them, and the truth behind them
raw, night_log, costs = world.bookings, world.nights, world.costs
hidden = world.truth  # what only the simulator knows; never used to build anything, only to score

# %% [markdown]
# ## 1 · Executive summary
#
# - **The decision.** Stop closing a night when the bookings reach the number of rooms: close it when the guests the
#   model expects do. And raise the rates of the city hotel by 10%, and those of the airport hotel only in the months
#   it is turning guests away.
# - **The problem.** **120,364** bookings in three years, of which **28.4%** never became a guest. The hotels are
#   **79.5%** and **76.0%** full on average, and on the nights they turn requests away they end with rooms empty,
#   because bookings fall through when it is too late to sell the room again.
# - **Who will not arrive.** A model gives every booking on the books a chance of not arriving, asked again as the
#   arrival approaches. A **logistic regression** with inputs prepared from what the data showed was at least as
#   good as CatBoost on a year neither had seen (AUC **0.853** against **0.849**), so the simpler model was kept.
#   Its probabilities had to be corrected for one sales channel that changed after training; after the correction
#   they are **0.68%** away from what happened, on average.
# - **How many bookings above capacity.** Replaying the requests of 2026: a flat percentage above capacity adds
#   **$95,479** of contribution and sends **145** guests to another hotel. Counting expected guests with the model
#   adds **$139,369** and walks **73**. A hotel that knew who would come could add **$220,870**. The model's
#   advantage over the flat percentage is **$43,890** a year (95% interval **$28,731** to **$59,722**).
# - **At what price.** The hotels' own history says that higher prices bring more guests (an elasticity of
#   **+1.26**): it is the revenue manager raising rates on busy nights. In 16 weeks of prices set by a draw the
#   elasticity is **-0.58** at the city hotel and **-1.25** at the airport. A rate 10% higher at the city hotel is
#   worth **$329,730** a year; at the airport, only in its three full months, **$48,182**.
# - **In money.** The two decisions together add **$496,324** a year (95% interval **$444,016** to **$546,041**)
#   with **60** guests walked. The EBITDA of 2026 goes from **$1,818,282** to **$2,314,606** and the net margin from
#   **9.6%** to **13.8%**. With every uncertain assumption moved against the plan at once, the gain is **$421,907**.
# - **What to keep in mind.** Most of the money comes from the price, and most of the overbooking gain from counting
#   expected guests at all: a spreadsheet table fed to the same rule gets most of it. The figures come from a
#   simulator that can replay the past; a real hotel has to test the rule, and chapter 13 says on what measure.
# - **How the project is built.** Two simulated hotels with the flaws of a real export, a booking engine that can be
#   replayed under any rule, a two-way ANOVA, a ladder of four models, calibration, an overbooking simulation, a
#   price regression three ways and a profit and loss account. **25** topics, each applied, compared and explained;
#   18 tests run on every build.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **The company.** Two hotels under one owner.
#
# - **Downtown** has 104 rooms in the business district. Its guests are mostly companies with a negotiated rate,
#   from Monday to Thursday. Spring and autumn are its high seasons, and seven weeks a year a conference fills the
#   city: the organiser's travel agency holds rooms for the delegates, most of them without a deposit.
# - **Airport** has 72 rooms by the terminal. Its guests fly the next morning, they book through online travel
#   agencies and compare prices. Its high season is the summer, and in holiday weeks it sells prepaid
#   "park, sleep and fly" packages.
#
# **How a room is sold.** Through four channels (the hotel's own site and phone, companies with a contract, online
# travel agencies, and traditional travel agents) and with three kinds of deposit: *flexible* (nothing is paid
# until the stay, and cancelling is free until the day of arrival), *first night deposit* (one night is paid and
# kept if the guest cancels) and *non-refundable* (the whole stay is paid on booking, 12% cheaper).
#
# **How it is done today.** A hotel stops selling a night when the bookings on its books reach the number of rooms.
# The rate of each night comes from a rate card by season and weekday, which the revenue manager raises or lowers
# by a few points according to how busy the night looks. Both habits are the **baseline** of this project.
#
# **The two words this project needs.** To *overbook* is to accept more bookings for a night than the hotel has
# rooms, expecting some of them to fall through. To *walk* a guest is what happens when the bet is lost: a guest
# with a confirmed booking arrives, there is no room, and the hotel pays for a room in another hotel, the taxi and
# a compensation. An empty room is a cost nobody sees. A walked guest is a cost everybody remembers.

# %%
chapter("2 · Business understanding")
cost_view = costs.T.copy()
cost_view[HOTELS] = cost_view[HOTELS].map(usd)
cost_view.insert(0, "what it is", ["housekeeping, laundry, amenities and energy of a room that was slept in", "the room in another hotel, the taxi and the compensation, per guest and night",
                                   "payroll, maintenance, insurance, marketing and administration", "the building and its furniture, spread over their life", "the loan on the buildings"])  # fmt: skip
display(cost_view.rename_axis("cost").reset_index())
commission_view = pd.DataFrame(
    {
        "channel": CHANNELS,
        "share of the room revenue kept by the channel": [f"{c:.0%}" for c in sim.COMMISSION],
        "rate against the public rate": ["the same" if r == 1 else f"{r - 1:+.0%}" for r in sim.CHANNEL_RATE],
    }
)
display(commission_view)
plan = pd.DataFrame(
    {
        "step (CRISP-DM)": [
            "Business understanding",
            "Data understanding",
            "Data preparation",
            "Modelling",
            "Evaluation",
            "Deployment",
        ],
        "chapters": ["2", "3 to 5", "6", "7 and 8", "9 to 12", "13"],
        "what is decided there": [
            "what the hotels do today (the baseline), what each mistake costs, and what would count as success",
            "what the reservations export contains, what is wrong with it, how the hotels are doing and what moves rates and cancellations",
            "which columns a model may use, what exactly it is asked, and which stays are kept apart to score it",
            "a ladder of models of who will not arrive, from a spreadsheet table to boosted trees, and whether their probabilities can be counted",
            "a rule for accepting bookings above capacity and a price, both scored on a year no model saw, in money and with a significance test",
            "how the rule runs every morning, what can go wrong, what is watched and when the model is fitted again",
        ],
    }
)
guide(plan, topics=["CRISP-DM"])
explain(
    "What would count as success, decided before looking",
    why="a model of cancellations can be judged by how well it predicts, and still be worth nothing: a hotel does not earn money by predicting, it earns it by selling a room "
    "that would have stayed empty without sending anybody away. So the rule is fixed first, with the two things any proposal has to beat.",
    good="a rule that names the measure, the comparison and the threshold before any result exists.",
    bad="choosing the measure after seeing which one makes the model look best, or comparing the model with doing nothing when a simple alternative exists.",
    here=f"the baseline is what the hotels do today: sell while a room is free, at the rate card with the manager's adjustments. The benchmark is what a careful revenue manager would "
    f"try first without any model: a flat percentage of bookings above capacity, the same every night, and a spreadsheet table of how many bookings fall through by deposit type "
    f"and days left. A new rule wins if, on the nights of {YEAR} (kept apart until the end), it leaves more money after paying {usd(sim.WALK_COST[0])} for every guest walked at "
    f"{DOWNTOWN} and {usd(sim.WALK_COST[1])} at {AIRPORT}, and if the difference with the benchmark survives a significance test. When two answers cannot be told apart, the simpler "
    f"one is used.",
    plain="the model is judged by the rooms it fills and the guests it does not send away, in dollars, against what a sensible person would do with a spreadsheet.",
    topics=["baseline", "benchmark"],
)


# %% [markdown]
# ## 3 · Data understanding: the reservations export
#
# The hotels' property-management system exports one row per booking: when it was made, for which night, through
# which channel, at what rate, and what became of it. A second file, the night log of the booking engine, has one
# row per hotel and night: the price index of the night, how many booking requests arrived and how many were turned
# away because the hotel was full. Nothing else exists: the requests that were turned away left no row of their own.

# %%
chapter("3 · Data understanding: the reservations export")
columns = pd.DataFrame(
    [
        ("booking_id", "the booking's number", "on booking"),
        ("hotel", f"{DOWNTOWN} or {AIRPORT}", "on booking"),
        (
            "booked_on, arrival_date, nights",
            "the day the booking was made, the first night and the length of the stay",
            "on booking",
        ),
        ("lead_time", "days between the booking and the arrival, as the system computed them", "on booking"),
        ("channel", "who sold the room: " + ", ".join(CHANNELS), "on booking"),
        ("deposit_type", "what the guest paid in advance: " + ", ".join(DEPOSITS), "on booking"),
        ("adults, children", "who is coming", "on booking"),
        (
            "repeat_guest, previous_cancellations",
            "whether the guest has stayed before, and how many bookings the guest cancelled in the past",
            "on booking",
        ),
        ("special_requests", "requests written on the booking: a cot, a high floor, a late arrival", "on booking"),
        ("adr", "the rate per night of this booking, in dollars", "on booking"),
        ("agent_id, company_id", "the travel agency or the company behind the booking, when there is one", "on booking"),
        ("status, status_date", "Checked out, Cancelled or No-show, and the day it became so", "AFTER the outcome"),
        ("room_number", "the room the guest was given", "AFTER the outcome"),
        ("cancellation_fee", "what the hotel kept from a guest who did not come", "AFTER the outcome"),
    ],
    columns=["column", "what it holds", "known"],
)
print(
    f"Reservations export: {len(raw):,} rows and {raw.shape[1]} columns. Night log: {len(night_log):,} rows ({len(night_log) // 2:,} nights x 2 hotels), from {night_log['date'].min():%d %b %Y} to {night_log['date'].max():%d %b %Y}."
)
guide(columns)
display(raw.head(5))
display(night_log.head(4))

# %% [markdown]
# ### 3.1 · What is wrong with the export
#
# An export from a real system is never clean. Before any figure is computed, four things are looked for: rows that
# appear twice, numbers that cannot be true, fields that contradict each other and fields that are empty.

# %%
twice = raw["booking_id"].duplicated(keep=False)
example_id = raw.loc[twice, "booking_id"].iloc[0]
display(
    raw.loc[
        raw["booking_id"] == example_id,
        ["booking_id", "hotel", "booked_on", "arrival_date", "adr", "status", "status_date"],
    ]
)
typical_rate = raw.groupby("hotel")["adr"].median()
bookings, repairs = bk.clean(raw)
night = bk.nightly(bookings, night_log)
flaws = pd.DataFrame(
    [
        (
            "bookings exported twice",
            f"{repairs['bookings exported twice']:,}",
            "a booking changed at the agency is exported again; the older copy still says 'Due in' (the example above)",
            "keep the copy with the final status",
        ),
        (
            "rates a hundred times too large",
            f"{repairs['rates without decimal point']:,}",
            f"the highest is {usd(raw['adr'].max())} a night, when a typical rate at {DOWNTOWN} is {usd(typical_rate[DOWNTOWN])}: the decimal point was lost on typing",
            "divide by 100",
        ),
        (
            "lead times that contradict the dates",
            f"{repairs['lead times that disagree with the dates']:,}",
            f"the lowest is {raw['lead_time'].min()} days: a booking made after the arrival",
            "compute it again from the two dates",
        ),
        (
            "bookings without a number of children",
            f"{repairs['bookings without a number of children']:,}",
            "the agencies' feed leaves the field empty when there are none",
            "fill with 0",
        ),
    ],
    columns=["flaw", "bookings", "how it shows", "repair"],
)
guide(flaws)
missing_by_design = bookings[["agent_id", "company_id"]].isna().mean()
explain(
    "A dirty export, repaired before anything is counted",
    why="every figure below is a count or an average of these rows. A booking counted twice inflates the bookings and deflates the cancellation rate; a rate of thousands of dollars a night "
    "moves the average rate of a whole month; a negative lead time breaks the one input this project cares most about.",
    good="each flaw is found by a rule that can be written down, counted, repaired in a function with a test, and the number of rows before and after is known.",
    bad="deleting rows that look odd without counting them, or leaving them in and hoping the model copes.",
    here=f"the export has {len(raw):,} rows for {repairs['bookings']:,} bookings: {repairs['bookings exported twice']:,} were exported twice, {repairs['rates without decimal point']:,} rates "
    f"had lost their decimal point, {repairs['lead times that disagree with the dates']:,} lead times contradicted the dates and {repairs['bookings without a number of children']:,} "
    f"bookings had no number of children. Two more columns are mostly empty on purpose and are not a flaw: agent_id is empty for {missing_by_design['agent_id']:.0%} of bookings and "
    f"company_id for {missing_by_design['company_id']:.0%}, because a booking has an agency or a company only when it came through one.",
    plain="the file was cleaned with four written rules, and nothing was thrown away without being counted.",
)

# %% [markdown]
# ### 3.2 · Columns from the future
#
# Four columns are filled in after the hotel knows whether the guest came. A model that reads them does not
# predict anything: it reads the answer. They are listed here and removed in chapter 6, where it is also shown what
# happens when one of them is left in.

# %%
after = bookings.groupby("status").agg(
    bookings=("booking_id", "size"),
    with_room_number=("room_number", lambda s: s.notna().mean()),
    with_fee=("cancellation_fee", lambda s: s.notna().mean()),
)
after["share of bookings"] = after["bookings"] / after["bookings"].sum()
after_view = pd.DataFrame({"status": after.index, "bookings": after["bookings"].map("{:,}".format), "share of bookings": after["share of bookings"].map("{:.1%}".format),
                           "have a room number": after["with_room_number"].map("{:.0%}".format), "have a cancellation fee": after["with_fee"].map("{:.0%}".format)})  # fmt: skip
guide(after_view)
gone_share = bookings["gone"].mean()
explain(
    "The target, and the columns that give it away",
    why="the question is whether a booking will become a guest. The status column answers it, so it is the target. Any other column that is only filled in once the answer exists "
    "gives the answer away, and has to be kept out of the inputs.",
    good="for every column, somebody can say on which day its value becomes known.",
    bad="a room number, a fee or a status date among the inputs: the model looks perfect on paper and knows nothing on the day a booking is made.",
    here=f"{gone_share:.1%} of bookings never became a guest: {bookings['cancelled'].mean():.1%} were cancelled and {bookings['no_show'].mean():.1%} did not turn up. A room number exists "
    f"only for guests who arrived and a fee only for those who did not, so either of them alone separates the two groups perfectly.",
    plain="more than one booking in four falls through. The columns written after the fact are set aside.",
)

# %% [markdown]
# ### 3.3 · Where the data comes from, and what was planted in it
#
# The data is produced by a simulator that is part of the project. It first draws every booking request that could
# reach the hotels, with the guest's patience and sensitivity to price, and then plays those requests through the
# hotels' booking engine as it works today. The two functions below are the planted truth about cancellations: a
# small chance per day of cancelling for as long as the booking waits, which depends on the deposit, the channel
# and the guest, and which counts several times in the last two days for a flexible booking.

# %%
show_source(sim.hazard, "The simulator: the chance per day that a booking is cancelled")
show_source(sim.exposure, "The simulator: how the last two days count")
again = sim.simulate()
same_world = again.bookings.equals(raw) and again.nights.equals(night_log)
planted = pd.DataFrame(
    [
        (
            "every day of waiting adds the same risk of cancelling",
            "the longer the lead time, the more bookings fall through; chapter 5 measures it",
        ),
        (
            "the last two days count 3 to 10 times for a flexible booking",
            "rooms come back when it is too late to sell them again; chapter 4 shows the spike",
        ),
        ("a share of guests never turns up, larger when nothing was paid", "no-shows, known only when the night is over"),
        (
            f"from stays of {pd.Timestamp(sim.DRIFT_DAY):%B %Y} the largest online agency changed its default offer",
            "its bookings cancel more than they did when the model was trained; chapter 8 finds it",
        ),
        (
            f"demand answers to price with an elasticity of {sim.ELASTICITY[0]} at {DOWNTOWN} and {sim.ELASTICITY[1]} at {AIRPORT}",
            "chapter 10 has to recover these two numbers",
        ),
        (
            "the revenue manager raises the rate when a night looks busy",
            "in the history, dear nights are busy nights: price seems to attract demand",
        ),
        ("for 16 weeks the rate of each night was moved by a draw", "the only clean evidence on price"),
    ],
    columns=["what the simulator plants", "what it produces in the data"],
)
guide(planted)
explain(
    "A simulator with a fixed seed",
    why="with invented data the truth is known, so a method can be scored against it; and with a fixed seed anybody who runs the notebook gets the same hotels, the same guests and "
    "the same figures, to the cent.",
    good="running the simulator twice gives identical files, and the planted truth is written down before any analysis.",
    bad="data that changes on every run (no result can be checked), or an analysis that reads the planted truth to build its models.",
    here=f"the seed is {SEED}. A second run gave {'exactly the same' if same_world else 'DIFFERENT'} {len(raw):,} rows of bookings and {len(night_log):,} rows of nights. The analysis works "
    f"only with the two exports and the cost table; what the simulator knows is used to score the results, and to replay the requests under other rules in chapters 9 to 12.",
    plain="the data is made up by code that is in the project, it comes out the same every time, and the answers hidden in it are only used to mark the exam.",
    topics=["reproducibility", "seed"],
)


# %% [markdown]
# ## 4 · First look: how the hotels are doing (EDA)
#
# Before asking who cancels, the hotels are measured the way a hotel measures itself. Three figures are read every
# morning in any hotel in the world, and all three come from two counts (rooms available, rooms occupied) and one
# sum (room revenue).

# %%
chapter("4 · First look: how the hotels are doing (EDA)")
kpi = pd.DataFrame({name: bk.kpis(bookings[bookings["hotel"] == name], night[night["hotel"] == name]) for name in HOTELS})
kpi["Company"] = bk.kpis(bookings, night)
kpi_guide = pd.DataFrame(
    [
        (
            "occupancy",
            "rooms occupied / rooms available",
            "high and steady; above about 80% a hotel of this kind is turning guests away on its best nights",
            "low, or high only because the rate was given away",
        ),
        (
            "ADR (average daily rate)",
            "room revenue / rooms occupied: what an occupied room pays",
            "high without emptying the hotel",
            "high with empty rooms (priced out), or low with a full house (underpriced)",
        ),
        (
            "RevPAR",
            "room revenue / rooms available = occupancy x ADR",
            "the one figure that cannot be gamed: it rises only if rooms are filled or paid better",
            "a rise in ADR cancelled by a fall in occupancy, or the other way round",
        ),
        (
            "revenue per night",
            "room revenue of the hotel on an average night",
            "covers the fixed costs of the night with room to spare",
            "below what the building costs per night whether or not anybody sleeps in it",
        ),
        (
            "booking lead time",
            "days between booking and arrival (median)",
            "long enough to plan, short enough to hold",
            "very long: more days for the booking to be cancelled",
        ),
        (
            "cancellation rate",
            "bookings cancelled before arrival / bookings",
            "low, or high but known in advance",
            "high and discovered on the day",
        ),
    ],
    columns=["KPI", "what it is", "good", "bad"],
)
row_of = {
    "occupancy": "occupancy",
    "ADR (average daily rate)": "ADR",
    "RevPAR": "RevPAR",
    "revenue per night": "revenue per night",
    "booking lead time": "booking lead time (median days)",
    "cancellation rate": "cancellation rate",
}
shape_of = {
    "occupancy": "{:.1%}".format,
    "ADR (average daily rate)": usd2,
    "RevPAR": usd2,
    "revenue per night": usd,
    "booking lead time": "{:.0f} days".format,
    "cancellation rate": "{:.1%}".format,
}
for name in HOTELS + ["Company"]:
    kpi_guide[name] = [shape_of[k](kpi.loc[row_of[k], name]) for k in kpi_guide["KPI"]]
guide(
    kpi_guide,
    topics=[
        "occupancy",
        "ADR (average daily rate)",
        "RevPAR",
        "revenue per night",
        "booking lead time",
        "cancellation rate",
    ],
)
fixed_per_night = costs["fixed costs per year"] / 365
explain(
    "The hotels' own scorecard",
    why="the two decisions of this project (how many bookings to accept, at what price) are judged in the end by these figures, so they are computed first, from the cleaned export, "
    "exactly as the hotels' own reports define them.",
    good="figures that can be rebuilt from the bookings and that agree with each other: RevPAR is occupancy times ADR, to the cent.",
    bad="an occupancy counted on bookings instead of guests who arrived, or an ADR that includes bookings that never paid.",
    here=f"{DOWNTOWN} fills {kpi.loc['occupancy', DOWNTOWN]:.1%} of its rooms at {usd2(kpi.loc['ADR', DOWNTOWN])}, a RevPAR of {usd2(kpi.loc['RevPAR', DOWNTOWN])}; {AIRPORT} fills "
    f"{kpi.loc['occupancy', AIRPORT]:.1%} at {usd2(kpi.loc['ADR', AIRPORT])}, a RevPAR of {usd2(kpi.loc['RevPAR', AIRPORT])}. An average night brings {usd(kpi.loc['revenue per night', DOWNTOWN])} "
    f"at {DOWNTOWN}, where the fixed costs are {usd(fixed_per_night[DOWNTOWN])} a night, and {usd(kpi.loc['revenue per night', AIRPORT])} at {AIRPORT}, against {usd(fixed_per_night[AIRPORT])}. "
    f"Half of the bookings are made at least {kpi.loc['booking lead time (median days)', 'Company']:.0f} days ahead, and {kpi.loc['cancellation rate', 'Company']:.1%} are cancelled before the "
    f"arrival; another {kpi.loc['no-show rate', 'Company']:.1%} simply do not turn up.",
    plain="both hotels are about three quarters full on average. That average hides the nights that matter, which is what the next charts are for.",
    topics=["EDA"],
)

# %% [markdown]
# ### 4.1 · Two hotels with opposite calendars

# %%
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
by_month = night.groupby(["hotel", night["date"].dt.month]).agg(
    occupied=("occupied", "sum"), rooms=("rooms", "sum"), revenue=("room_revenue", "sum")
)
by_month["occupancy"], by_month["ADR"], by_month["RevPAR"] = (
    by_month["occupied"] / by_month["rooms"],
    by_month["revenue"] / by_month["occupied"],
    by_month["revenue"] / by_month["rooms"],
)
by_day = night.groupby(["hotel", "weekday"]).agg(
    occupied=("occupied", "sum"), rooms=("rooms", "sum"), revenue=("room_revenue", "sum")
)
by_day["occupancy"], by_day["RevPAR"] = by_day["occupied"] / by_day["rooms"], by_day["revenue"] / by_day["rooms"]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
for name in HOTELS:
    axes[0].plot(range(1, 13), by_month.loc[name, "occupancy"], marker="o", color=HOTEL_COLOUR[name], label=name)
    axes[1].plot(range(1, 13), by_month.loc[name, "ADR"], marker="o", color=HOTEL_COLOUR[name], label=name)
width = 0.38
for k, name in enumerate(HOTELS):
    axes[2].bar(np.arange(7) + (k - 0.5) * width, by_day.loc[name, "RevPAR"], width, color=HOTEL_COLOUR[name], label=name)
axes[0].set(title="Occupancy by month", xticks=range(1, 13), ylim=(0.5, 1.0))
axes[0].set_xticklabels(month_names)
axes[0].yaxis.set_major_formatter(pct_axis)
axes[1].set(title="ADR by month (dollars per occupied room)", xticks=range(1, 13))
axes[1].set_xticklabels(month_names)
axes[1].yaxis.set_major_formatter(usd_axis)
axes[2].set(title="RevPAR by day of the week", xticks=range(7))
axes[2].set_xticklabels(day_names)
axes[2].yaxis.set_major_formatter(usd_axis)
axes[0].legend(frameon=False)
axes[1].legend(frameon=False, loc="center")
axes[2].legend(frameon=False)
plt.tight_layout()
plt.show()
peak = {name: by_month.loc[name, "occupancy"].idxmax() for name in HOTELS}
low = {name: by_month.loc[name, "occupancy"].idxmin() for name in HOTELS}
best_day = {name: by_day.loc[name, "RevPAR"].idxmax() for name in HOTELS}
worst_day = {name: by_day.loc[name, "RevPAR"].idxmin() for name in HOTELS}
explain(
    "Seasons and weekdays, hotel by hotel",
    why="a rule for accepting bookings or a price that is right on average can be wrong every single night, if the nights are of two kinds. The first thing to know is when each hotel "
    "is full and when it is not.",
    good="a clear pattern that the business can explain (who travels when), so that the busy nights can be told in advance.",
    bad="treating the two hotels as one, or a year as 365 equal nights.",
    here=f"{DOWNTOWN} is fullest in {month_names[peak[DOWNTOWN] - 1]} ({by_month.loc[(DOWNTOWN, peak[DOWNTOWN]), 'occupancy']:.0%}) and emptiest in {month_names[low[DOWNTOWN] - 1]} "
    f"({by_month.loc[(DOWNTOWN, low[DOWNTOWN]), 'occupancy']:.0%}); {AIRPORT} is the opposite: fullest in {month_names[peak[AIRPORT] - 1]} ({by_month.loc[(AIRPORT, peak[AIRPORT]), 'occupancy']:.0%}) "
    f"and emptiest in {month_names[low[AIRPORT] - 1]} ({by_month.loc[(AIRPORT, low[AIRPORT]), 'occupancy']:.0%}). The rates follow the same calendar. Inside the week, {DOWNTOWN} earns "
    f"{usd(by_day.loc[(DOWNTOWN, best_day[DOWNTOWN]), 'RevPAR'])} per available room on a {day_names[best_day[DOWNTOWN]]} and {usd(by_day.loc[(DOWNTOWN, worst_day[DOWNTOWN]), 'RevPAR'])} on a "
    f"{day_names[worst_day[DOWNTOWN]]}; {AIRPORT} barely notices the day.",
    plain="the city hotel lives on business weeks in spring and autumn, the airport hotel on summer flights. What is a busy night for one is a quiet night for the other.",
)

# %% [markdown]
# ### 4.2 · The nights that are full on paper and not in the morning
#
# The night log says on which nights the booking engine turned requests away because the hotel was full. The
# bookings say how many rooms were slept in on those same nights.

# %%
night["turned"] = night["turned_away"] > 0
night["empty"] = night["rooms"] - night["occupied"]
full_view = night[night["turned"]].groupby("hotel").agg(nights=("date", "size"), requests_turned_away=("turned_away", "sum"), empty_rooms=("empty", "mean"), with_empty=("empty", lambda s: (s > 0).mean()),
                                                         occupancy=("occupancy", "mean")).loc[HOTELS]  # fmt: skip
full_view.insert(1, "share of nights", full_view["nights"] / night.groupby("hotel").size().loc[HOTELS])
event_view = (
    night[night["event"]]
    .groupby("hotel")
    .agg(nights=("date", "size"), turned=("turned", "mean"), occupancy=("occupancy", "mean"), empty_rooms=("empty", "mean"))
    .loc[HOTELS]
)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
turned_month = night.groupby(["hotel", night["date"].dt.month])["turned"].mean()
for k, name in enumerate(HOTELS):
    axes[0].bar(np.arange(1, 13) + (k - 0.5) * width, turned_month.loc[name], width, color=HOTEL_COLOUR[name], label=name)
axes[0].set(title="Share of nights on which requests were turned away", xticks=range(1, 13))
axes[0].set_xticklabels(month_names)
axes[0].yaxis.set_major_formatter(pct_axis)
axes[0].legend(frameon=False)
bins = np.arange(-0.5, 31.5, 1)
for name in HOTELS:
    axes[1].hist(
        night.loc[night["turned"] & (night["hotel"] == name), "empty"].clip(upper=30),
        bins=bins,
        histtype="step",
        linewidth=2,
        color=HOTEL_COLOUR[name],
        label=name,
    )
axes[1].set(
    title="Rooms left empty on those nights",
    xlabel="rooms empty when the night was over (30 = 30 or more)",
    ylabel="nights",
)
axes[1].legend(frameon=False)
plt.tight_layout()
plt.show()
turned_total = int(night["turned_away"].sum())
explain(
    "The problem in one chart",
    why="this is the question of the project seen from the hotel's side. If the nights on which guests were refused ended full, there would be nothing to fix.",
    good="nights that turn requests away end with every room occupied.",
    bad="requests refused in the weeks before, and rooms empty on the night.",
    here=f"in three years the booking engine turned away {turned_total:,} requests. {DOWNTOWN} refused requests for {full_view.loc[DOWNTOWN, 'nights']:,.0f} nights ({full_view.loc[DOWNTOWN, 'share of nights']:.0%} of all "
    f"nights) and ended those nights with {full_view.loc[DOWNTOWN, 'empty_rooms']:.1f} rooms empty on average; {AIRPORT} did so for {full_view.loc[AIRPORT, 'nights']:,.0f} nights "
    f"({full_view.loc[AIRPORT, 'share of nights']:.0%}), with {full_view.loc[AIRPORT, 'empty_rooms']:.1f} rooms empty. In the conference weeks {DOWNTOWN} refuses requests on "
    f"{event_view.loc[DOWNTOWN, 'turned']:.0%} of the nights and still ends them {event_view.loc[DOWNTOWN, 'occupancy']:.0%} full. Not every empty room could have been sold (a request "
    f"for three nights is refused if one of them is full), which is why the size of the prize is measured by replaying the requests, in chapter 9, and not from this chart.",
    plain="on its best nights the hotel says no to guests for weeks, and then wakes up with empty rooms. Those rooms belonged to bookings that fell through too late to be sold again.",
)

# %% [markdown]
# ### 4.3 · Who does not arrive, and when they say so

# %%
outcome_by = {
    col: bookings.groupby(col)[["cancelled", "no_show"]].mean().assign(bookings=bookings.groupby(col).size())
    for col in ("channel", "deposit_type", "hotel")
}
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1.1, 0.9, 1.2]})
for ax, col, order, title in (
    (axes[0], "channel", CHANNELS, "By sales channel"),
    (axes[1], "deposit_type", DEPOSITS, "By deposit type"),
):
    table = outcome_by[col].loc[order]
    ax.barh(range(len(order)), table["cancelled"], color=ORANGE, label="cancelled")
    ax.barh(range(len(order)), table["no_show"], left=table["cancelled"], color=PINK, label="did not turn up")
    for i, name in enumerate(order):
        ax.text(
            table.loc[name, ["cancelled", "no_show"]].sum() + 0.008,
            i,
            f"{table.loc[name, ['cancelled', 'no_show']].sum():.0%}",
            va="center",
            fontsize=9,
        )
    ax.set(
        title=f"Did not arrive · {title.lower()}",
        yticks=range(len(order)),
        xlim=(0, max(0.5, table[["cancelled", "no_show"]].sum(axis=1).max() + 0.07)),
    )
    ax.set_yticklabels([name.replace("Online travel agency", "Online agency") for name in order])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(pct_axis)
axes[1].legend(frameon=False, loc="lower right")
ahead = (bookings["arrival_date"] - bookings["status_date"]).dt.days[bookings["cancelled"]]
flexible_cancel = bookings.loc[bookings["cancelled"], "deposit_type"].eq("Flexible")
day_bins = np.arange(-0.5, 31.5, 1)
axes[2].hist(
    [ahead[flexible_cancel & (ahead <= 30)], ahead[~flexible_cancel & (ahead <= 30)]],
    bins=day_bins,
    stacked=True,
    color=[BLUE, GREEN],
    label=["flexible", "with a deposit or non-refundable"],
)
axes[2].set(
    title="When bookings are cancelled: the last 30 days",
    xlabel="days before the arrival (0 = the day itself)",
    ylabel="cancellations",
)
axes[2].invert_xaxis()
axes[2].legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.show()
late_share = float((ahead <= 1).mean())
late_of_bookings = float((ahead <= 1).sum() / len(bookings))
median_lead = bookings.groupby("channel")["lead_time"].median()
worst_channel, best_channel = (
    outcome_by["channel"][["cancelled", "no_show"]].sum(axis=1).idxmax(),
    outcome_by["channel"][["cancelled", "no_show"]].sum(axis=1).idxmin(),
)
rate_of = lambda col, name: float(outcome_by[col].loc[name, ["cancelled", "no_show"]].sum())  # noqa: E731
explain(
    "Three things the hotels can see before any model",
    why="the charts say where to look: which bookings are fragile, and whether the room comes back in time to be sold again. A cancellation three weeks ahead costs nothing, the "
    "room is sold to somebody else. A cancellation on the last day, or a guest who never appears, leaves a room empty.",
    good="differences large enough to act on, and that make business sense.",
    bad="averages that look alike across groups (nothing to learn), or a difference that exists only because one group books much earlier than the other, which the charts cannot "
    "tell apart and the model in chapter 7 has to.",
    here=f"by channel, {rate_of('channel', worst_channel):.0%} of the bookings of the {worst_channel.lower()} channel do not arrive, against {rate_of('channel', best_channel):.0%} of the "
    f"{best_channel.lower()} ones. By deposit, {rate_of('deposit_type', 'Flexible'):.0%} of flexible bookings fall through and {rate_of('deposit_type', 'Non-refundable'):.0%} of the "
    f"non-refundable ones. And the timing: cancellations trickle in at a steady pace for weeks ({float((ahead > 30).mean()):.0%} of them more than 30 days ahead, not drawn) and then jump: "
    f"{late_share:.0%} of all cancellations arrive on the day of arrival or the day before, almost all of them flexible. Together with the "
    f"no-shows, {late_of_bookings + bookings['no_show'].mean():.1%} of all bookings disappear when it is too late to sell the room again. Channels also book at different distances: "
    f"half of the corporate bookings are made within {median_lead['Corporate']:.0f} days of the stay, half of the travel agents' more than {median_lead['Travel agent']:.0f} days ahead.",
    plain="bookings that cost nothing to drop are dropped often, and a good part of them at the last minute. That last-minute part is the one that empties rooms.",
)


# %% [markdown]
# ## 5 · What moves the rate and the cancellations: statistical tests
#
# The charts suggested differences. A test says whether a difference could be an accident of these particular
# bookings, and an effect size says whether it is large enough to matter. With 120,000 bookings almost any
# difference passes a test, so in this chapter the effect size is the figure to read, and every test states the
# assumptions it needs and whether they hold.
#
# ### 5.1 · Does the season mean the same thing in both hotels? Two-way ANOVA
#
# The rate depends on the hotel and on the season. A one-way ANOVA could test each of them separately, and would
# miss the question that matters for pricing: is the effect of the season the same in the two hotels? A two-way
# ANOVA asks the three questions at once: hotel, season, and their **interaction**. The unit is the average rate of
# one hotel in one full week (nights of the same week look alike, so a week is a fairer unit than a night).

# %%
chapter("5 · What moves the rate and the cancellations: statistical tests")
week_start = night["date"].dt.to_period("W").dt.start_time
weekly = (
    night.assign(week=week_start)
    .groupby(["hotel", "week"], as_index=False, sort=False)
    .agg(revenue=("room_revenue", "sum"), occupied=("occupied", "sum"), nights=("date", "size"))
)
weekly = weekly[weekly["nights"] == 7].copy()
weekly["adr"] = weekly["revenue"] / weekly["occupied"]
weekly["season"] = (weekly["week"] + pd.Timedelta(days=3)).dt.month.map(
    sim.SEASON_OF_MONTH
)  # the season of the week's Thursday
anova = factorial.two_way(weekly, "adr", "hotel", "season", order="week")
cell_view = anova.cells.pivot(index="hotel", columns="season", values="mean").loc[HOTELS, SEASONS]
cell_sd = anova.cells.pivot(index="hotel", columns="season", values="sd").loc[HOTELS, SEASONS]
cell_n = anova.cells.pivot(index="hotel", columns="season", values="n").loc[HOTELS, SEASONS]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
for name in HOTELS:
    axes[0].errorbar(
        range(4),
        cell_view.loc[name],
        yerr=1.96 * cell_sd.loc[name] / np.sqrt(cell_n.loc[name]),
        marker="o",
        color=HOTEL_COLOUR[name],
        label=name,
        capsize=3,
        ecolor=INK,
        elinewidth=0.9,
    )
axes[0].set(title="Average weekly rate by season: the lines are not parallel", xticks=range(4), ylabel="ADR of the week")
axes[0].set_xticklabels(SEASONS)
axes[0].yaxis.set_major_formatter(usd_axis)
axes[0].legend(frameon=False)
axes[1].hist(anova.residuals, bins=30, color=GREY)
axes[1].set(
    title="What the model leaves unexplained",
    xlabel="residual: weekly rate minus the average of its hotel and season (dollars)",
    ylabel="hotel-weeks",
)
plt.tight_layout()
plt.show()
anova_view = anova.table.copy()
for column in ("sum of squares", "mean square"):
    anova_view[column] = anova_view[column].map("{:,.0f}".format)
anova_view["F"] = anova_view["F"].map(lambda v: "" if np.isnan(v) else f"{v:,.1f}")
anova_view["p"] = anova_view["p"].map(lambda v: "" if np.isnan(v) else stats.fmt_p(v))
for column in ("eta squared", "partial eta squared", "partial omega squared"):
    anova_view[column] = anova_view[column].map(lambda v: "" if np.isnan(v) else f"{v:.3f}")
guide(anova_view)
INTERACTION = "hotel × season"
term = anova.results
f_line = (
    lambda r: f"F({r.extra['df'][0]}, {r.extra['df'][1]}) = {r.statistic:,.0f}, p {stats.fmt_p(r.p)}, partial eta squared {r.effect:.2f} ({r.effect_size})"
)  # noqa: E731
sturdy = factorial.robust(weekly, "adr", "hotel", "season")
log_anova = factorial.two_way(weekly.assign(log_adr=np.log(weekly["adr"])), "log_adr", "hotel", "season", order="week")
simple = factorial.simple_effects(weekly, "adr", "hotel", "season")
failed = [name for name, ok, _ in anova.assumptions if not ok]
explain(
    "Two-way ANOVA: hotel, season and the two together",
    why="if the season moved the rate of both hotels in the same way, one seasonal price plan would do for the company, and the lines of the chart would be parallel. The "
    "interaction term measures how far they are from parallel. The test compares the variation each term explains with the variation left inside the cells (the F statistic), "
    "and partial eta squared says what share of the variation not explained by the other terms each one accounts for.",
    good="residuals close to normal, the same spread in every cell and weeks that do not repeat each other: then the three p-values can be read as they are. A large partial eta "
    "squared for the interaction means the two factors cannot be read separately.",
    bad="reading the 'effect of the season' from a table of averages when the interaction is large: that average describes neither hotel. Or trusting the p-values when the "
    "assumptions fail without checking them another way.",
    here=f"{len(weekly)} hotel-weeks in {anova.cells.shape[0]} cells. Assumptions: {' '.join(f'{chr(10003) if ok else chr(10007)} {name} ({detail}).' for name, ok, detail in anova.assumptions)} "
    f"Results: hotel, {f_line(term['hotel'])}; season, {f_line(term['season'])}; hotel × season, {f_line(term[INTERACTION])}. "
    + (
        f"Because {len(failed)} of the {len(anova.assumptions)} checks failed, the three tests were repeated with standard errors that do not need equal variances (HC3): F {sturdy['hotel'].statistic:,.0f}, "
        f"{sturdy['season'].statistic:,.0f} and {sturdy[INTERACTION].statistic:,.0f}, all with p {stats.fmt_p(max(r.p for r in sturdy.values()))}; and on the logarithm of the rate, where the "
        f"interaction keeps a partial eta squared of {log_anova.results[INTERACTION].effect:.2f}. The conclusion does not depend on the assumption that failed. "
        if failed
        else ""
    )
    + f"The interaction is not a detail: it explains {term[INTERACTION].extra['eta_squared']:.0%} of all the variation in weekly rates, against {term['season'].extra['eta_squared']:.0%} for "
    f"the season on its own.",
    plain="yes, the hotel matters and the season matters, but above all the season means opposite things in the two hotels. There is no such thing as 'the high season' of this "
    "company.",
    topics=["two-way ANOVA", "eta squared"],
)
simple_view = simple.assign(**{"Welch F": simple["Welch F"].map("{:,.0f}".format), "p": simple["p"].map(stats.fmt_p), "p (Holm)": simple["p (Holm)"].map(stats.fmt_p), "eta squared": simple["eta squared"].map("{:.2f}".format),
                               "gap": simple["gap"].map(usd)})  # fmt: skip
guide(simple_view)
explain(
    "Simple effects: the season inside each hotel",
    why="when the interaction is large, the honest reading is one factor inside each level of the other. Here: one test of the season per hotel (Welch's ANOVA, which does not "
    "need equal variances), with the p-values corrected for having run two tests (Holm).",
    good="each hotel gets its own answer, with its own effect size.",
    bad="reporting one seasonal effect for the company.",
    here=f"at {DOWNTOWN} the dearest season is {simple.loc[simple['hotel'] == DOWNTOWN, 'highest'].iloc[0].lower()} and the cheapest {simple.loc[simple['hotel'] == DOWNTOWN, 'lowest'].iloc[0].lower()}, "
    f"{usd(simple.loc[simple['hotel'] == DOWNTOWN, 'gap'].iloc[0])} apart; at {AIRPORT} the dearest is {simple.loc[simple['hotel'] == AIRPORT, 'highest'].iloc[0].lower()} and the cheapest "
    f"{simple.loc[simple['hotel'] == AIRPORT, 'lowest'].iloc[0].lower()}, {usd(simple.loc[simple['hotel'] == AIRPORT, 'gap'].iloc[0])} apart. The season explains "
    f"{simple.loc[simple['hotel'] == DOWNTOWN, 'eta squared'].iloc[0]:.0%} of the weekly rate at {DOWNTOWN} and {simple.loc[simple['hotel'] == AIRPORT, 'eta squared'].iloc[0]:.0%} at {AIRPORT}.",
    plain="summer is the cheap season in the city and the dear one at the airport. Any rule about prices or about full nights has to be written hotel by hotel.",
)

# %% [markdown]
# ### 5.2 · Who does not arrive: categories
#
# Deposit type and sales channel are categories, and so is the outcome (arrived or not). The test for two
# categories is the chi-square test of independence; its effect size is Cramér's V, from 0 (no link) to 1 (one
# category determines the other). For two groups, the odds ratio and the relative risk say how much more often.

# %%
arrived_label = np.where(bookings["gone"] == 1, "did not arrive", "arrived")
by_deposit = pd.crosstab(bookings["deposit_type"], arrived_label).loc[DEPOSITS, ["did not arrive", "arrived"]]
by_channel = pd.crosstab(bookings["channel"], arrived_label).loc[CHANNELS, ["did not arrive", "arrived"]]
deposit_test, channel_test = stats.chi2_independence(by_deposit), stats.chi2_independence(by_channel)
for result in (deposit_test, channel_test):
    result.assumptions[1] = ("each booking counted once", True, "one row per booking after removing the duplicates")
display(by_deposit.assign(rate=lambda t: (t["did not arrive"] / t.sum(axis=1)).map("{:.1%}".format)))
deposit_test.show(
    "Deposit type against arriving",
    why="if the kind of deposit is linked to arriving, the deposit policy is itself a lever, and the deposit has to be an input of any model.",
    here=f"With {len(bookings):,} bookings the p-value says little. Cramér's V of {deposit_test.effect:.2f} sits at the border between small and medium on the usual scale: it summarises the whole table in one "
    f"number, and {by_deposit.loc['Flexible'].sum() / len(bookings):.0%} of the bookings are of one kind (flexible), which leaves little for the deposit to tell apart overall. Between two particular groups the difference can still be "
    f"very large, as the comparison below shows.",
    plain="what the guest has paid in advance is clearly tied to whether the guest comes: not a rule without exceptions, but far too strong to ignore.",
    topics=["Cramér's V"],
)
display(by_channel.assign(rate=lambda t: (t["did not arrive"] / t.sum(axis=1)).map("{:.1%}".format)))
channel_test.show(
    "Sales channel against arriving",
    why="the channels differ in who books, how far ahead and under which conditions; a link here says the mix of channels on the books of a night changes how many guests to expect.",
    here=f"Cramér's V is {channel_test.effect:.2f} ({channel_test.effect_size}), {'larger' if channel_test.effect > deposit_test.effect else 'smaller'} than for the deposit.",
    plain="where the booking came from also tells a good deal about whether it will hold.",
)
OTA = "Online travel agency"
ota_direct = by_channel.loc[[OTA, "Direct"]]
flex_nonref = by_deposit.loc[["Flexible", "Non-refundable"]]
or_ota, or_ota_lo, or_ota_hi, rr_ota = stats.odds_ratio(ota_direct)
or_flex, or_flex_lo, or_flex_hi, rr_flex = stats.odds_ratio(flex_nonref)
ratios = pd.DataFrame(
    {
        "comparison": [f"{OTA} against Direct", "Flexible against Non-refundable"],
        "rate of the first": [
            f"{ota_direct.iloc[0, 0] / ota_direct.iloc[0].sum():.1%}",
            f"{flex_nonref.iloc[0, 0] / flex_nonref.iloc[0].sum():.1%}",
        ],
        "rate of the second": [
            f"{ota_direct.iloc[1, 0] / ota_direct.iloc[1].sum():.1%}",
            f"{flex_nonref.iloc[1, 0] / flex_nonref.iloc[1].sum():.1%}",
        ],
        "relative risk": [f"{rr_ota:.2f}", f"{rr_flex:.2f}"],
        "odds ratio": [f"{or_ota:.2f}", f"{or_flex:.2f}"],
        "95% interval of the odds ratio": [f"{or_ota_lo:.2f} to {or_ota_hi:.2f}", f"{or_flex_lo:.2f} to {or_flex_hi:.2f}"],
    }
)
guide(ratios)
explain(
    "Odds ratio and relative risk: two ways of saying 'how much more often'",
    why="the relative risk divides two rates: it is what people mean by 'twice as likely'. The odds ratio divides two odds (those who did not arrive for each one who did); it is "
    "what a logistic regression estimates, so the model of chapter 7 speaks in odds ratios. When the outcome is rare the two almost coincide; when it is common, as here, the odds "
    "ratio is much further from 1 and must not be read as 'times more likely'.",
    good="both reported with the two rates next to them, and an interval that stays away from 1.",
    bad="an odds ratio quoted as if it were a relative risk, which overstates the difference whenever the outcome is common.",
    here=f"a booking from an online agency is {rr_ota:.1f} times as likely not to arrive as a direct one (relative risk), while the odds ratio is {or_ota:.1f}. A flexible booking is "
    f"{rr_flex:.1f} times as likely to fall through as a non-refundable one, and the odds ratio is {or_flex:.1f}.",
    plain="online-agency bookings fall through about two and a half times as often as direct ones, and flexible ones about seven times as often as prepaid ones. The larger "
    "'odds' figures describe the same facts on another scale.",
    topics=["odds ratio and relative risk"],
)

# %% [markdown]
# ### 5.3 · Lead time: the longer the wait, the more bookings fall through
#
# Lead time is a number, and a very skewed one: most bookings are made a few weeks ahead and a few almost a year
# ahead. Two tests compare the lead times of the bookings that fell through and of those that arrived, one on
# ranks and one on means, each with its own effect size.

# %%
lead_gone, lead_came = bookings.loc[bookings["gone"] == 1, "lead_time"].to_numpy(float), bookings.loc[
    bookings["gone"] == 0, "lead_time"
].to_numpy(float)
skew_raw, skew_log = float(st.skew(bookings["lead_time"])), float(st.skew(np.log1p(bookings["lead_time"])))
ranks = stats.mann_whitney(lead_gone, lead_came)
ranks.assumptions[0] = ("observations are independent", True, "one row per booking")
means_log = stats.two_means(np.log1p(lead_gone), np.log1p(lead_came), equal_var=False)
d_raw = stats.cohen_d(lead_gone, lead_came)
ranks.show(
    "Mann-Whitney U on the lead time",
    why=f"the lead time has a skewness of {skew_raw:.1f} (0 would be symmetric), so a comparison of means would be driven by the few bookings made many months ahead. The Mann-Whitney "
    f"test only uses the order of the values. Its effect size, the rank-biserial r, has a direct reading: take one booking that fell through and one that arrived, at random; r is the "
    f"share of such pairs in which the first had the longer lead time, minus the share in which it had the shorter.",
    here=f"The median lead time of the bookings that fell through is {np.median(lead_gone):.0f} days, against {np.median(lead_came):.0f} for those that arrived. In "
    f"{ranks.extra['p_a_greater']:.0%} of the pairs the booking that fell through was made earlier.",
    plain=f"take a booking that fell through and one that did not: about {round(10 * ranks.extra['p_a_greater']):.0f} times out of ten, the one that fell through had been waiting longer.",
    topics=["rank-biserial r"],
)
means_log.show(
    "Welch's t-test on the logarithm of the lead time",
    why=f"a test of means is also possible after taking logarithms, which brings the skewness down to {skew_log:.1f}. Welch's version does not assume the two groups have the same "
    f"spread. Its effect size is Cohen's d: the difference between the two means, in units of the spread between bookings.",
    here=f"On the raw days Cohen's d would be {d_raw:.2f}; on the log scale it is {means_log.effect:.2f}. The two are not comparable, which is a reason to say on which scale a d was computed.",
    plain=f"measured in 'typical differences between two bookings', the bookings that fall through sit {means_log.effect:.1f} units further from their arrival date: a large gap by any convention.",
    topics=["Cohen's d"],
)

# %% [markdown]
# ### 5.4 · The planted truth: a constant risk per day
#
# The simulator gave every booking a small chance of being cancelled on each day it waits. If that is how
# cancellations work, two things must be visible in the data. The share of bookings that fall through must rise
# with the lead time along the planted curve. And the share that survives must fall by the same proportion every
# day, which on a logarithmic axis is a straight line.

# %%
pool_row = (
    pd.Series(hidden["pool_row"], index=raw["booking_id"].to_numpy())
    .groupby(level=0)
    .first()
    .reindex(bookings["booking_id"])
    .to_numpy()
)
true_p, true_daily = sim.true_gone(
    world, pool_row
)  # only the simulator knows these two columns; they are used to score, never to fit
lead_edges = [-1, 1, 3, 7, 14, 21, 30, 45, 60, 90, 120, 180, 365]
lead_bin = pd.cut(bookings["lead_time"], lead_edges)
lead_curve = (
    bookings.assign(truth=true_p, bin=lead_bin)
    .groupby(["deposit_type", "bin"], observed=True)
    .agg(bookings=("gone", "size"), observed=("gone", "mean"), truth=("truth", "mean"), lead=("lead_time", "mean"))
    .reset_index()
)
flexible = bookings["deposit_type"].eq("Flexible") & bookings["lead_time"].between(3, 120)
week_bin = (bookings["lead_time"] // 7) * 7 + 3.5
survival = (
    bookings[flexible]
    .assign(daily=true_daily[flexible.to_numpy()], lead_mid=week_bin[flexible])
    .groupby(["channel", "lead_mid"])
    .agg(bookings=("gone", "size"), arrived=("gone", lambda s: 1 - s.mean()), daily=("daily", "mean"))
    .reset_index()
)
survival = survival[survival["bookings"] >= 150]
daily_risk = []
for name in CHANNELS:
    part = survival[survival["channel"] == name]
    if len(part) >= 4:
        slope, intercept = np.polyfit(part["lead_mid"], np.log(part["arrived"]), 1, w=np.sqrt(part["bookings"]))
        planted_rate = float(np.average(part["daily"], weights=part["bookings"]))
        daily_risk.append((name, len(part), -slope, planted_rate, intercept))
daily_risk = pd.DataFrame(daily_risk, columns=["channel", "points", "estimated", "planted", "intercept"]).set_index(
    "channel"
)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.1))
for colour, name in zip((BLUE, GREEN, AMBER), DEPOSITS):
    part = lead_curve[lead_curve["deposit_type"] == name]
    axes[0].plot(part["lead"], part["truth"], color=colour, lw=1.6)
    axes[0].scatter(part["lead"], part["observed"], color=colour, s=28, label=name, zorder=3)
axes[0].set(
    title="Share of bookings that did not arrive, by lead time",
    xlabel="days between booking and arrival",
    xscale="symlog",
    xlim=(-0.2, 400),
)
axes[0].set_xticks([0, 1, 3, 7, 14, 30, 60, 120, 365])
axes[0].set_xticklabels(["0", "1", "3", "7", "14", "30", "60", "120", "365"])
axes[0].yaxis.set_major_formatter(pct_axis)
axes[0].legend(frameon=False, title="dots: observed · lines: planted")
channel_colour = dict(zip(CHANNELS, (GREEN, BLUE, ORANGE, PINK)))
for name in daily_risk.index:
    part = survival[survival["channel"] == name]
    axes[1].scatter(
        part["lead_mid"],
        part["arrived"],
        color=channel_colour[name],
        s=22,
        label=name.replace("Online travel agency", "Online agency"),
        zorder=3,
    )
    xs = np.array([part["lead_mid"].min(), part["lead_mid"].max()])
    axes[1].plot(
        xs,
        np.exp(daily_risk.loc[name, "intercept"] - daily_risk.loc[name, "estimated"] * xs),
        color=channel_colour[name],
        lw=1.4,
    )
axes[1].set(
    title="Flexible bookings still arriving (logarithmic axis)", xlabel="days between booking and arrival", yscale="log"
)
axes[1].set_yticks([0.15, 0.2, 0.3, 0.5, 0.7, 1.0])
axes[1].yaxis.set_major_formatter(pct_axis)
axes[1].yaxis.set_minor_formatter(plt.NullFormatter())
axes[1].legend(frameon=False)
plt.tight_layout()
plt.show()
risk_view = pd.DataFrame({"channel": daily_risk.index, "estimated chance of cancelling per day": daily_risk["estimated"].map("{:.2%}".format).to_numpy(), "planted by the simulator": daily_risk["planted"].map("{:.2%}".format).to_numpy(),
                          "a booking made 30 days ahead loses": (1 - np.exp(-30 * daily_risk["estimated"])).map("{:.0%}".format).to_numpy()})  # fmt: skip
guide(risk_view)
flex_curve = lead_curve[lead_curve["deposit_type"] == "Flexible"].set_index("bin")
curve_gap = float(
    (lead_curve["observed"] - lead_curve["truth"]).abs().mul(lead_curve["bookings"]).sum() / lead_curve["bookings"].sum()
)
explain(
    "The true link between lead time and cancellation",
    why="the brief of this project asks for a known relationship between lead time and cancellation. Knowing its shape matters for two reasons: it says how lead time should enter "
    "a model (not as a straight line on the probability), and it makes one prediction that the rest of the project uses: a booking that has survived until today has the same "
    "risk for its remaining days as a new booking made today for the same night.",
    good="the observed shares follow the planted curve, and the survival on a logarithmic axis is a straight line whose slope is the daily risk.",
    bad="dots far from the curve (the simulator does not do what it says), or a model that treats 10 days and 100 days as ten times apart on the probability.",
    here=f"flexible bookings made up to a day ahead fall through {flex_curve['observed'].iloc[0]:.0%} of the time, those made three to four weeks ahead {flex_curve['observed'].iloc[5]:.0%}, "
    f"and those made more than six months ahead {flex_curve['observed'].iloc[-1]:.0%}. The observed shares are on average {curve_gap:.1%} away from the planted ones. On the logarithmic "
    f"axis the points of each channel lie on a line: a direct flexible booking has about a {daily_risk.loc['Direct', 'estimated']:.2%} chance of being cancelled each day it waits "
    f"(planted: {daily_risk.loc['Direct', 'planted']:.2%}) and one from an online agency {daily_risk.loc[OTA, 'estimated']:.2%} (planted: {daily_risk.loc[OTA, 'planted']:.2%}; the estimate "
    f"is a little low because among bookings made long ahead the ones still standing are the sturdier guests, a selection a model with more inputs can undo).",
    plain="a booking is like a glass on the edge of a table: every day it stays there it can fall, with the same small chance. That is why bookings made long ahead are the ones "
    "that fall most, and why what matters about a booking today is how many days it still has to wait.",
)


# %% [markdown]
# ## 6 · Data preparation: one question per booking and per day
#
# ### 6.1 · What exactly the model is asked
#
# A classifier of cancellations is usually asked one question per booking, on the day it is made: will this guest
# arrive? A hotel needs more. To know how many guests to expect on a night, it has to ask about every booking on
# its books **today**, and a booking made six weeks ago that is still alive two days before arrival is not the
# booking it was. So the learning table has one row for the day each booking was made, and one more for each
# checkpoint at which it was still on the books, with the days left at that moment. The answer is the same in all
# of them: did the guest arrive?

# %%
chapter("6 · Data preparation: one question per booking and per day")
learn = bk.landmarks(bookings)
cancel_ahead = (bookings["arrival_date"] - bookings["status_date"]).dt.days
sample_booking = bookings[
    bookings["cancelled"] & bookings["lead_time"].between(38, 44) & cancel_ahead.between(10, 13)
].iloc[0]
sample_rows = learn.loc[
    learn["booking_id"] == sample_booking["booking_id"],
    ["booking_id", "days_left", "at_booking", "channel", "deposit_type", "adr", "gone"],
].sort_values("days_left", ascending=False)
print(
    f"Booking {sample_booking['booking_id']}: made {sample_booking['lead_time']} days before the arrival, cancelled {cancel_ahead[sample_booking.name]} days before it."
)
display(sample_rows)
show_source(bk.landmarks, "How the learning table is built")
rows_per_booking = len(learn) / len(bookings)
late_rows = learn[(learn["days_left"] <= 2) & ~learn["at_booking"]]
explain(
    "From one row per booking to one row per booking and checkpoint",
    why="chapter 5 showed that what matters is how many days a booking still has to wait. Asking the question again at fixed checkpoints ("
    + ", ".join(str(g) for g in bk.CHECKPOINTS)
    + " days before "
    "arrival) teaches the model what a booking is worth at each of those moments, including the two days in which most rooms are lost. Without these rows the model would have to guess "
    "what a travel agent's booking is worth two days before arrival from the few that are made two days before arrival.",
    good="every row uses only what the hotel knows on that day, and the cancellation date is used for one thing only: to know whether the booking was still alive at the checkpoint.",
    bad="a row for a checkpoint at which the booking was already cancelled (the model would learn from a booking that no longer exists), or rows of the same booking on both sides "
    "of the split between learning and scoring.",
    here=f"{len(bookings):,} bookings become {len(learn):,} rows, {rows_per_booking:.1f} per booking. Of the {len(late_rows):,} rows asked with two days or less to go, "
    f"{late_rows['gone'].mean():.1%} end without a guest, against {learn.loc[learn['at_booking'], 'gone'].mean():.1%} on the day of booking. Rows of one booking are not independent, so every "
    f"significance test below uses one row per booking.",
    plain="the model is not asked once whether a guest will come. It is asked again every few days about every booking that is still standing, because that is what the hotel needs "
    "to count its guests.",
)

# %% [markdown]
# ### 6.2 · What the model may see

# %%
inputs = pd.DataFrame(
    [
        (
            "days_left",
            "days from the day of the question to the arrival",
            "the planted truth: every day of waiting is a day at risk",
        ),
        ("hotel", f"{DOWNTOWN} or {AIRPORT}", "different guests"),
        ("channel", "who sold the room", "chapter 5: Cramér's V " + f"{channel_test.effect:.2f}"),
        ("deposit_type", "what was paid in advance", "chapter 5: Cramér's V " + f"{deposit_test.effect:.2f}"),
        ("adr", "the rate of the booking", "a guest who paid more than usual keeps looking for a better price"),
        ("nights, adults, children", "the stay", "families and long stays plan differently"),
        (
            "repeat_guest, previous_cancellations",
            "the guest's history with the hotel",
            "the past of a guest is the best single clue",
        ),
        ("special_requests", "requests written on the booking", "somebody who asks for a cot intends to come"),
        ("month, weekday", "of the arrival", "seasons and the business week"),
    ],
    columns=["input", "what it is", "why it may matter"],
)
guide(inputs)
leak_rows = learn[learn["at_booking"]]
leaky = pd.DataFrame(
    {
        "lead": np.log1p(leak_rows["lead_time"].to_numpy(float)),
        "has a room number": bookings.set_index("booking_id")["room_number"]
        .notna()
        .reindex(leak_rows["booking_id"])
        .to_numpy(float),
    }
)
fit_rows, score_rows = (leak_rows["part"] == "train").to_numpy(), (leak_rows["part"] == "validation").to_numpy()
auc_leaky = roc_auc_score(
    leak_rows["gone"][score_rows],
    LogisticRegression(max_iter=500)
    .fit(leaky[fit_rows], leak_rows["gone"][fit_rows])
    .predict_proba(leaky[score_rows])[:, 1],
)
auc_lead_only = roc_auc_score(leak_rows["gone"][score_rows], leaky.loc[score_rows, "lead"])
explain(
    "No column from the future",
    why="the four columns set aside in chapter 3 are filled in after the outcome. To show what happens when one slips through, a two-input model was fitted with the lead time and "
    "'has a room number'.",
    good="a model whose score on new stays is believable, because each input exists on the day of the question.",
    bad="a score close to perfect. In a real project that is almost never good news: it means the answer is among the inputs.",
    here=f"with the room number, the area under the ROC curve on later stays is {auc_leaky:.3f} (1 is perfect); the lead time alone reaches {auc_lead_only:.3f}. The room number "
    f"is assigned at check-in, so on the day a booking is made it is always empty and the 'perfect' model would say the same thing about everybody. The inputs used from here on "
    f"are the {len(bk.FEATURES)} of the table above; {', '.join(bk.LEAKS)} are never read by a model.",
    plain="a model that reads the room number is reading the answer. It was left out, together with everything else written after the guest arrived or failed to.",
)

# %% [markdown]
# ### 6.3 · Three sets of stays, split by date
#
# A model that will be used on next year's stays has to be scored on stays later than the ones it learned from.
# The stays are split by arrival date into three sets, and all the rows of a booking go to the same set.

# %%
parts = {name: learn[learn["part"] == name] for name in ("train", "validation", "test")}
train, valid, held = parts["train"], parts["validation"], parts["test"]
split_view = pd.DataFrame(
    {
        "set": ["train", "validation", "test"],
        "stays": [
            f"until {bk.VALIDATION_FROM - pd.Timedelta(days=1):%d %b %Y}",
            f"{bk.VALIDATION_FROM:%d %b %Y} to {bk.TEST_FROM - pd.Timedelta(days=1):%d %b %Y}",
            f"all of {YEAR}",
        ],
        "bookings": [f"{int(p['at_booking'].sum()):,}" for p in parts.values()],
        "rows of the learning table": [f"{len(p):,}" for p in parts.values()],
        "did not arrive (per booking)": [f"{p.loc[p['at_booking'], 'gone'].mean():.1%}" for p in parts.values()],
        "used for": [
            "fitting the models",
            "choosing between them, correcting their probabilities, choosing thresholds and limits",
            f"the final score, once: every result in money is on the nights of {YEAR}",
        ],
    }
)
guide(split_view)
booking_sets = learn.groupby("booking_id")["part"].nunique()
explain(
    "A split in time",
    why="a random split would put stays of the same week on both sides and let the model learn each season from itself. Splitting by date reproduces how the model will be used, "
    "and it is the only split that can reveal that guests have changed their habits.",
    good="no booking on two sides, the scoring stays later than the learning stays, and a final set that is looked at once.",
    bad="choosing the model, the correction and the limit on the same stays that are used to report the result: every choice fits those stays a little, and the result is flattered.",
    here=f"{int((booking_sets > 1).sum())} bookings appear in more than one set. The share of bookings that do not arrive rises from "
    f"{train.loc[train['at_booking'], 'gone'].mean():.1%} in the training stays to {valid.loc[valid['at_booking'], 'gone'].mean():.1%} and {held.loc[held['at_booking'], 'gone'].mean():.1%} in the later "
    f"ones. That drift is not noise, and chapter 8 finds where it comes from.",
    plain="the model learns from the stays up to June 2025, is tuned on the second half of 2025 and is examined on 2026, which it never sees before the end.",
)


# %% [markdown]
# ## 7 · Modelling: who will not arrive
#
# The models are built as a ladder, from the simplest thing that could work to the most flexible, so that each
# step has to earn its place:
#
# 1. **Base rate.** Every booking gets the same chance: the share that fell through in the training stays. It
#    knows nothing, and it is the floor.
# 2. **Spreadsheet table (the benchmark).** The share that fell through by deposit type and days left, in a table
#    of 3 x 8 cells. A revenue manager can build it in an afternoon.
# 3. **Logistic regression.** A weighted sum of the inputs turned into a probability. The inputs are prepared by
#    hand from what chapters 4 and 5 showed: the days left and their logarithm, the last two days counted apart for
#    flexible bookings, channel by channel.
# 4. **CatBoost.** Gradient-boosted decision trees: hundreds of small trees, each one correcting the errors of the
#    ones before. It takes the inputs as they are and finds the thresholds and the combinations itself.

# %%
chapter("7 · Modelling: who will not arrive")
BASE, TABLE, LOGIT, BOOST = "Base rate", "Spreadsheet table", "Logistic regression", "CatBoost"
base_rate = float(train["gone"].mean())
rule = bk.rule_table(train)
clock = time.time()
logit_model = bk.fit_logistic(train)
seconds_logit = time.time() - clock
clock = time.time()
boost_model = bk.fit_catboost(train)
seconds_boost = time.time() - clock
predict = {
    BASE: lambda rows: np.full(len(rows), base_rate),
    TABLE: lambda rows: bk.rule_predict(rule, rows),
    LOGIT: lambda rows: logit_model.predict_proba(bk.design(rows))[:, 1],
    BOOST: lambda rows: boost_model.predict_proba(bk.features(rows))[:, 1],
}
p_valid = {name: fn(valid) for name, fn in predict.items()}
y_valid, first_valid = valid["gone"].to_numpy(), valid["at_booking"].to_numpy()
display(rule.map("{:.1%}".format).rename_axis(index="deposit type", columns="days left"))
show_source(bk.design, "The inputs of the logistic regression, prepared by hand")


def score(y, p):
    """Three figures for a set of probabilities: ranking (AUC), accuracy of the probability (Brier), and surprise (log loss)."""
    return {
        "AUC": roc_auc_score(y, p) if np.ptp(p) > 0 else 0.5,
        "Brier": brier_score_loss(y, p),
        "log loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
    }


ladder = pd.DataFrame(
    {
        name: {
            **{f"{k} · on booking": v for k, v in score(y_valid[first_valid], p[first_valid]).items()},
            **{f"{k} · every checkpoint": v for k, v in score(y_valid, p).items()},
        }
        for name, p in p_valid.items()
    }
).T
metric_guide = pd.DataFrame(
    [
        (
            "AUC (area under the ROC curve)",
            "take a booking that fell through and one that arrived: how often does the model give the first the higher chance?",
            "0.5 is a coin, 1 is perfect; above 0.8 is strong for human behaviour",
            "close to 1 (suspect a leak), or high with probabilities that are all too low or too high: AUC only looks at the order",
        ),
        (
            "Brier score",
            "the average squared distance between the probability and what happened (0 or 1)",
            "lower is better; it rewards being right AND being sure only when it is safe to be sure",
            f"not below the base rate's {ladder.loc[BASE, 'Brier · on booking']:.3f}: the model adds nothing",
        ),
        (
            "log loss",
            "the same idea with a heavier penalty for being confidently wrong",
            "lower is better",
            "a model that says 1% and is wrong pays dearly; it explodes with probabilities of 0 or 1",
        ),
    ],
    columns=["measure", "what it is", "good", "bad"],
)
guide(metric_guide)
guide(ladder.map("{:.4f}".format).rename_axis("model").reset_index())
gain_table = ladder.loc[TABLE, "AUC · on booking"] - 0.5
gain_models = ladder.loc[[LOGIT, BOOST], "AUC · on booking"].max() - ladder.loc[TABLE, "AUC · on booking"]
explain(
    "The ladder on the validation stays",
    why="each step is more complex than the one before. Reading them together says how much of the result is common sense (the table) and how much is modelling.",
    good="each step lowers the Brier score and raises the AUC by more than the noise, on stays none of the models has seen.",
    bad="a complex model that only ties the table, or that wins on the stays it was fitted on and nowhere else.",
    here=f"on the day of booking, the table already ranks with an AUC of {ladder.loc[TABLE, 'AUC · on booking']:.3f}: deposit and days left carry most of what can be known. The logistic regression "
    f"reaches {ladder.loc[LOGIT, 'AUC · on booking']:.3f} and CatBoost {ladder.loc[BOOST, 'AUC · on booking']:.3f}; their Brier scores are {ladder.loc[LOGIT, 'Brier · on booking']:.4f} and "
    f"{ladder.loc[BOOST, 'Brier · on booking']:.4f}, against {ladder.loc[TABLE, 'Brier · on booking']:.4f} for the table and {ladder.loc[BASE, 'Brier · on booking']:.4f} for the base rate. "
    f"Fitting took {seconds_logit:.0f} seconds for the logistic regression and {seconds_boost:.0f} for CatBoost, on {len(train):,} rows.",
    plain=f"a spreadsheet gets most of the way there. The two models add about {gain_models:.2f} of AUC on top of the {gain_table:.2f} the table adds to a coin, and they are almost level with each other.",
)

# %% [markdown]
# ### 7.1 · Which model? A significance test, then Occam's razor
#
# The two models are compared on the same bookings, so the comparison must be a paired one. DeLong's test compares
# two areas under the ROC curve computed on the same rows, taking into account that the two models tend to be right
# and wrong about the same bookings. It needs independent rows, so it uses one row per booking: the day it was made.

# %%
y_first = y_valid[first_valid]
duel = compare.delong(y_first, p_valid[LOGIT][first_valid], p_valid[BOOST][first_valid])
duel_table = compare.delong(y_first, p_valid[LOGIT][first_valid], p_valid[TABLE][first_valid])
brier_gap = lambda y, a, b: float(np.mean((a - y) ** 2) - np.mean((b - y) ** 2))  # noqa: E731
gap_lo, gap_hi, _ = stats.bootstrap_ci(
    brier_gap, y_first, p_valid[LOGIT][first_valid], p_valid[BOOST][first_valid], n_boot=1000, seed=SEED
)
auc_gap = duel["auc_a"] - duel["auc_b"]
LEADER = LOGIT if auc_gap >= 0 else BOOST
tied_models = duel["p"] >= stats.ALPHA
CHOSEN = (
    LOGIT if (tied_models or LEADER == LOGIT) else BOOST
)  # the simpler model, unless the complex one is significantly better
fig, ax = plt.subplots(figsize=(5.6, 4.3))
for name, colour in ((TABLE, GREY), (BOOST, ORANGE), (LOGIT, BLUE)):
    fpr, tpr, _ = roc_curve(y_first, p_valid[name][first_valid])
    ax.plot(fpr, tpr, color=colour, lw=1.8, label=f"{name} (AUC {roc_auc_score(y_first, p_valid[name][first_valid]):.3f})")
ax.plot([0, 1], [0, 1], color=INK, lw=0.8, ls=":", label="coin (AUC 0.500)")
ax.set(
    title="ROC curves on the validation stays, one row per booking",
    xlabel="bookings that arrived, flagged by mistake",
    ylabel="bookings that fell through, caught",
)
ax.xaxis.set_major_formatter(pct_axis)
ax.yaxis.set_major_formatter(pct_axis)
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.show()
explain(
    "DeLong's test, and the choice",
    why="two AUCs that differ in the third decimal may or may not be different models. The rule fixed in chapter 2 was: when two answers cannot be told apart, use the simpler one; "
    "and a more complex model has to be significantly better to be chosen. The logistic regression is the simpler of the two: its formula fits on a page, every coefficient can "
    "be read, and it is fitted in seconds.",
    good="a clear winner, or a tie that the simpler model takes.",
    bad="choosing the model with the higher score without asking whether the difference would survive another sample of bookings, or choosing the complex one because it is the "
    "complex one.",
    here=f"on {int(first_valid.sum()):,} bookings, the logistic regression has an AUC of {duel['auc_a']:.4f} and CatBoost {duel['auc_b']:.4f}: a difference of {auc_gap:+.4f}, z = {duel['statistic']:.2f}, "
    f"p {stats.fmt_p(duel['p'])}. The difference in Brier score is {brier_gap(y_first, p_valid[LOGIT][first_valid], p_valid[BOOST][first_valid]):+.5f} (95% interval {gap_lo:+.5f} to {gap_hi:+.5f}; negative favours the "
    f"logistic regression). Against the table the logistic regression is ahead by {duel_table['auc_a'] - duel_table['auc_b']:+.3f} of AUC (p {stats.fmt_p(duel_table['p'])}). "
    + (
        f"The two models cannot be told apart, so the simpler one is kept: {CHOSEN.lower()}."
        if tied_models
        else f"{LEADER} is ahead, and by a margin too small to matter in practice. "
        + (
            "It is also the simpler model, so there is nothing to trade off."
            if LEADER == LOGIT
            else "The complex model is significantly better, so it is kept."
        )
    )
    + " Whether that small difference is worth any money is asked again in chapter 9, in dollars.",
    plain="the simple model, fed with what the charts had shown, is at least as good as the sophisticated one. Understanding the business first did the work that the trees were "
    "expected to do.",
    topics=["Occam's razor"],
)

# %% [markdown]
# ### 7.2 · What the model has learned, one change at a time
#
# A model is easier to trust when its reasoning can be followed. Take one ordinary booking and change one thing at
# a time: the table shows the chance of not arriving that each model gives it.

# %%
reference = {"days_left": 30, "nights": 1, "adults": 1, "children": 0, "repeat_guest": 0, "previous_cancellations": 0, "special_requests": 0, "adr": float(train.loc[train["hotel"] == DOWNTOWN, "adr"].median()),
             "hotel": DOWNTOWN, "channel": "Direct", "deposit_type": "Flexible", "month": 10, "weekday": 1}  # fmt: skip
changes = [
    ("the reference booking: direct, flexible, 30 days ahead, first stay", {}),
    ("made 90 days ahead instead of 30", {"days_left": 90}),
    ("still on the books 7 days before arrival", {"days_left": 7}),
    ("still on the books 2 days before arrival", {"days_left": 2}),
    ("still on the books on the morning of arrival", {"days_left": 0}),
    ("sold by an online agency", {"channel": "Online travel agency"}),
    ("sold by an online agency, 2 days before arrival", {"channel": "Online travel agency", "days_left": 2}),
    ("held by a travel agent, 2 days before arrival", {"channel": "Travel agent", "days_left": 2}),
    ("a corporate booking", {"channel": "Corporate"}),
    ("non-refundable", {"deposit_type": "Non-refundable"}),
    ("with a first night deposit", {"deposit_type": "First night deposit"}),
    ("a guest who has stayed before", {"repeat_guest": 1}),
    ("a guest with two cancellations in the past", {"previous_cancellations": 2}),
    ("with two special requests", {"special_requests": 2}),
    ("at a rate 20% higher", {"adr": 1.2 * reference["adr"]}),
]
variants = pd.DataFrame([{**reference, **change} for _, change in changes])
readings = pd.DataFrame(
    {
        "booking": [label for label, _ in changes],
        LOGIT: predict[LOGIT](variants),
        BOOST: predict[BOOST](variants),
        TABLE: predict[TABLE](variants),
    }
)
guide(readings.assign(**{name: readings[name].map("{:.1%}".format) for name in (LOGIT, BOOST, TABLE)}))
ref_p, far_p, late_p = readings.loc[0, CHOSEN], readings.loc[1, CHOSEN], readings.loc[3, CHOSEN]
explain(
    "Reading the model",
    why="each line changes one input of the same booking, so the difference with the first line is what the model attributes to that input alone, which a chart of averages "
    "cannot give: in the raw data, online-agency bookings are also made earlier.",
    good="directions that match what is known about guests, and a model that has learned the two things the table cannot hold: the guest's history, and what the last two days mean "
    "for each channel.",
    bad="an input whose effect has the wrong sign or an absurd size: a sign of a leak, of two inputs that say the same thing, or of too little data in that corner.",
    here=f"the reference booking has a {ref_p:.0%} chance of not arriving according to the {CHOSEN.lower()}. Made 90 days ahead it would be {far_p:.0%}; if it is still on the books two days "
    f"before arrival, {late_p:.0%}. The same booking from an online agency starts at {readings.loc[5, CHOSEN]:.0%}, and two days before arrival it still has {readings.loc[6, CHOSEN]:.0%}, "
    f"about {readings.loc[6, CHOSEN] / late_p:.1f} times the direct one. Paid in full in advance it is {readings.loc[9, CHOSEN]:.0%}. A guest who has stayed before brings it down to "
    f"{readings.loc[11, CHOSEN]:.0%}; two past cancellations take it up to {readings.loc[12, CHOSEN]:.0%}. The table gives the same {readings.loc[0, TABLE]:.0%} to most of these bookings, "
    f"because it only knows the deposit and the days left.",
    plain="the model has learned what a good receptionist knows: prepaid guests come, regulars come, online-agency bookings are fragile until the last minute, and every day that "
    "passes without a cancellation is good news.",
)


# %% [markdown]
# ## 8 · Calibration: can the probabilities be counted?
#
# A model that ranks well is enough to decide which bookings to worry about first. The hotel needs more: to know
# how many guests to expect on a night, it will **add up** the chances of all the bookings on the books. That only
# works if the chances are right as numbers: of all the bookings the model gives 20%, about 20% must really fall
# through. A model with that property is called calibrated, and a model can rank perfectly and still be badly
# calibrated.

# %%
chapter("8 · Calibration: can the probabilities be counted?")
raw_p = {name: {part: predict[name](rows) for part, rows in parts.items()} for name in (LOGIT, BOOST, TABLE)}
channel_valid = valid["channel"].to_numpy()
p_first, y_first, c_first = raw_p[CHOSEN]["validation"][first_valid], y_valid[first_valid], channel_valid[first_valid]
ece_raw = cal.ece(y_first, p_first)


def channel_gaps(y, p, channel):
    """Per channel: bookings, what the model expected, what happened, and how many standard deviations apart the two are."""
    rows = []
    for name in CHANNELS:
        k = channel == name
        expected, happened, spread = p[k].sum(), y[k].sum(), np.sqrt((p[k] * (1 - p[k])).sum())
        rows.append(
            (name, int(k.sum()), p[k].mean(), y[k].mean(), y[k].mean() - p[k].mean(), (happened - expected) / spread)
        )
    return pd.DataFrame(rows, columns=["channel", "bookings", "predicted", "observed", "gap", "z"]).set_index("channel")


gaps_raw = channel_gaps(y_first, p_first, c_first)
first_rows = learn[learn["at_booking"]].copy()
first_rows["raw"] = predict[CHOSEN](first_rows)
first_rows["month_start"] = first_rows["arrival_date"].dt.to_period("M").dt.start_time
monthly = (
    first_rows[first_rows["arrival_date"] < bk.TEST_FROM]
    .groupby(["channel", "month_start"])
    .agg(observed=("gone", "mean"), predicted=("raw", "mean"), bookings=("gone", "size"))
)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1, 1.35]})
curve_raw = cal.reliability(y_first, p_first, bins=10)
axes[0].plot([0, 1], [0, 1], color=INK, lw=0.8, ls=":")
axes[0].plot(curve_raw["predicted"], curve_raw["observed"], marker="o", color=BLUE)
axes[0].set(
    title="Reliability curve on the validation stays",
    xlabel="chance of not arriving given by the model",
    ylabel="share that did not arrive",
    xlim=(0, 1),
    ylim=(0, 1),
)
axes[0].xaxis.set_major_formatter(pct_axis)
axes[0].yaxis.set_major_formatter(pct_axis)
for name, colour in ((OTA, ORANGE), ("Direct", BLUE)):
    part = monthly.loc[name]
    axes[1].plot(
        part.index,
        part["observed"],
        color=colour,
        lw=1.8,
        label=f"{name.replace('Online travel agency', 'Online agency')}: observed",
    )
    axes[1].plot(
        part.index,
        part["predicted"],
        color=colour,
        lw=1.4,
        ls="--",
        label=f"{name.replace('Online travel agency', 'Online agency')}: the model",
    )
axes[1].axvline(bk.VALIDATION_FROM, color=INK, lw=0.8, ls=":")
axes[1].annotate(
    "end of the training stays",
    (bk.VALIDATION_FROM, axes[1].get_ylim()[0]),
    xytext=(4, 6),
    textcoords="offset points",
    fontsize=8.5,
)
axes[1].set(title="Share that did not arrive, by month of the stay")
axes[1].yaxis.set_major_formatter(pct_axis)
axes[1].legend(frameon=False, ncol=2, fontsize=8.5)
plt.tight_layout()
plt.show()
guide(gaps_raw.assign(bookings=gaps_raw["bookings"].map("{:,}".format), predicted=gaps_raw["predicted"].map("{:.1%}".format), observed=gaps_raw["observed"].map("{:.1%}".format), gap=gaps_raw["gap"].map(pts),
                      z=gaps_raw["z"].map("{:+.1f}".format)).reset_index())  # fmt: skip
before_after = (
    first_rows[first_rows["channel"] == OTA]
    .assign(after=lambda d: d["arrival_date"] >= bk.VALIDATION_FROM)
    .groupby("after")[["gone", "raw"]]
    .mean()
)
worst_gap = gaps_raw["z"].abs().idxmax()
explain(
    "The model on stays it has not seen: a curve, and a break",
    why="the reliability curve groups the bookings by the chance the model gave them and plots what really happened in each group; a calibrated model lies on the diagonal. The "
    "table asks the same question channel by channel, and z says how many standard deviations separate what the model expected from what happened: beyond 2 or 3, it is not chance.",
    good="points on the diagonal, an expected calibration error (ECE, the average distance to the diagonal) below about one point, and every channel within 2 standard deviations.",
    bad="a curve above the diagonal (more bookings fall through than the model says: the hotel would expect too many guests and leave rooms empty) or below it (too few guests "
    "expected: guests walked).",
    here=f"on the validation stays the ECE is {ece_raw:.1%}, and the model expects {p_first.mean():.1%} of bookings to fall through when {y_first.mean():.1%} did. The table shows where: "
    f"for the {worst_gap.lower()} channel the model says {gaps_raw.loc[worst_gap, 'predicted']:.1%} and reality {gaps_raw.loc[worst_gap, 'observed']:.1%}, {gaps_raw.loc[worst_gap, 'z']:+.1f} standard "
    f"deviations apart. The chart on the right dates it: until June 2025 the model follows the online agencies' bookings month by month "
    f"({before_after.loc[False, 'raw']:.1%} expected, {before_after.loc[False, 'gone']:.1%} observed); for stays from July 2025 they fall through {before_after.loc[True, 'gone']:.1%} of the "
    f"time and the model, trained before, still says {before_after.loc[True, 'raw']:.1%}. Something changed in that channel after the model was trained.",
    plain="the model is honest about every channel except one, and only from one month on. The guests of the online agencies started to cancel more in July 2025, and a model "
    "trained before that cannot know it.",
)

# %% [markdown]
# ### 8.1 · Three ways of correcting the probabilities
#
# Calibration is repaired with a small second model that maps the first model's output to what was observed on
# stays kept apart. Three candidates:
#
# - **Platt scaling:** one straight line on the log-odds, the same for every booking.
# - **Isotonic regression:** any curve that never goes down, the same for every booking.
# - **Platt scaling by channel:** one straight line per sales channel.
#
# To choose among them without touching 2026, each is fitted on the stays of July to September 2025 and scored on
# those of October to December.

# %%
early = (valid["arrival_date"] < pd.Timestamp("2025-10-01")).to_numpy()
p_all_valid = raw_p[CHOSEN]["validation"]
fixers = {
    "no correction": lambda p, c: p,
    "Platt scaling": (lambda f: lambda p, c: f(p))(cal.platt(y_valid[early], p_all_valid[early])),
    "Isotonic regression": (lambda f: lambda p, c: f(p))(cal.isotonic(y_valid[early], p_all_valid[early])),
    "Platt scaling by channel": bk.ChannelCalibrator().fit(p_all_valid[early], channel_valid[early], y_valid[early]),
}
late_first = ~early & first_valid
fix_rows = []
for name, fix in fixers.items():
    fixed = fix(p_all_valid, channel_valid)
    gaps = channel_gaps(y_valid[late_first], fixed[late_first], channel_valid[late_first])
    fix_rows.append((name, cal.ece(y_valid[late_first], fixed[late_first]), brier_score_loss(y_valid[late_first], fixed[late_first]), brier_score_loss(y_valid[~early], fixed[~early]), gaps["z"].abs().max(),
                     gaps["z"].abs().idxmax()))  # fmt: skip
fix_table = pd.DataFrame(
    fix_rows,
    columns=["correction", "ECE", "Brier · on booking", "Brier · every checkpoint", "largest |z| by channel", "in channel"],
).set_index("correction")
guide(fix_table.assign(**{"ECE": fix_table["ECE"].map("{:.2%}".format), "Brier · on booking": fix_table["Brier · on booking"].map("{:.4f}".format), "Brier · every checkpoint": fix_table["Brier · every checkpoint"].map("{:.4f}".format),
                          "largest |z| by channel": fix_table["largest |z| by channel"].map("{:.1f}".format)}).reset_index())  # fmt: skip
CORRECTION = fix_table["Brier · every checkpoint"].idxmin()
calibrator = bk.ChannelCalibrator().fit(
    p_all_valid, channel_valid, y_valid
)  # the chosen kind of correction, fitted again on all the validation stays
lines = pd.DataFrame(calibrator.lines, index=["shift", "slope"]).T
explain(
    "Choosing the correction",
    why="a single line or curve assumes the model is wrong in the same way for every guest. The chart above says it is wrong for one channel. A correction with one line per "
    "channel can move that channel alone.",
    good="the correction lowers the ECE and the Brier score on stays it was not fitted on, and leaves no channel more than about 2 standard deviations off.",
    bad="a correction that fixes the average and leaves one channel too low and the others too high: the nights full of that channel's bookings would still be miscounted.",
    here=f"on the stays of October to December: without correction the ECE is {fix_table.loc['no correction', 'ECE']:.2%} and the worst channel is {fix_table.loc['no correction', 'largest |z| by channel']:.1f} "
    f"standard deviations off. One line for everybody brings the ECE to {fix_table.loc['Platt scaling', 'ECE']:.2%} and leaves that channel {fix_table.loc['Platt scaling', 'largest |z| by channel']:.1f} off; "
    f"the isotonic curve has the lowest ECE on the day of booking ({fix_table.loc['Isotonic regression', 'ECE']:.2%}) and leaves it {fix_table.loc['Isotonic regression', 'largest |z| by channel']:.1f} off; "
    f"one line per channel has an ECE of {fix_table.loc['Platt scaling by channel', 'ECE']:.2%} and leaves {fix_table.loc['Platt scaling by channel', 'largest |z| by channel']:.1f}, better and not perfect. "
    f"The hotel adds up probabilities at every checkpoint, so the correction is chosen by the Brier score over all of them, and the lowest belongs to {CORRECTION[0].lower() + CORRECTION[1:] if not CORRECTION.startswith('Platt') else CORRECTION}. Fitted again on the whole second half "
    f"of 2025, its line for the online agencies adds {lines.loc[OTA, 'shift']:+.2f} to the log-odds (it multiplies the odds of not arriving by {np.exp(lines.loc[OTA, 'shift']):.2f}); the other "
    f"three lines move the odds by {np.exp(lines.drop(index=OTA)['shift'].min()):.2f} to {np.exp(lines.drop(index=OTA)['shift'].max()):.2f}.",
    plain="the model was right about how guests compare with each other and wrong about how many online-agency guests cancel nowadays. A small correction for that channel, "
    "learned on recent stays, puts the numbers back in place.",
)

# %% [markdown]
# ### 8.2 · The exam: 2026
#
# Everything so far was chosen on stays of 2025. The stays of 2026 are now scored once, with the model and the
# correction fixed.

# %%
y_held, first_held, channel_held = held["gone"].to_numpy(), held["at_booking"].to_numpy(), held["channel"].to_numpy()
final_p = {
    TABLE: raw_p[TABLE]["test"],
    f"{CHOSEN}, as fitted": raw_p[CHOSEN]["test"],
    f"{CHOSEN}, corrected": calibrator(raw_p[CHOSEN]["test"], channel_held),
    f"{BOOST if CHOSEN == LOGIT else LOGIT}, corrected": bk.ChannelCalibrator().fit(
        raw_p[BOOST if CHOSEN == LOGIT else LOGIT]["validation"], channel_valid, y_valid
    )(raw_p[BOOST if CHOSEN == LOGIT else LOGIT]["test"], channel_held),
}
FINAL, RIVAL = f"{CHOSEN}, corrected", f"{BOOST if CHOSEN == LOGIT else LOGIT}, corrected"
exam = pd.DataFrame(
    {name: {"AUC": roc_auc_score(y_held[first_held], p[first_held]), "Brier": brier_score_loss(y_held[first_held], p[first_held]), "ECE": cal.ece(y_held[first_held], p[first_held]),
            "expected to fall through": p[first_held].mean(), "Brier · every checkpoint": brier_score_loss(y_held, p)} for name, p in final_p.items()}
).T  # fmt: skip
p_final = final_p[FINAL]
hl = cal.hosmer_lemeshow(y_held[first_held], p_final[first_held])
gaps_final = channel_gaps(y_held[first_held], p_final[first_held], channel_held[first_held])
exam_duel = compare.delong(y_held[first_held], p_final[first_held], final_p[RIVAL][first_held])
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
for ax, name, title in (
    (axes[0], f"{CHOSEN}, as fitted", "As fitted on the stays up to June 2025"),
    (axes[1], FINAL, "After the correction learned on July to December 2025"),
):
    ax.plot([0, 1], [0, 1], color=INK, lw=0.8, ls=":")
    for channel, colour in channel_colour.items():
        k = first_held & (channel_held == channel)
        curve = cal.reliability(y_held[k], final_p[name][k], bins=8)
        ax.plot(
            curve["predicted"],
            curve["observed"],
            marker="o",
            ms=4,
            lw=1.3,
            color=colour,
            label=channel.replace("Online travel agency", "Online agency"),
        )
    ax.set(
        title=title,
        xlabel="chance of not arriving given by the model",
        ylabel="share that did not arrive",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.xaxis.set_major_formatter(pct_axis)
    ax.yaxis.set_major_formatter(pct_axis)
axes[0].legend(frameon=False, title=f"stays of {YEAR}, by channel")
plt.tight_layout()
plt.show()
guide(exam.assign(**{"AUC": exam["AUC"].map("{:.4f}".format), "Brier": exam["Brier"].map("{:.4f}".format), "ECE": exam["ECE"].map("{:.2%}".format), "expected to fall through": exam["expected to fall through"].map("{:.1%}".format),
                     "Brier · every checkpoint": exam["Brier · every checkpoint"].map("{:.4f}".format)}).rename_axis("probabilities").reset_index())  # fmt: skip
explain(
    f"The cancellation classifier on {YEAR}, with calibrated probabilities",
    why="this is the model the rest of the project uses, scored on a year that took no part in any choice. Three things are asked of it: that it ranks (AUC), that its "
    "probabilities are close to what happens (Brier), and that they can be added up (ECE, and the count by channel).",
    good="figures close to those of the validation stays (the model has not been flattered), an ECE near one point, and no channel far from its expected count.",
    bad="a fall from validation to the exam, or a correction that worked in 2025 and not in 2026.",
    here=f"{int(first_held.sum()):,} bookings. As fitted, the model expected {exam.loc[f'{CHOSEN}, as fitted', 'expected to fall through']:.1%} of them to fall through; {y_held[first_held].mean():.1%} did. "
    f"Corrected, it expects {exam.loc[FINAL, 'expected to fall through']:.1%}, with an AUC of {exam.loc[FINAL, 'AUC']:.3f}, a Brier score of {exam.loc[FINAL, 'Brier']:.4f} "
    f"(the table: {exam.loc[TABLE, 'Brier']:.4f}) and an ECE of {exam.loc[FINAL, 'ECE']:.2%} (as fitted: {exam.loc[f'{CHOSEN}, as fitted', 'ECE']:.2%}). The largest gap by channel is "
    f"{gaps_final['gap'].abs().max():.1%} ({gaps_final['gap'].abs().idxmax().lower()}). The Hosmer-Lemeshow test, which asks whether the remaining gaps could be chance, gives a statistic of "
    f"{hl.statistic:.0f} (p {stats.fmt_p(hl.p)}): with {int(first_held.sum()):,} bookings it detects gaps of a fraction of a point, so the size of the gap (the ECE) is what is read. "
    f"The other model, corrected the same way, has an AUC of {exam.loc[RIVAL, 'AUC']:.3f} and a Brier score of {exam.loc[RIVAL, 'Brier']:.4f} (DeLong p {stats.fmt_p(exam_duel['p'])}).",
    plain=f"on a year it had never seen, when the model says 30% about a group of bookings, close to 30% of them fall through. That is what makes it possible to count guests with it.",
    topics=["cancellation classifier with calibrated probabilities"],
)


# %% [markdown]
# ### 8.3 · Counting guests two days ahead
#
# The use the hotel will make of these probabilities is a sum: the guests expected on a night are the sum, over the
# bookings on the books, of the chance that each one turns up. This is checked directly. For every night of 2026
# and every hotel, take the bookings that were still alive two days before their arrival, add up their chances of
# turning up, and compare with how many guests came.

# %%
two_days = (held["days_left"] == 2) & ~held["at_booking"]
count_views = {
    name: bk.night_counts(held[two_days], p[two_days.to_numpy()]) for name, p in final_p.items() if name != RIVAL
}
count_table = pd.DataFrame(
    {
        name: {
            "arrivals expected per night": c["expected"].mean(),
            "arrivals that came": c["came"].mean(),
            "average error (guests per night)": (c["expected"] - c["came"]).mean(),
            "typical error (guests per night)": (c["expected"] - c["came"]).abs().mean(),
            "nights within 2 standard deviations": (
                ((c["came"] - c["expected"]) / np.sqrt(c["variance"])).abs() <= 2
            ).mean(),
        }
        for name, c in count_views.items()
    }
).T
counts = count_views[FINAL]
counts["z"] = (counts["came"] - counts["expected"]) / np.sqrt(counts["variance"])
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
for name in HOTELS:
    part = counts[counts["hotel"] == name]
    axes[0].scatter(part["expected"], part["came"], s=9, color=HOTEL_COLOUR[name], alpha=0.6, label=name)
limit = float(max(counts["expected"].max(), counts["came"].max()))
axes[0].plot([0, limit], [0, limit], color=INK, lw=0.8, ls=":")
axes[0].set(
    title=f"Arrivals of each night of {YEAR}, counted two days before",
    xlabel="guests the model expected (sum of the chances)",
    ylabel="guests who came",
)
axes[0].legend(frameon=False)
axes[1].hist(counts["z"], bins=np.arange(-4, 4.25, 0.25), color=GREY, density=True)
grid_z = np.linspace(-4, 4, 200)
axes[1].plot(grid_z, st.norm.pdf(grid_z), color=INK, lw=1.2)
axes[1].set(
    title="Error of the count, in standard deviations",
    xlabel="(guests who came - expected) / standard deviation of the count",
    ylabel="density",
)
plt.tight_layout()
plt.show()
guide(count_table.assign(**{c: count_table[c].map("{:+.2f}".format if "average" in c else "{:.2f}".format) for c in count_table.columns[:4]},
                         **{"nights within 2 standard deviations": count_table["nights within 2 standard deviations"].map("{:.1%}".format)}).rename_axis("probabilities").reset_index())  # fmt: skip
explain(
    "The sum of the probabilities is a count of guests",
    why="if each booking turns up or not on its own, the number of guests is a sum of independent coin flips with different weights: its expected value is the sum of the chances, "
    "and its variance the sum of chance x (1 - chance). The standard deviation of the count is what tells the hotel how much room for surprise to leave, and it is only right if "
    "the chances are.",
    good="an average error close to zero, and about 95% of the nights within 2 standard deviations, with the errors following the bell curve drawn on the right.",
    bad="an average error of a guest or more per night in one direction: every night the hotel would plan for guests who do not exist, or be surprised by guests it did not expect.",
    here=f"on {len(counts):,} hotel-nights the corrected model expected {count_table.loc[FINAL, 'arrivals expected per night']:.1f} arrivals per night from the bookings alive two days before, and "
    f"{count_table.loc[FINAL, 'arrivals that came']:.1f} came: an average error of {count_table.loc[FINAL, 'average error (guests per night)']:+.2f} guests, a typical error of "
    f"{count_table.loc[FINAL, 'typical error (guests per night)']:.1f}, and {count_table.loc[FINAL, 'nights within 2 standard deviations']:.1%} of the nights within 2 standard deviations. "
    f"As fitted, before the correction, the average error was {count_table.loc[f'{CHOSEN}, as fitted', 'average error (guests per night)']:+.2f}; with the spreadsheet table, "
    f"{count_table.loc[TABLE, 'average error (guests per night)']:+.2f}, with {count_table.loc[TABLE, 'nights within 2 standard deviations']:.1%} of the nights inside the band.",
    plain=f"two days ahead, the model's count of who is coming is off by {count_table.loc[FINAL, 'typical error (guests per night)']:.1f} guests on a typical night and by almost nothing on "
    f"average. That is the forecast the overbooking rule of the next chapter is built on.",
)

# %% [markdown]
# ### 8.4 · A threshold: who gets a call
#
# A probability becomes a decision when a threshold is drawn. The hotels' front desks have time for about 20
# reconfirmation calls a day between them, three days before arrival ("we look forward to seeing you on Thursday").
# A call to a guest who was coming anyway is wasted; a call that finds out a guest is not coming frees a room three
# days early. Which bookings should get the call? The threshold is set on the validation stays so that the list
# fits the 20 calls, and scored on 2026.

# %%
CALLS_PER_DAY = 20
three_valid = ((valid["days_left"] == 3) & ~valid["at_booking"]).to_numpy()
three_held = ((held["days_left"] == 3) & ~held["at_booking"]).to_numpy()
p_valid_final = calibrator(raw_p[CHOSEN]["validation"], channel_valid)
days_valid, days_held = valid.loc[three_valid, "arrival_date"].nunique(), held.loc[three_held, "arrival_date"].nunique()
THRESHOLD = float(np.sort(p_valid_final[three_valid])[::-1][CALLS_PER_DAY * days_valid - 1])
y_three, p_three = y_held[three_held], p_final[three_held]
flagged = p_three >= THRESHOLD
precision_at, recall_at = float(y_three[flagged].mean()), float(y_three[flagged].sum() / y_three.sum())
table_three = final_p[TABLE][three_held]
table_flag = np.argsort(-table_three, kind="stable")[: int(flagged.sum())]
precision_table, recall_table = float(y_three[table_flag].mean()), float(y_three[table_flag].sum() / y_three.sum())
pr_precision, pr_recall, pr_cut = precision_recall_curve(y_three, p_three)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(pr_recall, pr_precision, color=BLUE, lw=1.8, label=FINAL)
ax.scatter(
    [recall_at],
    [precision_at],
    color=ORANGE,
    s=60,
    zorder=3,
    label=f"threshold {THRESHOLD:.0%}: {flagged.sum() / days_held:.0f} calls a day",
)
ax.axhline(y_three.mean(), color=INK, lw=0.8, ls=":", label=f"calling at random ({y_three.mean():.0%})")
ax.set(
    title="Precision and recall of the call list, three days before arrival",
    xlabel="recall: share of the bookings that fell through that got a call",
    ylabel="precision: share of calls that found one",
    ylim=(0, 1),
)
ax.xaxis.set_major_formatter(pct_axis)
ax.yaxis.set_major_formatter(pct_axis)
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
explain(
    "Precision and recall at the chosen threshold",
    why="precision is the share of the flagged bookings that really fell through: it measures wasted calls. Recall is the share of all the bookings that fell through that were "
    "flagged: it measures what the list misses. Moving the threshold trades one for the other, so neither means anything without the threshold, and the threshold should come from "
    "the business: here, from how many calls the front desk can make.",
    good="at the chosen threshold, a precision several times the base rate, and a recall that grows faster than the share of bookings called.",
    bad="reporting precision and recall at the default threshold of 50%, at which this list would hold almost nobody, or choosing the threshold on the same stays used to report it.",
    here=f"three days before arrival, {y_three.mean():.1%} of the bookings still alive will not turn up. With the threshold at {THRESHOLD:.0%} (set on 2025), the list of {YEAR} has "
    f"{flagged.sum() / days_held:.0f} bookings a day, {flagged.mean():.0%} of those alive. Precision is {precision_at:.0%}: one call in {1 / precision_at:.0f} reaches a booking that was going to "
    f"fall through, {precision_at / y_three.mean():.1f} times what calling at random would find. Recall is {recall_at:.0%} of all the bookings that fell through. The same number of calls chosen with "
    f"the spreadsheet table has a precision of {precision_table:.0%} and a recall of {recall_table:.0%}.",
    plain=f"with 20 calls a day the front desk can reach about {recall_at:.0%} of the guests who are about to fail them, if it calls the bookings the model points at. This list is a by-product "
    f"and its value is not counted in the money of chapter 12.",
)


# %% [markdown]
# ## 9 · Overbooking: how many bookings above capacity
#
# ### 9.1 · One night under the microscope
#
# Before writing a rule for every night, one night is taken apart. It is a conference night at Downtown on which
# requests were turned away, chosen without looking at how it ended: among such nights of 2026, the one in the
# middle by rooms left empty. Two days before, the hotel knows which bookings it holds. What it does not know is
# who will come. With a chance for each booking, the night can be drawn thousands of times.

# %%
chapter("9 · Overbooking: how many bookings above capacity")
candidates = night[
    (night["hotel"] == DOWNTOWN) & night["event"] & night["turned"] & (night["date"].dt.year == YEAR)
].sort_values("empty")
case = candidates.iloc[len(candidates) // 2]
books = bk.snapshot(bookings, DOWNTOWN, case["date"], days_before=2)
books["p_show"] = np.where(books["in_house"], 1.0, 1 - calibrator(predict[CHOSEN](books), books["channel"].to_numpy()))
stay_view = bk.stays(bookings)
train_stays = stay_view[stay_view["date"] < bk.VALIDATION_FROM]
net_rate = train_stays["adr"] * (1 - train_stays["channel"].map(dict(zip(CHANNELS, sim.COMMISSION))))
MARGIN = (net_rate.groupby(train_stays["hotel"]).mean() - costs["variable cost per occupied room"]).loc[
    HOTELS
]  # what one more occupied room leaves, per hotel
WALK = costs["cost of walking a guest"].loc[HOTELS]
rooms_case = ROOMS[DOWNTOWN]
draws = rv.draw_night(books["p_show"].to_numpy(), draws=20_000, seed=SEED)
came_case = int((books["status"] == "Checked out").sum())
more = rv.extra_bookings(
    books["p_show"].to_numpy(),
    float(books.loc[~books["in_house"], "p_show"].mean()),
    rooms_case,
    MARGIN[DOWNTOWN],
    WALK[DOWNTOWN],
    most=24,
    draws=20_000,
    seed=SEED,
)
best_extra = int(more.loc[more["gain"].idxmax(), "extra bookings"])
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
axes[0].hist(draws, bins=np.arange(draws.min() - 0.5, draws.max() + 1.5, 1), color=BLUE)
axes[0].axvline(rooms_case, color=INK, lw=1.2)
axes[0].axvline(came_case, color=ORANGE, lw=1.8, ls="--")
top = axes[0].get_ylim()[1]
axes[0].text(rooms_case - 0.4, top * 0.96, f"{rooms_case} rooms", ha="right", va="top", fontsize=9)
axes[0].text(came_case - 0.4, top * 0.80, f"{came_case} came (dashed)", ha="right", va="top", fontsize=9)
axes[0].set(
    title=f"{case['date']:%a %d %b %Y}: who turns up, of the {len(books)} bookings held",
    xlabel="guests who turn up (20,000 draws with the model's chances)",
    ylabel="draws",
)
axes[1].bar(
    more["extra bookings"], more["gain"], color=[GREEN if k == best_extra else GREY for k in more["extra bookings"]]
)
axes[1].axhline(0, color=INK, lw=0.8)
axes[1].set(
    title="Expected gain of accepting more bookings for that night",
    xlabel="extra bookings accepted (the best number in green)",
    ylabel="expected gain against accepting none",
)
axes[1].yaxis.set_major_formatter(usd_axis)
plt.tight_layout()
plt.show()
guide(more.iloc[[0, 2, 4, 6, 8, 10, 12, 16, 20, 24]].assign(**{"guests expected": lambda t: t["guests expected"].map("{:.1f}".format), "rooms filled": lambda t: t["rooms filled"].map("{:.1f}".format),
                                                                "guests walked": lambda t: t["guests walked"].map("{:.2f}".format), "chance of a walk": lambda t: t["chance of a walk"].map("{:.1%}".format),
                                                                "profit": lambda t: t["profit"].map(usd), "gain": lambda t: t["gain"].map(susd)}))  # fmt: skip
mix_case = books["channel"].value_counts(normalize=True)
critical = MARGIN / (MARGIN + WALK)
explain(
    "An overbooking simulation for one night",
    why="the number of guests of a night is not known in advance, but its distribution is, if every booking has a trustworthy chance. Drawing the night many times shows how "
    "many rooms the hotel should expect to fill, how sure it can be, and what each extra booking would add: more revenue most of the time, a walked guest some of the time.",
    good="a distribution centred where the night really ended, and a gain that rises, peaks and falls: the peak is the number of extra bookings worth accepting.",
    bad="adding the same percentage every night without looking at who is on the books, or accepting bookings until the average night is full, which walks guests on half of them.",
    here=f"two days before {case['date']:%d %B}, {DOWNTOWN} held {len(books)} bookings for its {rooms_case} rooms ({mix_case.get('Travel agent', 0):.0%} of them from travel agents, "
    f"{mix_case.get('Corporate', 0):.0%} corporate) and had turned away {case['turned_away']:.0f} requests. The model expects {draws.mean():.1f} of them to turn up, give or take {draws.std():.1f}; "
    f"{came_case} did, and the night ended with {case['empty']:.0f} rooms empty after the last-minute bookings. "
    + (
        "In none of the 20,000 draws do more guests turn up than there are rooms. "
        if not (draws > rooms_case).any()
        else f"In {np.mean(draws > rooms_case):.1%} of the draws more guests turn up than there are rooms. "
    )
    + f"A room filled leaves {usd(MARGIN[DOWNTOWN])} and a guest walked costs {usd(WALK[DOWNTOWN])}, so accepting more bookings pays until the chance of being full reaches "
    f"{critical[DOWNTOWN]:.0%}: on this night, {best_extra} more bookings, for an expected gain of {usd(more['gain'].max())}, with a {more.loc[best_extra, 'chance of a walk']:.0%} chance "
    f"of walking somebody.",
    plain=f"that night the hotel said no to {case['turned_away']:.0f} guests and could have said yes to about {best_extra} of them. The simulation says how many, and what the risk is.",
    topics=["overbooking simulation"],
)

# %% [markdown]
# ### 9.2 · From one night to a rule
#
# The simulation of one night gives the idea; the hotel needs something that runs every time a request arrives.
# The rule is the newsvendor's (the newspaper seller who has to decide how many papers to buy before knowing how
# many will sell):
#
# - Every morning, each booking on the books gets its chance of turning up, given the days it still has to wait.
# - For each night, the hotel adds them up: the guests it expects, $E$, and the standard deviation of that count, $s$.
# - A new request is accepted if, counting it, $E + z \cdot s$ still fits in the hotel on every night of the stay.
#
# The safety margin $z$ comes from the two costs. One more booking is worth accepting while the chance of having
# a free room times the margin of a room exceeds the chance of being full times the cost of a walk. That is the
# **critical ratio**: the hotel should aim at being full with probability margin / (margin + walk cost).

# %%
show_source(rv.caution, "The safety margin from the two costs")
Z = pd.Series(rv.caution(MARGIN.to_numpy(), WALK.to_numpy()), index=HOTELS)
ratio_view = pd.DataFrame({"hotel": HOTELS, "margin of one more occupied room": MARGIN.map(usd).to_numpy(), "cost of walking a guest": WALK.map(usd).to_numpy(),
                           "accept while the chance of a full house is below": critical.map("{:.0%}".format).to_numpy(), "safety margin z": Z.map("{:.2f}".format).to_numpy()})  # fmt: skip
guide(ratio_view)
explain(
    "The critical ratio",
    why="a limit can be tuned by trial and error, paying for every error with walked guests. Or it can be derived from what each mistake costs, which needs no trials and "
    "changes by itself when the costs change.",
    good="a margin that comes from the business's own figures and can be explained to the person at the front desk.",
    bad="a z of 2 'to be safe': it treats a walked guest as infinitely worse than an empty room, and leaves the rooms empty.",
    here=f"at {DOWNTOWN} an occupied room leaves {usd(MARGIN[DOWNTOWN])} (the average rate, less the channel's commission and {usd(costs.loc[DOWNTOWN, 'variable cost per occupied room'])} of "
    f"variable cost) and a walk costs {usd(WALK[DOWNTOWN])}: bookings are accepted while the chance of a full house stays under {critical[DOWNTOWN]:.0%}, a margin of {Z[DOWNTOWN]:.2f} standard "
    f"deviations. At {AIRPORT}, {usd(MARGIN[AIRPORT])} against {usd(WALK[AIRPORT])}: {critical[AIRPORT]:.0%} and {Z[AIRPORT]:.2f}.",
    plain="a walk costs about three times what an empty room loses, so the rule aims to be completely full on roughly one night in four of those that could fill, and to have a "
    "room or two to spare on the rest.",
)


# %% [markdown]
# ### 9.3 · Replaying two years of requests under each rule
#
# A rule for accepting bookings cannot be scored on the bookings the hotels have, because the requests they turned
# away are not in the export, and a rule that accepts more would have changed everything that came after. This is
# where the simulator earns its place: it kept every request, so the same requests, the same guests and the same
# cancellations can be played again under another rule. No hotel can do this with its own past; chapter 13 says
# what a real hotel would do instead.
#
# Five rules are replayed, and one that is not a rule:
#
# - **Today (the baseline):** sell while the bookings on the books are below the number of rooms.
# - **Flat limit (the benchmark):** sell up to a fixed percentage above the number of rooms, every night. The
#   percentage of each hotel is the one that would have earned most in 2025.
# - **Expected guests, with the spreadsheet table:** the rule of 9.2, with the chances of the table of chapter 7.
# - **Expected guests, with each of the two models**, corrected as in chapter 8.
# - **Knowing who will come:** what a hotel that could read the future would do. Not a rule, a ceiling.

# %%
RIVAL_MODEL = BOOST if CHOSEN == LOGIT else LOGIT
rival_calibrator = bk.ChannelCalibrator().fit(raw_p[RIVAL_MODEL]["validation"], channel_valid, y_valid)
gone_final = lambda frame: calibrator(
    predict[CHOSEN](frame), frame["channel"].to_numpy()
)  # noqa: E731  the classifier of chapter 8
gone_rival = lambda frame: rival_calibrator(predict[RIVAL_MODEL](frame), frame["channel"].to_numpy())  # noqa: E731
TODAY, FLAT, BY_TABLE, BY_MODEL, BY_RIVAL, ORACLE = (
    "Today: no overbooking",
    "Flat limit",
    "Expected guests · spreadsheet table",
    f"Expected guests · {CHOSEN.lower()}",
    f"Expected guests · {RIVAL_MODEL}",
    "Knowing who will come",
)
clock = time.time()
chance_tables = {
    BY_MODEL: rv.show_table(gone_final, world),
    BY_RIVAL: rv.show_table(gone_rival, world),
    BY_TABLE: rv.show_table(predict[TABLE], world),
}
seconds_tables = time.time() - clock


def money(run_nights, year, walk_scale=1.0):
    """Contribution of each hotel in one year: revenue less commissions, variable costs and the cost of walks."""
    rows = rv.ledger(run_nights[run_nights["date"].dt.year == year], walk_scale)
    return rows.groupby("hotel")["contribution"].sum().loc[HOTELS]


flat_levels = np.round(np.arange(0.0, 0.125, 0.01), 2)
flat_runs = {level: rv.run(world, "flat", level) for level in flat_levels}
flat_money = {
    year: pd.DataFrame({level: money(run.nights, year) for level, run in flat_runs.items()}).T for year in (2025, YEAR)
}
FLAT_LEVEL = flat_money[2025].idxmax()  # the percentage of each hotel that earned most in 2025
runs = {
    TODAY: flat_runs[0.0],
    FLAT: rv.run(world, "flat", FLAT_LEVEL.to_numpy()),
    BY_TABLE: rv.run(world, "model", table=chance_tables[BY_TABLE], z=Z.to_numpy()),
    BY_MODEL: rv.run(world, "model", table=chance_tables[BY_MODEL], z=Z.to_numpy()),
    BY_RIVAL: rv.run(world, "model", table=chance_tables[BY_RIVAL], z=Z.to_numpy()),
    ORACLE: rv.run(world, "oracle"),
}
cards = pd.DataFrame({name: rv.scorecard(run.nights, YEAR) for name, run in runs.items()}).T
cards["gain"] = cards["contribution"] - cards.loc[TODAY, "contribution"]
same_as_export = np.isclose(rv.scorecard(runs[TODAY].nights, None)["room revenue"], night["room_revenue"].sum(), rtol=1e-6)
league = pd.DataFrame(
    {
        "rule": cards.index,
        "contribution against today": cards["gain"].map(susd),
        "guests walked": cards["guests walked"].map("{:,.0f}".format),
        "nights with a walk": cards["nights with a walk"].map("{:,.0f}".format),
        "requests turned away": cards["requests turned away"].map("{:,.0f}".format),
        "occupancy": cards["occupancy"].map("{:.1%}".format),
        "RevPAR": cards["RevPAR"].map(usd2),
    }
)
guide(league)
flat_total = {year: flat_money[year].sum(axis=1) - flat_money[year].loc[0.0].sum() for year in (2025, YEAR)}
flat_walks = pd.Series({level: rv.scorecard(run.nights, YEAR)["guests walked"] for level, run in flat_runs.items()})
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.1))
axes[0].plot(
    100 * flat_levels, flat_total[2025], color=GREY, marker="o", ms=4, ls="--", label="flat limit, 2025 (used to choose it)"
)
axes[0].plot(100 * flat_levels, flat_total[YEAR], color=ORANGE, marker="o", ms=4, label=f"flat limit, {YEAR}")
axes[0].axhline(cards.loc[BY_MODEL, "gain"], color=BLUE, lw=1.8, label=f"expected guests with the model, {YEAR}")
axes[0].axhline(cards.loc[ORACLE, "gain"], color=INK, lw=0.9, ls=":", label=f"knowing who will come, {YEAR}")
axes[0].set(
    title="Contribution gained against selling up to capacity",
    xlabel="bookings accepted above capacity, same % in both hotels",
)
axes[0].xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
axes[0].yaxis.set_major_formatter(usd_axis)
axes[0].legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.78))
axes[1].plot(flat_walks, flat_total[YEAR], color=ORANGE, marker="o", ms=4, label="flat limit, 0% to 12%")
for name, colour, marker in ((BY_TABLE, GREY, "s"), (BY_RIVAL, PINK, "D"), (BY_MODEL, BLUE, "o")):
    axes[1].scatter(
        cards.loc[name, "guests walked"], cards.loc[name, "gain"], color=colour, s=70, marker=marker, zorder=3, label=name
    )
axes[1].set(
    title=f"The trade in {YEAR}: money gained against guests walked", xlabel="guests walked in the year", xlim=(-10, 420)
)
axes[1].yaxis.set_major_formatter(usd_axis)
axes[1].legend(frameon=False, fontsize=8.5, loc="lower center")
plt.tight_layout()
plt.show()
flat_best_hindsight = float(flat_total[YEAR].max())
explain(
    f"The rules on the nights of {YEAR}",
    why="contribution is what the nights leave after the costs that move with the decision: room revenue and fees, less the channels' commissions, the variable cost of the "
    "occupied rooms and the cost of every walk. The fixed costs are the same under any rule. The benchmark is given every advantage: its percentage was chosen knowing how 2025 ended.",
    good="more contribution than the flat limit with fewer guests walked: a point above and to the left of the orange line in the chart on the right.",
    bad="a gain bought with walks (the same money as the flat limit and more guests sent away), or a model that cannot beat a table.",
    here=f"the replay of today's rule reproduces the export {'to the dollar' if same_as_export else 'ONLY APPROXIMATELY'}, which is the check that the replay is the same world. "
    f"The flat limit ({FLAT_LEVEL[DOWNTOWN]:.0%} at {DOWNTOWN}, {FLAT_LEVEL[AIRPORT]:.0%} at {AIRPORT}) adds {usd(cards.loc[FLAT, 'gain'])} in {YEAR} and walks {cards.loc[FLAT, 'guests walked']:.0f} guests. "
    f"Counting expected guests with the spreadsheet table adds {usd(cards.loc[BY_TABLE, 'gain'])} with {cards.loc[BY_TABLE, 'guests walked']:.0f} walks; with the {CHOSEN.lower()}, "
    f"{usd(cards.loc[BY_MODEL, 'gain'])} with {cards.loc[BY_MODEL, 'guests walked']:.0f} walks on {cards.loc[BY_MODEL, 'nights with a walk']:.0f} nights; with {RIVAL_MODEL}, {usd(cards.loc[BY_RIVAL, 'gain'])} "
    f"with {cards.loc[BY_RIVAL, 'guests walked']:.0f}. No single percentage reaches the model even with hindsight: the best one for {YEAR} would have added {usd(flat_best_hindsight)}. "
    f"A hotel that knew who would come would add {usd(cards.loc[ORACLE, 'gain'])}, so the rule captures {cards.loc[BY_MODEL, 'gain'] / cards.loc[ORACLE, 'gain']:.0%} of what is there; the rest is luck "
    f"nobody can forecast. Occupancy goes from {cards.loc[TODAY, 'occupancy']:.1%} to {cards.loc[BY_MODEL, 'occupancy']:.1%} and RevPAR from {usd2(cards.loc[TODAY, 'RevPAR'])} to {usd2(cards.loc[BY_MODEL, 'RevPAR'])}.",
    plain=f"selling a few rooms twice on the right nights is worth about {usd(round(cards.loc[BY_MODEL, 'gain'], -3))} a year to these two hotels. A fixed percentage gets "
    f"{cards.loc[FLAT, 'gain'] / cards.loc[BY_MODEL, 'gain']:.0%} of that and sends away {cards.loc[FLAT, 'guests walked'] / cards.loc[BY_MODEL, 'guests walked']:.1f} times as many guests; counting guests "
    f"booking by booking gets the rest.",
)


# %% [markdown]
# ### 9.4 · Is the difference real, and is the complex model worth it?
#
# One year is one draw of luck: another year would bring other guests. To ask whether a rule is better, the year
# is cut into weeks and the two rules are compared week by week on the same requests (a paired comparison).


# %%
def by_week(run_nights, year=YEAR, walk_scale=1.0):
    """Contribution of the company in each week of the year."""
    rows = rv.ledger(run_nights[run_nights["date"].dt.year == year], walk_scale)
    return rows.groupby((rows["date"].dt.dayofyear - 1) // 7)["contribution"].sum().to_numpy()


AS_FITTED = f"Expected guests · {CHOSEN.lower()}, not corrected"
runs[AS_FITTED] = rv.run(
    world, "model", table=rv.show_table(predict[CHOSEN], world), z=Z.to_numpy()
)  # the same rule with the probabilities as they were before chapter 8
weeks = {name: by_week(run.nights) for name, run in runs.items()}
N_BOOT = 5000


def duel_weeks(a, b, seed=SEED):
    """Paired comparison of two rules over the weeks of the year: tests, and a bootstrap interval for the yearly difference."""
    d = weeks[a] - weeks[b]
    lo, hi, _ = stats.bootstrap_ci(lambda x: x.sum(), d, n_boot=N_BOOT, seed=seed)
    shapiro_p = float(st.shapiro(d).pvalue)
    ranks_test, signs_test = rep.wilcoxon_signed(weeks[a], weeks[b]), rep.sign_test(weeks[b], weeks[a])
    return {"difference per year": d.sum(), "low": lo, "high": hi, "weeks better": int((d > 0).sum()), "weeks worse": int((d < 0).sum()), "weeks equal": int((d == 0).sum()), "normal (Shapiro p)": shapiro_p,
            "symmetric": ranks_test.assumptions_hold, "skewness": float(st.skew(d[d != 0])), "Wilcoxon p": ranks_test.p, "sign test p": signs_test.p, "paired t p": float(st.ttest_rel(weeks[a], weeks[b]).pvalue)}  # fmt: skip


duels = pd.DataFrame(
    {
        f"{a} against {b}": duel_weeks(a, b)
        for a, b in (
            (BY_MODEL, TODAY),
            (FLAT, TODAY),
            (BY_MODEL, FLAT),
            (BY_MODEL, BY_TABLE),
            (BY_MODEL, AS_FITTED),
            (BY_RIVAL, BY_MODEL),
        )
    }
).T
duel_view = pd.DataFrame(
    {
        "comparison": [name.replace("Expected guests · ", "").replace(": no overbooking", "") for name in duels.index],
        "difference per year": duels["difference per year"].map(susd),
        "95% interval (bootstrap over weeks)": [f"{susd(lo)} to {susd(hi)}" for lo, hi in zip(duels["low"], duels["high"])],
        "weeks better / equal / worse": [
            f"{b:.0f} / {e:.0f} / {w:.0f}"
            for b, e, w in zip(duels["weeks better"], duels["weeks equal"], duels["weeks worse"])
        ],
        "sign test p": duels["sign test p"].map(stats.fmt_p),
        "Wilcoxon p": [
            stats.fmt_p(p) + ("" if ok else " (asymmetric)") for p, ok in zip(duels["Wilcoxon p"], duels["symmetric"])
        ],
    }
)
guide(duel_view)
vs_flat, vs_table, vs_rival = (
    duels.loc[f"{BY_MODEL} against {FLAT}"],
    duels.loc[f"{BY_MODEL} against {BY_TABLE}"],
    duels.loc[f"{BY_RIVAL} against {BY_MODEL}"],
)
vs_fitted = duels.loc[f"{BY_MODEL} against {AS_FITTED}"]
fitted_card = rv.scorecard(runs[AS_FITTED].nights, YEAR)
rival_tied = vs_rival["low"] <= 0 <= vs_rival["high"]
RULE = (
    BY_MODEL if (rival_tied or vs_rival["difference per year"] < 0) else BY_RIVAL
)  # Occam again: the complex model is used only if it earns significantly more
explain(
    "Paired tests over the weeks of the year",
    why="the weekly differences between two rules are small in quiet weeks and large in a few busy ones. A paired t-test needs them to be close to normal, which is checked "
    "and not taken for granted. The sign test only counts in how many weeks each rule was ahead and needs nothing. Wilcoxon's signed-rank test also uses the size of the "
    "differences and needs them to be roughly symmetric, which is checked too. The bootstrap interval (the weeks of the year drawn again and again, with replacement) answers "
    "the question that matters: how much money, give or take what.",
    good="an interval for the yearly difference that excludes zero, and a sign test that agrees.",
    bad="a difference in the total that comes from two or three lucky weeks: the interval would include zero.",
    here=f"against the flat limit, the model's rule earns {usd(vs_flat['difference per year'])} more in the year (95% interval {usd(vs_flat['low'])} to {usd(vs_flat['high'])}); it was ahead in "
    f"{vs_flat['weeks better']:.0f} weeks and behind in {vs_flat['weeks worse']:.0f} (sign test p {stats.fmt_p(vs_flat['sign test p'])}). Those differences "
    f"{'fail' if vs_flat['normal (Shapiro p)'] < stats.ALPHA else 'do not fail'} a normality test (Shapiro-Wilk p {stats.fmt_p(vs_flat['normal (Shapiro p)'])}) and are "
    f"{'roughly symmetric' if vs_flat['symmetric'] else f'''not symmetric (skewness {vs_flat['skewness']:.1f}), so Wilcoxon's p-value is shown and not relied on'''}"
    f"{f'''; a paired t-test gives p {stats.fmt_p(vs_flat['paired t p'])}''' if vs_flat['normal (Shapiro p)'] >= stats.ALPHA else ''}. "
    f"Against the same rule fed with the spreadsheet table, the model adds {usd(vs_table['difference per year'])} ({usd(vs_table['low'])} to {usd(vs_table['high'])}); it wins "
    f"{vs_table['weeks better']:.0f} weeks and loses {vs_table['weeks worse']:.0f}, which by the count of weeks alone "
    f"{'is conclusive' if vs_table['sign test p'] < stats.ALPHA else f'''would not be conclusive (sign test p {stats.fmt_p(vs_table['sign test p'])}): the weeks it wins are the big ones'''}. "
    f"The correction of chapter 8 is worth {susd(vs_fitted['difference per year'])} a year ({susd(vs_fitted['low'])} to {susd(vs_fitted['high'])}): with the probabilities as fitted, which expected too "
    f"few cancellations from the online agencies, the rule is more timid, walks {fitted_card['guests walked']:.0f} guests instead of {cards.loc[BY_MODEL, 'guests walked']:.0f} and leaves more rooms empty. "
    f"And {RIVAL_MODEL} against the {CHOSEN.lower()}: {susd(vs_rival['difference per year'])} a year, with an interval from {susd(vs_rival['low'])} to {susd(vs_rival['high'])}"
    + (
        ", which includes zero. The two models cannot be told apart in money either, and the simpler one stays."
        if rival_tied
        else "."
    ),
    plain="the advantage over a fixed percentage is not luck: it shows up week after week. The choice between the two models makes no difference anybody could bank, so the one "
    "that can be read is kept.",
)

# %% [markdown]
# ### 9.5 · Where the money comes from


# %%
def by_kind(run_nights):
    rows = rv.ledger(run_nights[run_nights["date"].dt.year == YEAR])
    rows = rows.merge(night[["hotel", "date", "event"]], on=["hotel", "date"])
    kind = np.where(
        rows["event"],
        np.where(rows["hotel"] == DOWNTOWN, f"{DOWNTOWN} · conference weeks", f"{AIRPORT} · holiday weeks"),
        rows["hotel"] + " · other nights",
    )
    return rows.groupby(kind).agg(
        nights=("date", "size"),
        contribution=("contribution", "sum"),
        walked=("walked", "sum"),
        occupied=("occupied", "sum"),
        rooms=("rooms", "sum"),
    )


kinds = {name: by_kind(runs[name].nights) for name in (TODAY, FLAT, RULE)}
on_event = bookings.merge(night[["hotel", "date", "event"]], left_on=["hotel", "arrival_date"], right_on=["hotel", "date"])
agency_blocks = float(
    ((on_event["channel"] == "Travel agent") & (on_event["deposit_type"] == "Flexible"))[
        (on_event["hotel"] == DOWNTOWN) & on_event["event"]
    ].mean()
)
prepaid_holiday = float(
    (on_event["deposit_type"] == "Non-refundable")[(on_event["hotel"] == AIRPORT) & on_event["event"]].mean()
)
kind_order = [
    f"{DOWNTOWN} · conference weeks",
    f"{DOWNTOWN} · other nights",
    f"{AIRPORT} · holiday weeks",
    f"{AIRPORT} · other nights",
]
origin = pd.DataFrame(
    {
        "nights": kinds[TODAY]["nights"],
        "occupancy today": kinds[TODAY]["occupied"] / kinds[TODAY]["rooms"],
        "gain · flat limit": kinds[FLAT]["contribution"] - kinds[TODAY]["contribution"],
        "walked · flat limit": kinds[FLAT]["walked"],
        "gain · model": kinds[RULE]["contribution"] - kinds[TODAY]["contribution"],
        "walked · model": kinds[RULE]["walked"],
        "occupancy with the model": kinds[RULE]["occupied"] / kinds[RULE]["rooms"],
    }
).loc[kind_order]
guide(origin.assign(**{"occupancy today": origin["occupancy today"].map("{:.1%}".format), "gain · flat limit": origin["gain · flat limit"].map(susd), "walked · flat limit": origin["walked · flat limit"].map("{:.0f}".format),
                       "gain · model": origin["gain · model"].map(susd), "walked · model": origin["walked · model"].map("{:.0f}".format), "occupancy with the model": origin["occupancy with the model"].map("{:.1%}".format)})
      .rename_axis("kind of night").reset_index())  # fmt: skip
conf, holi = kind_order[0], kind_order[2]
explain(
    "The same percentage cannot be right for two kinds of night",
    why="the table splits the year into the nights that differ most in who is on the books. It explains why a flat limit cannot match a rule that looks at the bookings.",
    good="a rule that takes more risk where bookings are fragile and less where they are solid.",
    bad="a limit that is too timid on some nights and too bold on others, and looks fine on average.",
    here=f"in the conference weeks at {DOWNTOWN}, {agency_blocks:.0%} of the bookings are rooms held by a travel agency without a deposit: the flat limit gains {usd(origin.loc[conf, 'gain · flat limit'])} on those "
    f"{origin.loc[conf, 'nights']:.0f} nights, and the model {usd(origin.loc[conf, 'gain · model'])}, taking their occupancy from {origin.loc[conf, 'occupancy today']:.0%} to "
    f"{origin.loc[conf, 'occupancy with the model']:.0%}. In the holiday weeks at {AIRPORT}, {prepaid_holiday:.0%} of the bookings are non-refundable and almost always arrive: there the flat limit walks "
    f"{origin.loc[holi, 'walked · flat limit']:.0f} guests and the model {origin.loc[holi, 'walked · model']:.0f}.",
    plain="when the house is full of bookings that cost nothing to drop, the model sells more rooms twice; when it is full of guests who have already paid, it sells almost none. "
    "A percentage cannot tell the two apart.",
)

# %% [markdown]
# ### 9.6 · And if a walk costs more than the hotel thinks?
#
# The cost of a walk is the least certain figure of the project: the room elsewhere and the taxi have a price,
# the guest who never comes back does not. The replay is repeated with the walk costed at half and up to three
# times the hotels' figure. The model's rule recomputes its safety margin from the new cost; the flat limit is shown
# twice, with its percentages as chosen and chosen again for each cost.

# %%
walk_scales = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
gain_at = lambda run_nights, scale: float(
    money(run_nights, YEAR, scale).sum() - money(runs[TODAY].nights, YEAR).sum()
)  # noqa: E731
sensitivity = []
for scale in walk_scales:
    z_scale = rv.caution(MARGIN.to_numpy(), WALK.to_numpy() * scale)
    rule_run = runs[RULE] if scale == 1.0 else rv.run(world, "model", table=chance_tables[RULE], z=z_scale)
    again_level = pd.DataFrame({level: money(run.nights, 2025, scale) for level, run in flat_runs.items()}).T.idxmax()
    flat_again = rv.run(world, "flat", again_level.to_numpy())
    sensitivity.append({"scale": scale, "z Downtown": z_scale[0], "z Airport": z_scale[1], "model": gain_at(rule_run.nights, scale), "walked · model": rv.scorecard(rule_run.nights, YEAR)["guests walked"],
                        "flat as chosen": gain_at(runs[FLAT].nights, scale), "flat chosen again": gain_at(flat_again.nights, scale), "level Downtown": again_level[DOWNTOWN], "level Airport": again_level[AIRPORT],
                        "walked · flat chosen again": rv.scorecard(flat_again.nights, YEAR)["guests walked"]})  # fmt: skip
sensitivity = pd.DataFrame(sensitivity).set_index("scale")
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.plot(
    sensitivity.index,
    sensitivity["model"],
    marker="o",
    color=BLUE,
    label="expected guests with the model (margin recomputed)",
)
ax.plot(
    sensitivity.index,
    sensitivity["flat chosen again"],
    marker="o",
    color=ORANGE,
    label="flat limit, percentage chosen again",
)
ax.plot(
    sensitivity.index,
    sensitivity["flat as chosen"],
    marker="o",
    color=GREY,
    ls="--",
    label="flat limit, percentage as chosen",
)
ax.axhline(0, color=INK, lw=0.8)
ax.set(
    title=f"Contribution gained in {YEAR} against selling up to capacity",
    xlabel="cost of a walk, as a multiple of the hotels' figure",
    xticks=walk_scales,
)
ax.xaxis.set_major_formatter(lambda v, _: f"x{v:g}")
ax.yaxis.set_major_formatter(usd_axis)
ax.legend(frameon=False, fontsize=8.5)
plt.tight_layout()
plt.show()
guide(pd.DataFrame({"cost of a walk": [f"x{s:g}" for s in sensitivity.index], "safety margin z (Downtown / Airport)": [f"{a:.2f} / {b:.2f}" for a, b in zip(sensitivity["z Downtown"], sensitivity["z Airport"])],
                    "model: gain": sensitivity["model"].map(susd).to_numpy(), "model: walked": sensitivity["walked · model"].map("{:.0f}".format).to_numpy(),
                    "flat chosen again: % (Downtown / Airport)": [f"{a:.0%} / {b:.0%}" for a, b in zip(sensitivity["level Downtown"], sensitivity["level Airport"])],
                    "flat chosen again: gain": sensitivity["flat chosen again"].map(susd).to_numpy(), "flat as chosen: gain": sensitivity["flat as chosen"].map(susd).to_numpy()}))  # fmt: skip
explain(
    "Sensitivity to the cost of a walk",
    why="a recommendation that only holds for one value of an uncertain cost is not a recommendation. The question is whether the rule still pays, and still beats the benchmark, "
    "across the range of costs somebody could defend.",
    good="the gain shrinks as walks get dearer (it should: the rule takes less risk) and stays positive and above the benchmark over the whole range.",
    bad="a gain that turns into a loss when the cost doubles, which would mean the rule is tuned to one assumption.",
    here=f"with a walk at three times the hotels' figure ({usd(3 * WALK[DOWNTOWN])} at {DOWNTOWN}), the model's rule raises its safety margin to {sensitivity.loc[3.0, 'z Downtown']:.2f} standard deviations, "
    f"walks {sensitivity.loc[3.0, 'walked · model']:.0f} guests in the year and still adds {usd(sensitivity.loc[3.0, 'model'])}; the flat limit with its percentages chosen again adds "
    f"{usd(sensitivity.loc[3.0, 'flat chosen again'])}, and with the percentages as first chosen {usd(sensitivity.loc[3.0, 'flat as chosen'])}. At half the cost the model adds "
    f"{usd(sensitivity.loc[0.5, 'model'])}. The model is ahead of the benchmark at every cost tried.",
    plain="however dear a walked guest is taken to be, counting guests with the model beats a fixed percentage, and the dearer the walk, the more a fixed percentage gets wrong.",
)


# %% [markdown]
# ## 10 · Price: how demand answers
#
# The second half of the question is the price. What the hotels need to know is one number per hotel, the **price
# elasticity of demand**: by what percentage requests fall when the price rises by 1%. If it is smaller than 1 in
# size (demand is *inelastic*), a higher price loses fewer guests than it gains in rate, and revenue rises. If it is
# larger than 1 (*elastic*), revenue falls.
#
# The night log has what is needed: the price index of every night (the rate as a multiple of the rate card) and
# the number of requests received for it, including the ones turned away. The elasticity is the slope of a
# regression of the logarithm of requests on the logarithm of price, and there are three ways of running it.

# %%
chapter("10 · Price: how demand answers")
night = bk.nightly(bookings, night_log).assign(turned=night["turned"].to_numpy(), empty=night["empty"].to_numpy())
demand = rv.demand_frame(night_log)
WAYS = {
    "naive": "History, price alone",
    "controlled": "History, with season, weekday, event and trend",
    "experiment": "The price test: 16 weeks of prices set by a draw",
}
price_fits = {(name, how): rv.fit_price(demand[demand["hotel"] == name], how) for name in HOTELS for how in WAYS}


def slope_of(fit):
    """The elasticity with the wider of two standard errors: the usual one, and Newey-West's, which allows a night's surprise to carry over to the next."""
    plain_fit, robust_fit = fit
    j = list(plain_fit.params.index).index("log_price")
    estimate, se = float(plain_fit.params.iloc[j]), max(float(plain_fit.bse.iloc[j]), float(robust_fit.bse[j]))
    half = float(st.t.ppf(0.975, plain_fit.df_resid)) * se
    return {
        "estimate": estimate,
        "se": se,
        "low": estimate - half,
        "high": estimate + half,
        "se usual": float(plain_fit.bse.iloc[j]),
        "se Newey-West": float(robust_fit.bse[j]),
    }


elasticity = pd.DataFrame([{"hotel": name, "way": how, **slope_of(fit), "nights": int(fit[0].nobs), "R2": float(fit[0].rsquared), "planted": float(hidden["elasticity"][HOTELS.index(name)])}
                           for (name, how), fit in price_fits.items()]).set_index(["hotel", "way"])  # fmt: skip
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=False)
arm_colour = dict(zip(sim.TEST_ARMS, (GREEN, BLUE, AMBER, PINK)))
for ax, name in zip(axes, HOTELS):
    part = demand[demand["hotel"] == name]
    usual = part[~part["in_test"]]
    ax.scatter(usual["price_index"], usual["requests"], s=5, color=GREY, alpha=0.45, label="ordinary nights")
    xs = np.linspace(part["price_index"].min(), part["price_index"].max(), 50)
    naive_plain = price_fits[(name, "naive")][0]
    ax.plot(
        xs,
        np.exp(naive_plain.params["const"] + naive_plain.params["log_price"] * np.log(xs)),
        color=INK,
        lw=1.4,
        ls="--",
        label=f"history, price alone: {elasticity.loc[(name, 'naive'), 'estimate']:+.2f}",
    )
    tested = part[part["in_test"]]
    arm_mean = tested.groupby("price_test")["log_requests"].agg(["mean", "sem"])
    ax.errorbar(tested.groupby("price_test")["price_index"].mean(), np.exp(arm_mean["mean"]), yerr=1.96 * np.exp(arm_mean["mean"]) * arm_mean["sem"], color=ORANGE, marker="o", ms=7, lw=1.8, capsize=3,
                ecolor=INK, elinewidth=0.9, label=f"price test, average by arm: {elasticity.loc[(name, 'experiment'), 'estimate']:+.2f}", zorder=4)  # fmt: skip
    ax.set(
        title=f"{name}: requests for a night against its price",
        xlabel="price index of the night (1 = the rate card)",
        ylabel="requests received",
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout()
plt.show()
price_view = pd.DataFrame(
    {
        "hotel": [h for h, _ in elasticity.index],
        "how it was estimated": [WAYS[w] for _, w in elasticity.index],
        "nights": elasticity["nights"].map("{:,}".format).to_numpy(),
        "elasticity": elasticity["estimate"].map("{:+.2f}".format).to_numpy(),
        "95% interval": [f"{lo:+.2f} to {hi:+.2f}" for lo, hi in zip(elasticity["low"], elasticity["high"])],
        "planted by the simulator": elasticity["planted"].map("{:+.2f}".format).to_numpy(),
        "contains the truth": [
            "yes" if lo <= t <= hi else "no"
            for lo, hi, t in zip(elasticity["low"], elasticity["high"], elasticity["planted"])
        ],
    }
)
guide(price_view)


def left_over(name):
    """Correlation, on ordinary nights, between the price and the demand that the calendar does not explain."""
    part, fit = demand[demand["hotel"] == name], price_fits[(name, "controlled")][0]
    unexplained = fit.resid + fit.params["log_price"] * part["log_price"]
    usual = ~part["in_test"]
    return float(np.corrcoef(part.loc[usual, "log_price"], unexplained[usual])[0, 1])


manager_link = {name: left_over(name) for name in HOTELS}
E = {name: elasticity.loc[(name, "experiment")] for name in HOTELS}
explain(
    "A price elasticity regression, three times",
    why="in the hotels' history the price was never set at random: the revenue manager raises it when a night looks busy. So dear nights are busy nights, and a regression on "
    "that history measures the manager's foresight and calls it the effect of price. Adding the season, the weekday and the events removes what a calendar can explain, and what "
    "the manager saw beyond the calendar stays in. Only when the price is moved by a draw is the price unrelated to everything else, and its slope the answer of demand.",
    good="an elasticity that is negative, an interval narrow enough to decide with, and (here, where the truth is known) an interval that contains it.",
    bad="a positive elasticity: taken at face value it says that raising prices attracts guests, and a pricing tool fed with it would raise them without limit.",
    here=f"from the history alone the elasticity comes out at {elasticity.loc[(DOWNTOWN, 'naive'), 'estimate']:+.2f} at {DOWNTOWN} and {elasticity.loc[(AIRPORT, 'naive'), 'estimate']:+.2f} at "
    f"{AIRPORT}: the more expensive, the more demand. With the calendar controlled, {elasticity.loc[(DOWNTOWN, 'controlled'), 'estimate']:+.2f} and "
    f"{elasticity.loc[(AIRPORT, 'controlled'), 'estimate']:+.2f}: smaller, and still the wrong sign or indistinguishable from zero (after removing the calendar, price and the "
    f"unexplained demand still have a correlation of {manager_link[DOWNTOWN]:+.2f} at {DOWNTOWN}). In the {E[DOWNTOWN]['nights']:.0f} nights per hotel of the price test the estimate is "
    f"{E[DOWNTOWN]['estimate']:+.2f} at {DOWNTOWN} (95% interval {E[DOWNTOWN]['low']:+.2f} to {E[DOWNTOWN]['high']:+.2f}; planted {E[DOWNTOWN]['planted']:+.2f}) and "
    f"{E[AIRPORT]['estimate']:+.2f} at {AIRPORT} ({E[AIRPORT]['low']:+.2f} to {E[AIRPORT]['high']:+.2f}; planted {E[AIRPORT]['planted']:+.2f}).",
    plain=f"the hotels' own history says that higher prices bring more guests, which is absurd: it is the manager raising prices on nights that were going to be busy anyway. "
    f"The 16 weeks in which prices were set by a draw give the real answer: a price 10% higher loses about {1 - 1.1 ** E[DOWNTOWN]['estimate']:.0%} of the requests at {DOWNTOWN} and about "
    f"{1 - 1.1 ** E[AIRPORT]['estimate']:.0%} at {AIRPORT}.",
    topics=["price elasticity regression"],
)

# %% [markdown]
# ### 10.1 · Can the regression of the price test be trusted?
#
# A regression has assumptions of its own, and the test has one more: that the draw really was a draw.

# %%
check_rows = []
for name in HOTELS:
    plain_fit = price_fits[(name, "experiment")][0]
    tested = demand[(demand["hotel"] == name) & demand["in_test"]]
    balance = stats.chi2_independence(pd.crosstab(tested["price_test"], tested["weekday"]))
    spread_test, curve_test, serial = diag.breusch_pagan(plain_fit), diag.reset(plain_fit), diag.durbin_watson(plain_fit)
    normal_p = float(st.shapiro(plain_fit.resid).pvalue)
    check_rows += [
        (
            name,
            "the arms are balanced across the days of the week",
            f"chi-square p {stats.fmt_p(balance.p)}, Cramér's V {balance.effect:.2f}",
            balance.p >= stats.ALPHA,
            "the draw did not favour any weekday",
        ),
        (
            name,
            "the spread of the errors does not depend on the inputs",
            f"Breusch-Pagan p {stats.fmt_p(spread_test.p)}",
            spread_test.p >= stats.ALPHA,
            "the usual standard errors would be valid",
        ),
        (
            name,
            "the straight line in logarithms is enough",
            f"Ramsey RESET p {stats.fmt_p(curve_test.p)}",
            curve_test.p >= stats.ALPHA,
            "no curve is being missed inside the tested range",
        ),
        (
            name,
            "one night's error does not carry over to the next",
            f"Durbin-Watson {serial['dw']:.2f} (2 = no link), correlation {serial['rho']:+.2f}",
            abs(serial["rho"]) < 0.2,
            "if it does, the usual standard errors are too small",
        ),
        (
            name,
            "the errors are close to normal",
            f"Shapiro-Wilk p {stats.fmt_p(normal_p)}",
            normal_p >= stats.ALPHA,
            f"with {int(plain_fit.nobs)} nights the estimate is close to normal anyway",
        ),
    ]
checks = pd.DataFrame(check_rows, columns=["hotel", "assumption", "check", "holds", "what it means"])
guide(checks.assign(holds=checks["holds"].map({True: "yes", False: "NO"})))
serial_fail = checks[(checks["assumption"].str.startswith("one night")) & ~checks["holds"]]
se_two = {name: (E[name]["se usual"], E[name]["se Newey-West"]) for name in HOTELS}
explain(
    "Diagnostics of the price regression",
    why="the estimate of the slope does not need these assumptions; its interval does. If the errors of neighbouring nights move together (a rainy week, a fair in town), the "
    "nights are worth less than their number says and the usual interval is too narrow.",
    good="every check passes, or the one that fails is the one the standard errors were already built for.",
    bad="reporting the narrow interval and deciding on a precision that is not there.",
    here=(
        f"{len(checks) - int(checks['holds'].sum())} of {len(checks)} checks fail. "
        if not checks["holds"].all()
        else "every check passes. "
    )
    + (
        f"The errors of consecutive nights are linked ({', '.join(serial_fail['hotel'])}), as expected of demand: a busy week is busy every night. "
        if len(serial_fail)
        else ""
    )
    + f"So the standard error was computed twice, with the usual formula and with Newey-West's (seven lags), which allows for that link: {se_two[DOWNTOWN][0]:.3f} and {se_two[DOWNTOWN][1]:.3f} at "
    f"{DOWNTOWN}, {se_two[AIRPORT][0]:.3f} and {se_two[AIRPORT][1]:.3f} at {AIRPORT}. Neither is systematically larger, because the price was drawn anew every night and does not carry over even "
    f"if demand does; every interval in this chapter uses the larger of the two. "
    + "The elasticities are only known inside the range of prices that was tested, 15% either side of the rate card.",
    plain="the price test was a fair draw and its regression is sound. What it says holds for price changes of up to 15%, not beyond.",
)

# %% [markdown]
# ### 10.2 · What the elasticity says to do
#
# An elasticity is not yet a decision. A price change moves three things at once: the rate of every room sold,
# the number of rooms sold, and the costs that come with each occupied room. And on a night that was turning
# guests away, losing some requests costs nothing. A back-of-envelope calculation with the estimated elasticity and
# the hotels' own nights of 2026 predicts the effect of each change; the replay, which knows the true answer of
# every guest, says what would have happened.

# %%
month_of_night = sim.calendar()["month"].to_numpy()
PEAK_MONTHS = {
    name: sorted(
        night[(night["hotel"] == name) & (night["date"].dt.year == 2025)]
        .groupby(night["date"].dt.month)["turned"]
        .mean()
        .loc[lambda share: share > 0.5]
        .index
    )
    for name in HOTELS
}


def price_plan(change_downtown=0.0, change_airport=0.0, airport_months=None):
    """History's price index with each hotel's rates moved by a percentage (for Airport, optionally in some months only), kept inside the prices already charged."""
    change = np.zeros(rv.SHAPE)
    change[0, :] = change_downtown
    change[1, :] = (
        change_airport if airport_months is None else np.where(np.isin(month_of_night, airport_months), change_airport, 0.0)
    )
    return np.clip(np.round(world.pool["price"] * (1 + change), 3), sim.TEST_ARMS.min(), world.pool["price"].max())


base_money = money(runs[TODAY].nights, YEAR)
year_nights = night[night["date"].dt.year == YEAR]
steps = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]
price_rows = []
for name in HOTELS:
    for step in steps:
        replayed = (
            runs[TODAY]
            if step == 0
            else rv.run(world, "today", price=price_plan(step, 0.0) if name == DOWNTOWN else price_plan(0.0, step))
        )
        card = rv.scorecard(replayed.nights[replayed.nights["hotel"] == name], YEAR)
        guess = {
            key: rv.predicted_change(
                year_nights[year_nights["hotel"] == name],
                step,
                E[name][key],
                costs.loc[name, "variable cost per occupied room"],
            )
            for key in ("estimate", "low", "high")
        }
        price_rows.append({"hotel": name, "change": step, "replay": float(money(replayed.nights, YEAR)[name] - base_money[name]), "predicted": guess["estimate"]["contribution"], "predicted low": guess["low"]["contribution"],
                           "predicted high": guess["high"]["contribution"], "occupancy": card["occupancy"], "ADR": card["ADR"], "RevPAR": card["RevPAR"], "room revenue": card["room revenue"]})  # fmt: skip
price_grid = pd.DataFrame(price_rows).set_index(["hotel", "change"])
peak_run = rv.run(world, "today", price=price_plan(0.0, 0.10, PEAK_MONTHS[AIRPORT]))
peak_gain = float(money(peak_run.nights, YEAR)[AIRPORT] - base_money[AIRPORT])
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
for ax, name in zip(axes, HOTELS):
    part = price_grid.loc[name]
    ax.fill_between(
        100 * part.index,
        part[["predicted low", "predicted high"]].min(axis=1),
        part[["predicted low", "predicted high"]].max(axis=1),
        color=HOTEL_COLOUR[name],
        alpha=0.15,
        lw=0,
    )
    ax.plot(
        100 * part.index,
        part["predicted"],
        color=HOTEL_COLOUR[name],
        lw=1.6,
        ls="--",
        label="predicted from the price test (band: its 95% interval)",
    )
    ax.plot(100 * part.index, part["replay"], color=INK, marker="o", ms=5, lw=1.6, label="replay of the year at that price")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(title=f"{name}: contribution of {YEAR} against today's prices", xlabel="change in every night's rate")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    ax.yaxis.set_major_formatter(usd_axis)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout()
plt.show()
PRICE_UP = 0.10
dt_up, ap_up = price_grid.loc[(DOWNTOWN, PRICE_UP)], price_grid.loc[(AIRPORT, PRICE_UP)]
dt_now = price_grid.loc[(DOWNTOWN, 0.0)]
explain(
    "From the elasticity to a price",
    why="the hotels do not need the elasticity, they need to know what to charge. The prediction uses only what the hotels have (the estimate from the price test and their own "
    "nights); the replay is the check that the prediction can be trusted before acting on it.",
    good="prediction and replay agree, the gain is larger than the uncertainty of the estimate, and the change stays inside the prices that were tested.",
    bad="extrapolating: an elasticity measured for changes of up to 15% says nothing about a change of 40%, and one measured over 16 weeks says nothing about what corporate "
    "accounts do when their contracts are renegotiated.",
    here=f"at {DOWNTOWN} demand is inelastic ({E[DOWNTOWN]['estimate']:+.2f}): a rate 10% higher is predicted to add {usd(dt_up['predicted'])} of contribution a year (between "
    f"{usd(min(dt_up['predicted low'], dt_up['predicted high']))} and {usd(max(dt_up['predicted low'], dt_up['predicted high']))} across the interval of the estimate), and the replay gives "
    f"{usd(dt_up['replay'])}: occupancy would go from {dt_now['occupancy']:.1%} to {dt_up['occupancy']:.1%}, the ADR from {usd2(dt_now['ADR'])} to {usd2(dt_up['ADR'])} and RevPAR from "
    f"{usd2(dt_now['RevPAR'])} to {usd2(dt_up['RevPAR'])}. Lowering the rate by 10% would lose {usd(-price_grid.loc[(DOWNTOWN, -0.10), 'replay'])}. At {AIRPORT} demand is close to the point "
    f"where rate and volume cancel out ({E[AIRPORT]['estimate']:+.2f}, interval {E[AIRPORT]['low']:+.2f} to {E[AIRPORT]['high']:+.2f}): the same 10% is predicted to add {usd(ap_up['predicted'])} "
    f"and the replay gives {usd(ap_up['replay'])}, less than predicted because the true elasticity ({E[AIRPORT]['planted']:+.2f}) is at the unfavourable end of the interval. Raising the "
    f"rate there only in the months in which the hotel turned guests away on more than half of the nights of 2025 ({', '.join(month_names[m - 1] for m in PEAK_MONTHS[AIRPORT])}) gives "
    f"{usd(peak_gain)} in the replay.",
    plain=f"the city hotel is leaving money on the table every night: its guests are companies that come anyway. Ten per cent more on its rates is worth about "
    f"{usd(round(dt_up['replay'], -4))} a year, more than twice the whole overbooking rule. The airport hotel should only charge more when it is full anyway.",
)


# %% [markdown]
# ## 11 · The two decisions together
#
# The two levers are not independent. A higher rate loses some requests, so fewer nights fill up and there is less
# to gain from accepting bookings above capacity; and the rate is one of the inputs of the cancellation model, so
# the chances are computed again at the new prices. The plan that comes out of chapters 9 and 10 is replayed whole:
#
# - **Bookings:** accept while the guests expected by the model, plus the safety margin, fit in the hotel.
# - **Prices:** every rate at Downtown 10% higher; at Airport, 10% higher in June, July and August only.

# %%
chapter("11 · The two decisions together")
PLAN_PRICE = price_plan(PRICE_UP, PRICE_UP, PEAK_MONTHS[AIRPORT])
ONLY_RULE, ONLY_PRICE, BOTH = "Overbooking rule alone", "Price plan alone", "Both: the recommendation"
runs[ONLY_RULE] = runs[RULE]
runs[ONLY_PRICE] = rv.run(world, "today", price=PLAN_PRICE)
chances_new = rv.show_table(gone_final, world, price=PLAN_PRICE)  # the model's chances at the new rates
runs[BOTH] = rv.run(world, "model", table=chances_new, z=Z.to_numpy(), price=PLAN_PRICE)
weeks.update({name: by_week(runs[name].nights) for name in (ONLY_RULE, ONLY_PRICE, BOTH)})
plan_cards = pd.DataFrame({name: rv.scorecard(runs[name].nights, YEAR) for name in (TODAY, ONLY_RULE, ONLY_PRICE, BOTH)}).T
plan_cards["gain"] = plan_cards["contribution"] - plan_cards.loc[TODAY, "contribution"]
both_duel = duel_weeks(BOTH, TODAY)
hotel_cards = {
    name: pd.DataFrame(
        {hotel: rv.scorecard(runs[name].nights[runs[name].nights["hotel"] == hotel], YEAR) for hotel in HOTELS}
    )
    for name in (TODAY, BOTH)
}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
bar_names = [ONLY_RULE, ONLY_PRICE, BOTH]
axes[0].bar(range(3), plan_cards.loc[bar_names, "gain"], color=[GREY, GREY, BLUE], width=0.6)
for i, name in enumerate(bar_names):
    axes[0].text(i, plan_cards.loc[name, "gain"] + 6000, usd(plan_cards.loc[name, "gain"]), ha="center", fontsize=9.5)
axes[0].set(
    title=f"Contribution of {YEAR} gained against today", xticks=range(3), ylim=(0, plan_cards["gain"].max() * 1.15)
)
axes[0].set_xticklabels(bar_names)
axes[0].yaxis.set_major_formatter(usd_axis)
for k, (label, colour) in enumerate(((TODAY, GREY), (BOTH, BLUE))):
    values = [hotel_cards[label].loc["RevPAR", hotel] for hotel in HOTELS]
    axes[1].bar(
        np.arange(2) + (k - 0.5) * width,
        values,
        width,
        color=colour,
        label="today" if label == TODAY else "the recommendation",
    )
    for i, v in enumerate(values):
        axes[1].text(i + (k - 0.5) * width, v + 1.5, usd2(v), ha="center", fontsize=9)
axes[1].set(title=f"RevPAR in {YEAR}", xticks=range(2), ylim=(0, 1.15 * hotel_cards[BOTH].loc["RevPAR"].max()))
axes[1].set_xticklabels(HOTELS)
axes[1].yaxis.set_major_formatter(usd_axis)
axes[1].legend(frameon=False)
plt.tight_layout()
plt.show()
kpi_rows = ["occupancy", "ADR", "RevPAR", "revenue per night", "guests walked", "requests turned away"]
kpi_shape = {
    "occupancy": "{:.1%}".format,
    "ADR": usd2,
    "RevPAR": usd2,
    "revenue per night": usd,
    "guests walked": "{:,.0f}".format,
    "requests turned away": "{:,.0f}".format,
}
kpi_after = pd.DataFrame({"KPI": kpi_rows})
for hotel in HOTELS:
    kpi_after[f"{hotel} · today"] = [kpi_shape[k](hotel_cards[TODAY].loc[k, hotel]) for k in kpi_rows]
    kpi_after[f"{hotel} · recommended"] = [kpi_shape[k](hotel_cards[BOTH].loc[k, hotel]) for k in kpi_rows]
kpi_after["Company · today"] = [kpi_shape[k](plan_cards.loc[TODAY, k]) for k in kpi_rows]
kpi_after["Company · recommended"] = [kpi_shape[k](plan_cards.loc[BOTH, k]) for k in kpi_rows]
guide(kpi_after)
overlap = plan_cards.loc[ONLY_RULE, "gain"] + plan_cards.loc[ONLY_PRICE, "gain"] - plan_cards.loc[BOTH, "gain"]
explain(
    "Both levers at once",
    why="two gains measured separately cannot simply be added: each was measured with the other lever untouched. Replaying the whole plan gives the figure that goes into the "
    "accounts, and shows what happens to the hotels' own KPIs.",
    good="the combined gain is close to the sum of the two, and no KPI moves in a way the business would not accept.",
    bad="adding two business cases that overlap, or a plan that raises RevPAR by emptying the hotel.",
    here=f"the overbooking rule alone adds {usd(plan_cards.loc[ONLY_RULE, 'gain'])}, the price plan alone {usd(plan_cards.loc[ONLY_PRICE, 'gain'])}, and the two together "
    f"{usd(plan_cards.loc[BOTH, 'gain'])} (95% interval over the weeks of the year: {usd(both_duel['low'])} to {usd(both_duel['high'])}), {usd(abs(overlap))} "
    f"{'less' if overlap > 0 else 'more'} than their sum. For the company, occupancy goes from {plan_cards.loc[TODAY, 'occupancy']:.1%} to {plan_cards.loc[BOTH, 'occupancy']:.1%}, the ADR from "
    f"{usd2(plan_cards.loc[TODAY, 'ADR'])} to {usd2(plan_cards.loc[BOTH, 'ADR'])}, RevPAR from {usd2(plan_cards.loc[TODAY, 'RevPAR'])} to {usd2(plan_cards.loc[BOTH, 'RevPAR'])} "
    f"({plan_cards.loc[BOTH, 'RevPAR'] / plan_cards.loc[TODAY, 'RevPAR'] - 1:+.1%}) and the revenue of an average night from {usd(plan_cards.loc[TODAY, 'revenue per night'])} to "
    f"{usd(plan_cards.loc[BOTH, 'revenue per night'])}. The price of it: {plan_cards.loc[BOTH, 'guests walked']:.0f} guests walked in the year, on {plan_cards.loc[BOTH, 'nights with a walk']:.0f} "
    f"nights, where today there are none; and {plan_cards.loc[TODAY, 'requests turned away'] - plan_cards.loc[BOTH, 'requests turned away']:,.0f} fewer requests turned away.",
    plain=f"together the two changes are worth about {usd(round(plan_cards.loc[BOTH, 'gain'], -3))} a year. Most of it comes from the price at the city hotel; the overbooking rule adds the rest and "
    f"costs about one walked guest a week.",
)

# %% [markdown]
# ## 12 · From the model to the money: EBITDA, net margin and cash flow
#
# A gain in contribution only matters if it reaches the bottom line. The profit and loss account of the two hotels
# is rebuilt for 2026 twice, as the year was and as it would have been with the recommendation, with the cost
# table of chapter 2. Nothing below the contribution changes: the fixed costs, the depreciation and the interest are
# the same in both.

# %%
chapter("12 · From the model to the money: EBITDA, net margin and cash flow")
pnl_today, pnl_new = rv.pnl(runs[TODAY].nights, YEAR), rv.pnl(runs[BOTH].nights, YEAR)
ratios_today, ratios_new = rv.margins(pnl_today), rv.margins(pnl_new)
pnl_view = pd.DataFrame({"line": pnl_today.index, "today": pnl_today["Company"].map(usd).to_numpy(), "recommended": pnl_new["Company"].map(usd).to_numpy(), "change": (pnl_new["Company"] - pnl_today["Company"]).map(susd).to_numpy(),
                         f"{DOWNTOWN} · change": (pnl_new[DOWNTOWN] - pnl_today[DOWNTOWN]).map(susd).to_numpy(), f"{AIRPORT} · change": (pnl_new[AIRPORT] - pnl_today[AIRPORT]).map(susd).to_numpy()})  # fmt: skip
guide(pnl_view)
ratio_view = pd.DataFrame({"measure": ["EBITDA margin", "net margin"], **{f"{who} · today": ratios_today[who].map("{:.1%}".format).to_numpy() for who in HOTELS + ["Company"]},
                           **{f"{who} · recommended": ratios_new[who].map("{:.1%}".format).to_numpy() for who in HOTELS + ["Company"]}})  # fmt: skip
guide(ratio_view[["measure"] + [f"{who} · {when}" for who in HOTELS + ["Company"] for when in ("today", "recommended")]])
delta = pnl_new["Company"] - pnl_today["Company"]
bridge = [("EBITDA today", pnl_today.loc["EBITDA", "Company"]), ("room revenue", delta["Room revenue"]), ("fees kept", delta["Cancellation and no-show fees"]), ("commissions", delta["Channel commissions"]),
          ("variable costs", delta["Variable cost of occupied rooms"]), ("walked guests", delta["Cost of walking guests"]), ("EBITDA recommended", pnl_new.loc["EBITDA", "Company"])]  # fmt: skip
fig, ax = plt.subplots(figsize=(10.5, 4.0))
level = 0.0
for i, (label, value) in enumerate(bridge):
    if i in (0, len(bridge) - 1):
        ax.bar(i, value, color=GREY if i == 0 else BLUE, width=0.6)
        ax.text(i, value + 15000, usd(value), ha="center", fontsize=9)
        level = value
    else:
        ax.bar(i, value, bottom=level, color=GREEN if value >= 0 else ORANGE, width=0.6)
        ax.text(i, level + max(value, 0) + 15000, susd(value), ha="center", fontsize=9)
        level += value
ax.set(
    title=f"From the EBITDA of {YEAR} to the EBITDA with the recommendation (green adds, orange takes away)",
    xticks=range(len(bridge)),
    ylim=(pnl_today.loc["EBITDA", "Company"] * 0.9, pnl_new.loc["EBITDA", "Company"] * 1.08),
)
ax.set_xticklabels([label for label, _ in bridge])
ax.yaxis.set_major_formatter(usd_axis)
plt.tight_layout()
plt.show()
ebitda_gain = float(delta["EBITDA"])
explain(
    "The profit and loss account, twice",
    why="EBITDA is what the operation leaves before the building is paid for (depreciation), before the bank (interest) and before tax: it is the figure an owner uses to compare "
    "hotels. Net margin is what remains of each dollar of revenue after everything. Cash flow from operations adds back the depreciation, which is a cost on paper and not a payment. "
    "The decisions of this project change revenue and the costs that move with guests; everything else stays, so a small percentage of revenue becomes a large percentage of profit.",
    good="the gain arrives at the bottom line almost whole, and both margins rise.",
    bad="a gain in revenue eaten by commissions, by the cost of the extra rooms or by walks before it reaches EBITDA.",
    here=f"in {YEAR} the company's revenue was {usd(pnl_today.loc['Revenue', 'Company'])} and its EBITDA {usd(pnl_today.loc['EBITDA', 'Company'])}, a margin of {ratios_today.loc['EBITDA margin', 'Company']:.1%}; "
    f"net profit was {usd(pnl_today.loc['Net profit', 'Company'])}, a net margin of {ratios_today.loc['net margin', 'Company']:.1%}. With the recommendation, revenue rises by {usd(delta['Revenue'])} "
    f"({delta['Revenue'] / pnl_today.loc['Revenue', 'Company']:+.1%}) and EBITDA by {usd(ebitda_gain)} ({ebitda_gain / pnl_today.loc['EBITDA', 'Company']:+.1%}), to a margin of "
    f"{ratios_new.loc['EBITDA margin', 'Company']:.1%}. Walks cost {usd(-delta['Cost of walking guests'])}. Net profit rises by {usd(delta['Net profit'])} after tax, to a net margin of "
    f"{ratios_new.loc['net margin', 'Company']:.1%}, and cash flow from operations from {usd(pnl_today.loc['Cash flow from operations', 'Company'])} to {usd(pnl_new.loc['Cash flow from operations', 'Company'])}.",
    plain=f"a {delta['Revenue'] / pnl_today.loc['Revenue', 'Company']:.0%} rise in revenue becomes a {ebitda_gain / pnl_today.loc['EBITDA', 'Company']:.0%} rise in operating profit and a "
    f"{delta['Net profit'] / pnl_today.loc['Net profit', 'Company']:.0%} rise in net profit, because the hotel's big costs do not move.",
    topics=["EBITDA", "net margin"],
)


# %% [markdown]
# ### 12.1 · What if the assumptions are wrong?
#
# Three figures of this project are less certain than the rest: what a walk really costs, how guests answer to
# price beyond the 16 weeks of the test, and whether guests will keep cancelling as they did in 2025. Each is
# moved to an unfavourable value and the year is replayed, today's way and the recommended way, in that world.


# %%
def what_if(label, walk_scale=1.0, stress=1.0, answer=None):
    """The year replayed in another world, today's way and the recommended way; the model and the prices are not touched."""
    base = rv.run(world, "today", stress=stress, elasticity=answer)
    z_here = rv.caution(MARGIN.to_numpy(), WALK.to_numpy() * walk_scale)
    plan_run = rv.run(world, "model", table=chances_new, z=z_here, price=PLAN_PRICE, stress=stress, elasticity=answer)
    accounts_base, accounts_plan = rv.pnl(base.nights, YEAR, walk_scale), rv.pnl(plan_run.nights, YEAR, walk_scale)
    return {"scenario": label, "EBITDA today": accounts_base.loc["EBITDA", "Company"], "EBITDA gain": accounts_plan.loc["EBITDA", "Company"] - accounts_base.loc["EBITDA", "Company"],
            "guests walked": rv.scorecard(plan_run.nights, YEAR)["guests walked"], "net margin today": rv.margins(accounts_base).loc["net margin", "Company"],
            "net margin recommended": rv.margins(accounts_plan).loc["net margin", "Company"]}  # fmt: skip


cautious = [
    min(E[name]["low"], E[name]["high"]) for name in HOTELS
]  # the end of each interval at which guests react most to price
scenarios = pd.DataFrame(
    [
        what_if("As measured"),
        what_if("A walk costs twice the hotels' figure (the rule recomputes its margin)", walk_scale=2.0),
        what_if(
            f"Guests react to price as at the unfavourable end of the test ({cautious[0]:+.2f} and {cautious[1]:+.2f})",
            answer=cautious,
        ),
        what_if("Guests cancel 20% less in 2026 and the model is not refitted", stress=0.8),
        what_if("Guests cancel 20% more in 2026 and the model is not refitted", stress=1.2),
        what_if(
            "All three at once: dear walks, sensitive guests, fewer cancellations",
            walk_scale=2.0,
            stress=0.8,
            answer=cautious,
        ),
    ]
).set_index("scenario")
guide(scenarios.assign(**{"EBITDA today": scenarios["EBITDA today"].map(usd), "EBITDA gain": scenarios["EBITDA gain"].map(susd), "guests walked": scenarios["guests walked"].map("{:.0f}".format),
                          "net margin today": scenarios["net margin today"].map("{:.1%}".format), "net margin recommended": scenarios["net margin recommended"].map("{:.1%}".format)}).reset_index())  # fmt: skip
worst = scenarios.iloc[-1]
fewer = scenarios.iloc[3]
explain(
    "Sensitivity of the result",
    why="the figure of chapter 11 is one number from one set of assumptions. A decision-maker needs to know how far it can fall if the assumptions are wrong, and which "
    "assumption matters most, because that is the one worth spending money to pin down.",
    good="the gain stays clearly positive in every scenario, and the scenario that hurts most points at something that can be measured or watched.",
    bad="a gain that disappears under a plausible change of one assumption, reported without saying so.",
    here=f"as measured, the recommendation adds {usd(scenarios.iloc[0]['EBITDA gain'])} to EBITDA. With walks at twice the cost, {usd(scenarios.iloc[1]['EBITDA gain'])}. If guests react to price as "
    f"strongly as the test allows, {usd(scenarios.iloc[2]['EBITDA gain'])}: this is the assumption that moves the result most, because most of the money comes from the price. If guests cancel "
    f"20% less than the model learned and nobody refits it, the gain is {usd(fewer['EBITDA gain'])} and the guests walked go from {scenarios.iloc[0]['guests walked']:.0f} to "
    f"{fewer['guests walked']:.0f}: the money holds and the service does not, which is why chapter 13 watches the count of guests every month. With everything against it at once, "
    f"the recommendation still adds {usd(worst['EBITDA gain'])} and the net margin goes from {worst['net margin today']:.1%} to {worst['net margin recommended']:.1%}.",
    plain="the plan pays under every bad case tried. The thing most worth checking before committing is how the city hotel's corporate guests react to a higher rate over a "
    "longer time than 16 weeks.",
)

# %% [markdown]
# ## 13 · Deployment, risks and monitoring
#
# **How the rule runs.** Once a day, before the booking engine opens:
#
# 1. Every booking on the books gets its chance of turning up, from the model and the days it still has to wait.
# 2. For each hotel and each of the next 365 nights, the chances are added up: expected guests and their standard
#    deviation.
# 3. The booking engine receives one number per night: how many more rooms it may sell, which is what is left
#    between the rooms of the hotel and the expected guests plus the safety margin.
# 4. The front desk receives the list of bookings to reconfirm three days ahead (chapter 8).
#
# The model itself is fitted again when the monitoring below says so, and at least twice a year.

# %%
chapter("13 · Deployment, risks and monitoring")
first_rows["corrected"] = calibrator(first_rows["raw"].to_numpy(), first_rows["channel"].to_numpy())


def monthly_alarm(rows, column):
    """For each month of stay: (bookings that fell through - expected) / standard deviation of the expected count."""
    spread = rows[column] * (1 - rows[column])
    by = (
        rows.assign(spread=spread)
        .groupby("month_start")
        .agg(happened=("gone", "sum"), expected=(column, "sum"), spread=("spread", "sum"))
    )
    return (by["happened"] - by["expected"]) / np.sqrt(by["spread"])


ota_rows = first_rows[first_rows["channel"] == OTA]
alarm_raw, alarm_fixed = monthly_alarm(ota_rows, "raw"), monthly_alarm(
    ota_rows[ota_rows["arrival_date"] >= bk.TEST_FROM], "corrected"
)
other_alarm = pd.DataFrame(
    {name: monthly_alarm(first_rows[first_rows["channel"] == name], "raw") for name in CHANNELS if name != OTA}
)
fig, ax = plt.subplots(figsize=(11.5, 3.9))
ax.axhspan(-3, 3, color=GREY, alpha=0.15, lw=0)
ax.plot(
    alarm_raw.index,
    alarm_raw,
    color=ORANGE,
    marker="o",
    ms=4,
    lw=1.6,
    label="online agencies, model as fitted in June 2025",
)
ax.plot(
    alarm_fixed.index,
    alarm_fixed,
    color=BLUE,
    marker="o",
    ms=4,
    lw=1.6,
    label="online agencies, with the correction (in use from 2026)",
)
ax.plot(
    other_alarm.index,
    other_alarm.mean(axis=1),
    color=INK,
    lw=1.0,
    ls=":",
    label="the other three channels, model as fitted (average)",
)
ax.axvline(bk.VALIDATION_FROM, color=INK, lw=0.8, ls=":")
ax.set(
    title="The alarm: bookings that fell through against the model's count, by month of stay",
    ylabel="standard deviations (band: within 3)",
)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout()
plt.show()
first_alarm = alarm_raw[alarm_raw.abs() > 3].index.min()
months_out = int((alarm_fixed.abs() > 3).sum())
explain(
    "Monitoring: one chart per channel",
    why="the overbooking rule is only as good as the model's count of guests, and guests change their habits without telling anybody. The cheapest alarm is the comparison "
    "chapter 8 made once, repeated every month for each channel: bookings that fell through against the number the model expected, in standard deviations.",
    good="every channel inside the band of 3 standard deviations month after month; when one leaves it, somebody is told the same week.",
    bad="finding out from the number of guests walked, or from empty rooms, months later.",
    here=f"run on the past, the alarm stays inside the band for every channel until June 2025 and fires for the online agencies in {first_alarm:%B %Y}, the first month of stays after "
    f"their change of offer, and in every month after it. With the correction of chapter 8 in use, the online agencies are outside the band in {months_out} of the {len(alarm_fixed)} months of {YEAR}.",
    plain="a one-line chart, looked at once a month, would have caught the change of July 2025 in its first month. That chart is part of the delivery, not an extra.",
)

# %% [markdown]
# ### 13.1 · If guests change again and nobody refits the model

# %%
stress_rows = []
for change in (0.8, 1.0, 1.2):
    base = rv.run(world, "today", stress=change)
    for label, run_it in (
        (FLAT, lambda: rv.run(world, "flat", FLAT_LEVEL.to_numpy(), stress=change)),
        (RULE, lambda: rv.run(world, "model", table=chance_tables[RULE], z=Z.to_numpy(), stress=change)),
    ):
        outcome = run_it()
        card = rv.scorecard(outcome.nights, YEAR)
        stress_rows.append({"guests cancel": f"{change - 1:+.0%}" if change != 1 else "as in 2025", "rule": label, "gain": float(card["contribution"] - rv.scorecard(base.nights, YEAR)["contribution"]),
                            "guests walked": float(card["guests walked"]), "nights with a walk": float(card["nights with a walk"])})  # fmt: skip
stress_view = pd.DataFrame(stress_rows)
guide(
    stress_view.assign(
        gain=stress_view["gain"].map(susd),
        **{
            "guests walked": stress_view["guests walked"].map("{:.0f}".format),
            "nights with a walk": stress_view["nights with a walk"].map("{:.0f}".format),
        },
    )
)
less = stress_view[stress_view["guests cancel"] == "-20%"].set_index("rule")
same = stress_view[stress_view["guests cancel"] == "as in 2025"].set_index("rule")
explain(
    "A stale model fails in one direction",
    why="a model that expects more cancellations than happen will count too few guests and oversell; one that expects fewer will leave rooms empty. The two errors are not "
    "equally visible: empty rooms are silent, walked guests are not.",
    good="the rule keeps earning with a stale model, and the damage of the bad direction is caught by the monthly alarm before it becomes a habit.",
    bad="a rule that goes on walking guests for a year because nobody compared its count with what happened.",
    here=f"if guests cancelled 20% less than in 2025 and the model were left as it is, its rule would still add {usd(less.loc[RULE, 'gain'])} in the year, and walk "
    f"{less.loc[RULE, 'guests walked']:.0f} guests instead of {same.loc[RULE, 'guests walked']:.0f}. The flat limit, which has no model to go stale and no way of adapting either, would add "
    f"{usd(less.loc[FLAT, 'gain'])} and walk {less.loc[FLAT, 'guests walked']:.0f} instead of {same.loc[FLAT, 'guests walked']:.0f}. The model's advantage in walked guests "
    f"{'survives' if less.loc[RULE, 'guests walked'] < 0.9 * less.loc[FLAT, 'guests walked'] else 'disappears'} when it is stale; its advantage in money does not.",
    plain="when guests become more reliable, any overbooking rule sends more people away, and a model that has not been told does no better than a fixed percentage on that count. "
    "Neither rule notices by itself. The monthly alarm does, and refitting takes minutes.",
)

# %% [markdown]
# ### 13.2 · How a real hotel would test this, and what could go wrong
#
# The replay of chapters 9 to 12 is a luxury of simulated data. A real hotel has one past, and the requests it
# turned away are gone. It would have to try the rule and measure. The replay can at least say **what** to measure
# and for how long.

# %%
today_year = rv.ledger(runs[TODAY].nights[runs[TODAY].nights["date"].dt.year == YEAR]).reset_index(drop=True)
rule_year = rv.ledger(runs[RULE].nights[runs[RULE].nights["date"].dt.year == YEAR]).reset_index(drop=True)
power_z = st.norm.ppf(0.975) + st.norm.ppf(0.80)  # 5% significance, 80% power
weekly_spread, weekly_gain = float(np.std(weeks[TODAY], ddof=1)), float((weeks[RULE] - weeks[TODAY]).mean())
weeks_needed = 2 * (power_z * weekly_spread / weekly_gain) ** 2
busy = (today_year["turned_away"] > 0).to_numpy()
empty_today, empty_rule = (today_year["rooms"] - today_year["occupied"])[busy], (
    rule_year["rooms"] - rule_year["occupied"]
)[busy]
empty_gain, empty_spread = float(empty_today.mean() - empty_rule.mean()), float(empty_today.std(ddof=1))
nights_needed = 2 * (power_z * empty_spread / empty_gain) ** 2
busy_per_week = busy.sum() / 52
risks = pd.DataFrame(
    [
        (
            "guests cancel less than the model learned",
            "the monthly alarm leaves the band; walks rise",
            "refit the correction on the last six months (minutes); cap the rooms sold above capacity per night until it is done",
        ),
        (
            "a walk costs more than the hotels' figure",
            "complaints, lost corporate accounts",
            "the margin is one parameter: raise the cost of a walk and the rule sells less, with no refit",
        ),
        (
            "corporate guests leave after the price rise",
            "requests at Downtown fall more than the test predicted",
            "keep one week in eight at the old rate for a year: a permanent control group",
        ),
        (
            "the rule is trusted on a night it has never seen",
            "a new event, a new channel, a strike",
            "the revenue manager can close the night by hand; overrides are logged and reviewed",
        ),
        (
            "walks fall on the same guests",
            "a loyal guest walked twice",
            "choose who is walked by rule: never a repeat guest, never a prepaid booking, the shortest stay first",
        ),
    ],
    columns=["what can go wrong", "how it would show", "what is done about it"],
)
guide(risks)
explain(
    "Testing it for real: measure the mechanism, not the revenue",
    why="the obvious test is to run the rule in alternate weeks and compare the money. Weeks differ so much from each other that a gain of this size is invisible in revenue "
    "for years. The rule works through one mechanism, fewer empty rooms on the nights that turn guests away, and that can be measured on those nights alone, together with the "
    "walks.",
    good="a test whose length is computed before it starts, on a measure close to what the rule changes.",
    bad="a three-month pilot judged on monthly revenue: whatever it shows is noise, and it will be believed.",
    here=f"the contribution of a week has a standard deviation of {usd(weekly_spread)} and the rule adds {usd(weekly_gain)} a week: detecting that by comparing weeks with and without the "
    f"rule would take about {weeks_needed:,.0f} weeks of each (5% significance, 80% power). On the nights that turn requests away, the rule leaves {empty_gain:.1f} fewer rooms empty "
    f"({empty_rule.mean():.1f} against {empty_today.mean():.1f}), with a standard deviation between nights of {empty_spread:.1f}: about {nights_needed:.0f} such nights of each kind are "
    f"enough, and the two hotels have about {busy_per_week:.0f} of them a week.",
    plain=f"judged on revenue, the pilot would need decades. Judged on empty rooms on full nights, it needs about {2 * nights_needed / busy_per_week:.0f} weeks.",
)


# %% [markdown]
# ## 14 · Glossary: every term, as it was used here
#
# Each term below was applied in this notebook. The last column says where.

# %%
chapter("14 · Glossary: every term, as it was used here")
cover("applied glossary")
seen_topics = covered()
glossary = pd.DataFrame(
    [
        {
            "term": en,
            "what it meant in this project": MEANING[en],
            "chapter": seen_topics.get(en, "NOT COVERED").split(" · ")[0],
        }
        for _, en, _ in TOPICS
    ]
)
guide(glossary.sort_values("term", key=lambda s: s.str.lower()))
not_covered = [en for _, en, _ in TOPICS if en not in seen_topics]
print(f"{len(TOPICS)} terms, {len(TOPICS) - len(not_covered)} demonstrated in this notebook")

# %% [markdown]
# ## 15 · Decision and insights: what to do on Monday

# %%
chapter("15 · Decision and insights: what to do on Monday")
model_card, flat_card, table_card, both_card, today_card = (
    cards.loc[BY_MODEL],
    cards.loc[FLAT],
    cards.loc[BY_TABLE],
    plan_cards.loc[BOTH],
    plan_cards.loc[TODAY],
)
pilot_weeks = 2 * nights_needed / busy_per_week
decisions = [
    f"**Stop closing a night when the bookings reach the number of rooms; close it when the guests expected do.** Every morning each booking gets its chance of turning up from the {CHOSEN.lower()}, and a request "
    f"is accepted while the expected guests plus {Z[DOWNTOWN]:.2f} standard deviations ({Z[AIRPORT]:.2f} at {AIRPORT}) fit in the hotel. Replayed on the requests of {YEAR}, that adds {usd(model_card['gain'])} of contribution "
    f"and walks {model_card['guests walked']:.0f} guests on {model_card['nights with a walk']:.0f} nights. A flat percentage above capacity adds {usd(flat_card['gain'])} and walks {flat_card['guests walked']:.0f}: "
    f"the difference is {usd(vs_flat['difference per year'])} a year (95% interval {usd(vs_flat['low'])} to {usd(vs_flat['high'])}).",
    f"**Raise every rate at {DOWNTOWN} by 10%.** Its demand is inelastic: the price test gives {E[DOWNTOWN]['estimate']:+.2f} (95% interval {E[DOWNTOWN]['low']:+.2f} to {E[DOWNTOWN]['high']:+.2f}). The replay of {YEAR} at "
    f"those rates gives {usd(dt_up['replay'])} more contribution, with occupancy going from {dt_now['occupancy']:.1%} to {dt_up['occupancy']:.1%}. Keep one week in eight at the old rate for a year: 16 weeks of test say "
    f"nothing about what corporate accounts do when contracts are renegotiated.",
    f"**At {AIRPORT}, raise rates by 10% only in {', '.join(month_names[m - 1] for m in PEAK_MONTHS[AIRPORT])}, and never cut them to fill rooms.** Demand there is close to the point where rate and volume cancel out "
    f"({E[AIRPORT]['estimate']:+.2f}, interval {E[AIRPORT]['low']:+.2f} to {E[AIRPORT]['high']:+.2f}). In the months when the hotel is turning guests away the rise is worth {usd(peak_gain)}; a cut of 10% all year would lose "
    f"{usd(-price_grid.loc[(AIRPORT, -0.10), 'replay'])}.",
    f"**Do not set prices from the hotels' own price history.** A regression on it gives an elasticity of {elasticity.loc[(DOWNTOWN, 'naive'), 'estimate']:+.2f} at {DOWNTOWN} and "
    f"{elasticity.loc[(AIRPORT, 'naive'), 'estimate']:+.2f} at {AIRPORT}: higher prices, more guests. It measures the revenue manager raising the rate on nights that were going to be busy. Any pricing tool has to be fed "
    f"with weeks in which the price was moved by a draw.",
    f"**Use the logistic regression, and correct its probabilities by channel on the last six months of stays.** It ranks at least as well as CatBoost (AUC {exam.loc[FINAL, 'AUC']:.3f} against {exam.loc[RIVAL, 'AUC']:.3f} on {YEAR}) "
    f"and the two earn the same in the replay ({susd(vs_rival['difference per year'])} for {RIVAL_MODEL}, interval {susd(vs_rival['low'])} to {susd(vs_rival['high'])}). The correction is worth {usd(vs_fitted['difference per year'])} "
    f"a year and takes minutes to refit.",
    f"**Look at one chart per channel every month.** Bookings that fell through against the model's count, in standard deviations. Run on the past it fires for the online agencies in {first_alarm:%B %Y}, the first month "
    f"of their change. If guests cancelled 20% less and nobody refitted the model, the rule would walk {less.loc[RULE, 'guests walked']:.0f} guests a year instead of {same.loc[RULE, 'guests walked']:.0f}.",
    f"**Give the front desk the reconfirmation list.** Three days before arrival, call the bookings whose chance of not arriving is above {THRESHOLD:.0%}: about {flagged.sum() / days_held:.0f} calls a day, of which "
    f"{precision_at:.0%} reach a booking that was going to fall through, and which cover {recall_at:.0%} of all the bookings that do.",
    f"**Plan and report by hotel, never for 'the company's high season'.** The season explains {simple.loc[simple['hotel'] == DOWNTOWN, 'eta squared'].iloc[0]:.0%} of the weekly rate at {DOWNTOWN} and "
    f"{simple.loc[simple['hotel'] == AIRPORT, 'eta squared'].iloc[0]:.0%} at {AIRPORT}, in opposite directions (interaction: partial eta squared {term[INTERACTION].effect:.2f}).",
    f"**Before rolling out, test the rule on the right measure.** Compared on weekly revenue, the pilot would need about {weeks_needed:,.0f} weeks of each kind. Compared on rooms left empty on the nights that turn "
    f"requests away, and on walks, about {nights_needed:.0f} such nights of each kind: some {pilot_weeks:.0f} weeks. Decide in advance who is walked when it happens: never a repeat guest, never a prepaid booking.",
]
say("\n".join(f"{i}. {d}" for i, d in enumerate(decisions, 1)))
findings = [
    f"Most of the money is in the price, not in the model. Of the {usd(both_card['gain'])} the recommendation adds, the price plan alone accounts for {usd(plan_cards.loc[ONLY_PRICE, 'gain'])} and the overbooking rule alone for "
    f"{usd(plan_cards.loc[ONLY_RULE, 'gain'])}; together they give {usd(abs(overlap))} {'less' if overlap > 0 else 'more'} than their sum.",
    f"Most of the overbooking gain comes from counting expected guests at all, not from the quality of the probabilities: the same rule fed with a spreadsheet table of 24 cells gets {usd(table_card['gain'])}, "
    f"{table_card['gain'] / model_card['gain']:.0%} of what the model gets. The model adds {usd(vs_table['difference per year'])} ({usd(vs_table['low'])} to {usd(vs_table['high'])}) and fewer walks.",
    f"Discarded: CatBoost (AUC {duel['auc_b']:.4f} against {duel['auc_a']:.4f} for the logistic regression on validation, DeLong p {stats.fmt_p(duel['p'])}; no difference in money); a single Platt line and an isotonic curve for "
    f"calibration, which left the online agencies {fix_table.loc['Platt scaling', 'largest |z| by channel']:.1f} and {fix_table.loc['Isotonic regression', 'largest |z| by channel']:.1f} standard deviations off; "
    f"and every flat percentage, the best of which with hindsight adds {usd(flat_best_hindsight)}.",
    f"The rule captures {model_card['gain'] / cards.loc[ORACLE, 'gain']:.0%} of what a hotel that knew who would come could earn ({usd(cards.loc[ORACLE, 'gain'])}). The rest is not a better model away: it is who turns up on the night.",
    f"{late_of_bookings + bookings['no_show'].mean():.1%} of all bookings disappear on the last day or the day before, or never turn up. Those are the rooms that cannot be sold again, and the reason the question "
    f"is asked about every booking every day and not once.",
    f"The odds ratio of an online-agency booking against a direct one is {or_ota:.1f} and the relative risk {rr_ota:.1f}; for flexible against non-refundable, {or_flex:.1f} and {rr_flex:.1f}. With an outcome this "
    f"common the odds ratio is not 'times as likely'.",
    f"The model trained on stays up to June 2025 expected {before_after.loc[True, 'raw']:.1%} of the online agencies' later bookings to fall through, and {before_after.loc[True, 'gone']:.1%} did. A split in time found it; a "
    f"random split would have hidden it inside the training data.",
    f"Two days before arrival the corrected model's count of arrivals is off by {count_table.loc[FINAL, 'typical error (guests per night)']:.1f} guests on a typical night and by "
    f"{count_table.loc[FINAL, 'average error (guests per night)']:+.2f} on average, with {count_table.loc[FINAL, 'nights within 2 standard deviations']:.1%} of nights within 2 standard deviations.",
    f"With a walk costed at three times the hotels' figure the rule still adds {usd(sensitivity.loc[3.0, 'model'])}; with everything against the plan at once (dear walks, sensitive guests, fewer cancellations) "
    f"EBITDA still rises by {usd(worst['EBITDA gain'])}.",
]
say("**What else came out, including what was tried and discarded**\n\n" + "\n".join(f"- {f}" for f in findings))
limits = [
    "The data is simulated. The sizes of the effects were chosen by the author of the simulator; in a real hotel they have to be measured, and they are usually smaller and noisier.",
    "The replay is something no hotel can do with its own past. Its figures say what the rule would have earned in a world that behaves as the simulator does, and the pilot of chapter 13 is not optional.",
    "The elasticities are short-run, measured over 16 weeks and for changes of up to 15%. Competitors do not react in the simulator, and corporate contracts are not renegotiated.",
    "Bookings fall through independently of each other here. In a real hotel a cancelled conference or a closed airport takes many bookings at once, so the true spread of the count of guests is wider than the "
    "rule assumes, and the safety margin should be checked against real nights before trusting it.",
    f"The cost of a walk ({usd(WALK[DOWNTOWN])} and {usd(WALK[AIRPORT])}) does not include a guest who never returns. The sensitivity analysis moves it up to three times; it is still a guess.",
    "One room type per hotel, no group contracts, no minimum-stay rules and one rate per night whatever the day of booking. Each of those is a lever a real revenue manager has.",
    "The re-scoring of a booking assumes that its remaining risk depends on the days left and not on how long it has already waited. That is true of the simulator by construction and would have to be tested on real cancellations.",
]
say("**What this does not show**\n\n" + "\n".join(f"- {text}" for text in limits))
explain(
    "The decision, in one card",
    why="a project ends with what will be done differently, how sure that is, and what would change it.",
    good="a recommendation with its size in money, its uncertainty, and the measurement that will confirm or overturn it.",
    bad="a classifier with a good AUC, and the same booking engine as last year.",
    here=f"more than one booking in four never becomes a guest, and the hotels close their best nights as if all of them would. Accepting bookings by the guests expected adds {usd(model_card['gain'])} a year at the cost "
    f"of {model_card['guests walked']:.0f} walked guests; raising the rates where demand does not react adds {usd(plan_cards.loc[ONLY_PRICE, 'gain'])}. Together they take the EBITDA of {YEAR} from "
    f"{usd(pnl_today.loc['EBITDA', 'Company'])} to {usd(pnl_new.loc['EBITDA', 'Company'])} (interval of the gain: {usd(both_duel['low'])} to {usd(both_duel['high'])}) and the net margin from "
    f"{ratios_today.loc['net margin', 'Company']:.1%} to {ratios_new.loc['net margin', 'Company']:.1%}. The figure most worth checking before committing is the answer of {DOWNTOWN}'s guests to price over a longer time.",
    plain="sell the rooms that fragile bookings will leave empty, charge the city hotel's guests what they are willing to pay, and keep watching whether guests still behave as the model learned.",
)


# %% [markdown]
# ## Tests
#
# The checks a reviewer would make by hand, run on every build. If any fails, the page is not built.


# %%
def test_the_simulator_gives_the_same_hotels_every_time():
    again = sim.simulate()
    pd.testing.assert_frame_equal(again.bookings, raw)
    pd.testing.assert_frame_equal(again.nights, night_log)
    assert np.array_equal(again.truth["history"].accepted, hidden["history"].accepted)


def test_the_planted_flaws_were_found_and_repaired():
    assert repairs["bookings exported twice"] == 950 and repairs["rates without decimal point"] == 170
    assert (
        repairs["lead times that disagree with the dates"] == 210
        and repairs["bookings without a number of children"] == 420
    )
    assert bookings["booking_id"].is_unique and len(bookings) == int(hidden["history"].accepted.sum())
    assert (
        not (bookings["status"] == "Due in").any()
        and (bookings["lead_time"] >= 0).all()
        and bookings["children"].notna().all()
    )
    assert bookings["adr"].max() < 500


def test_the_scorecard_adds_up_and_matches_the_simulator():
    for name in HOTELS:
        assert np.isclose(kpi.loc["RevPAR", name], kpi.loc["occupancy", name] * kpi.loc["ADR", name])
    truth_nights = hidden["nights"]
    assert np.array_equal(
        night["occupied"].to_numpy(), truth_nights["occupied"].to_numpy()
    )  # the bookings alone rebuild every night
    assert abs(night["room_revenue"].sum() - truth_nights["room_revenue"].sum()) < 5.0
    assert abs(night["commission"].sum() - truth_nights["commission"].sum()) < 5.0


def test_the_two_way_anova_matches_statsmodels():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    fit = smf.ols("adr ~ C(hotel, Sum) * C(season, Sum)", weekly).fit()
    theirs = sm.stats.anova_lm(fit, typ=3)
    ours = anova.table.set_index("term")
    for ours_name, theirs_name in (
        ("hotel", "C(hotel, Sum)"),
        ("season", "C(season, Sum)"),
        (INTERACTION, "C(hotel, Sum):C(season, Sum)"),
    ):
        assert np.isclose(ours.loc[ours_name, "F"], theirs.loc[theirs_name, "F"], rtol=1e-8)
        assert np.isclose(ours.loc[ours_name, "sum of squares"], theirs.loc[theirs_name, "sum_sq"], rtol=1e-8)
    wald = smf.ols("adr ~ C(hotel, Sum) * C(season, Sum)", weekly).fit(cov_type="HC3").wald_test_terms(scalar=True).table
    assert np.isclose(sturdy[INTERACTION].statistic * 3, wald.loc["C(hotel, Sum):C(season, Sum)", "statistic"], rtol=1e-6)
    assert np.isclose(
        anova.table["eta squared"].sum(), 1.0, atol=0.05
    )  # Type III shares do not add up exactly when the cells are unequal


def test_effect_sizes_are_what_they_claim():
    assert 0 <= deposit_test.effect <= 1 and 0 <= channel_test.effect <= 1
    assert or_ota > rr_ota > 1 and or_flex > rr_flex > 1  # with a common outcome the odds ratio is further from 1
    assert np.isclose(
        rr_ota, (ota_direct.iloc[0, 0] / ota_direct.iloc[0].sum()) / (ota_direct.iloc[1, 0] / ota_direct.iloc[1].sum())
    )
    u_stat = st.mannwhitneyu(lead_gone, lead_came).statistic
    assert np.isclose(ranks.effect, 2 * u_stat / (len(lead_gone) * len(lead_came)) - 1)
    assert np.isclose(means_log.effect, stats.cohen_d(np.log1p(lead_gone), np.log1p(lead_came)))


def test_the_planted_lead_time_curve_is_in_the_data():
    assert curve_gap < 0.015  # observed shares within a point and a half of the planted ones, on average
    for name in ("Direct", OTA):
        assert abs(daily_risk.loc[name, "estimated"] / daily_risk.loc[name, "planted"] - 1) < 0.25
    assert lead_curve.loc[lead_curve["deposit_type"] == "Flexible", "observed"].is_monotonic_increasing


def test_the_learning_table_only_holds_bookings_that_were_alive():
    assert (learn.groupby("booking_id")["part"].nunique() == 1).all()
    later = learn[~learn["at_booking"]]
    assert (later["days_left"] < later["lead_time"]).all()
    cancelled_ahead = bookings.set_index("booking_id").pipe(
        lambda b: (b["arrival_date"] - b["status_date"]).dt.days.where(b["cancelled"])
    )
    ahead_of_row = later["booking_id"].map(cancelled_ahead)
    assert (
        ahead_of_row.isna() | (ahead_of_row < later["days_left"])
    ).all()  # never a row for a checkpoint after the cancellation
    assert int(learn["at_booking"].sum()) == len(bookings)
    assert (
        train["arrival_date"].max()
        < valid["arrival_date"].min()
        <= valid["arrival_date"].max()
        < held["arrival_date"].min()
    )


def test_no_input_comes_from_the_future():
    assert not set(bk.FEATURES) & set(bk.LEAKS)
    assert not any(leak in column for column in bk.design(train.head(50)).columns for leak in ("status", "room", "fee"))
    assert auc_leaky > 0.999 > roc_auc_score(y_valid[first_valid], p_valid[CHOSEN][first_valid])


def test_the_corrected_probabilities_can_be_counted():
    assert exam.loc[FINAL, "ECE"] < 0.02 and exam.loc[FINAL, "ECE"] < exam.loc[f"{CHOSEN}, as fitted", "ECE"]
    assert abs(exam.loc[FINAL, "expected to fall through"] - y_held[first_held].mean()) < 0.01
    assert exam.loc[FINAL, "AUC"] > exam.loc[TABLE, "AUC"] and exam.loc[FINAL, "Brier"] < exam.loc[TABLE, "Brier"]
    assert abs(count_table.loc[FINAL, "average error (guests per night)"]) < 0.5
    assert 0.90 <= count_table.loc[FINAL, "nights within 2 standard deviations"] <= 0.99
    assert gaps_final["gap"].abs().max() < 0.02


def test_the_call_list_threshold_was_set_before_the_exam():
    assert np.isclose((p_valid_final[three_valid] >= THRESHOLD).sum() / days_valid, CALLS_PER_DAY, atol=0.01)
    assert precision_at > 2 * y_three.mean() and precision_at > precision_table
    assert np.isclose(recall_at, y_three[flagged].sum() / y_three.sum())


def test_the_booking_engine_against_a_slow_reference():
    pool = world.pool
    pick = np.flatnonzero((pool["hotel"] == 0) & (pool["arrive"] < 45))[:2500]
    run = hidden["history"]
    book, arrive, stay = pool["book_day"][pick], pool["arrive"][pick], pool["stay"][pick]
    release = np.where(run.cancelled[pick], run.cancel_day[pick], np.where(run.no_show[pick], arrive + 1, -1)).astype(
        np.int64
    )
    release_from = np.where(run.cancelled[pick], arrive, arrive + 1).astype(np.int64)
    rooms_small = 25.0  # a small hotel, so that the limit binds
    low, weight = sim._grid_lookup()
    order = np.argsort(np.where(release < 0, np.iinfo(np.int64).max, release), kind="stable").astype(np.int64)
    fast = sim._engine(book, arrive, stay, np.zeros(len(pick), dtype=np.int64), run.exists[pick], release, release_from, ~(run.cancelled | run.no_show)[pick], np.ones((len(pick), len(sim.GRID))), low, weight,
                       np.array([rooms_small, rooms_small]), np.full(rv.SHAPE, rooms_small), np.zeros(rv.SHAPE), np.zeros(rv.SHAPE, dtype=np.int64), order, sim.NIGHTS)  # fmt: skip
    on_books, accepted, pending = {}, np.zeros(len(pick), dtype=bool), []
    for i in range(len(pick)):  # the same rule, written the slow and obvious way
        for j in [j for j in pending if release[j] <= book[i]]:
            for n in range(release_from[j], arrive[j] + stay[j]):
                on_books[n] -= 1
            pending.remove(j)
        if run.exists[pick][i] and all(on_books.get(n, 0) < rooms_small for n in range(arrive[i], arrive[i] + stay[i])):
            accepted[i] = True
            for n in range(arrive[i], arrive[i] + stay[i]):
                on_books[n] = on_books.get(n, 0) + 1
            if release[i] >= 0:
                pending.append(i)
    assert (
        np.array_equal(fast, accepted) and 0.15 < accepted.mean() < 0.95
    )  # the limit binds: most requests are refused, and both versions agree on which


def test_the_replay_respects_each_rule():
    today_nights, flat_nights = runs[TODAY].nights, runs[FLAT].nights
    assert (
        same_as_export and today_nights["walked"].sum() == 0 and (today_nights["on_books"] <= today_nights["rooms"]).all()
    )
    cap = flat_nights["hotel"].map({name: round(ROOMS[name] * (1 + FLAT_LEVEL[name])) for name in HOTELS})
    assert (flat_nights["on_books"] <= cap).all() and flat_nights["walked"].sum() > 0
    assert runs[ORACLE].nights["walked"].sum() == 0 and cards.loc[ORACLE, "gain"] > cards["gain"].drop(ORACLE).max()
    for run in runs.values():
        assert not (run.accepted & ~run.exists).any() and (run.nights["occupied"] <= run.nights["rooms"]).all()


def test_the_safety_margin_follows_the_costs():
    assert np.allclose(st.norm.cdf(Z), WALK / (MARGIN + WALK))
    assert (rv.caution(MARGIN.to_numpy(), 2 * WALK.to_numpy()) > Z.to_numpy()).all()
    assert abs(draws.mean() - books["p_show"].sum()) < 0.1
    assert (
        abs(more.loc[best_extra, "chance of a walk"] - critical[DOWNTOWN]) < 0.12
    )  # the best number of extra bookings sits where the critical ratio says


def test_the_model_rule_beats_the_benchmark_and_the_tie_goes_to_the_simpler_model():
    assert vs_flat["low"] > 0 and cards.loc[BY_MODEL, "guests walked"] < cards.loc[FLAT, "guests walked"]
    assert cards.loc[BY_MODEL, "gain"] > cards.loc[BY_TABLE, "gain"] > cards.loc[FLAT, "gain"] > 0
    assert RULE == BY_MODEL and (rival_tied or vs_rival["difference per year"] < 0)
    assert (sensitivity["model"] > sensitivity["flat chosen again"]).all() and (sensitivity["model"] > 0).all()


def test_the_price_test_recovers_the_planted_elasticities_and_history_does_not():
    for name in HOTELS:
        assert E[name]["low"] <= E[name]["planted"] <= E[name]["high"]
        assert elasticity.loc[(name, "naive"), "estimate"] > 0 > E[name]["high"]  # the trap is real, and the test avoids it
    assert (
        abs(price_grid.loc[(DOWNTOWN, PRICE_UP), "predicted"] / price_grid.loc[(DOWNTOWN, PRICE_UP), "replay"] - 1) < 0.15
    )
    assert PLAN_PRICE.max() <= world.pool["price"].max() and PLAN_PRICE.min() >= sim.TEST_ARMS.min()


def test_the_accounts_add_up():
    for accounts in (pnl_today, pnl_new):
        company = accounts["Company"]
        assert np.isclose(company["Revenue"], company["Room revenue"] + company["Cancellation and no-show fees"])
        assert np.isclose(
            company["EBITDA"],
            company[
                [
                    "Revenue",
                    "Channel commissions",
                    "Variable cost of occupied rooms",
                    "Cost of walking guests",
                    "Fixed costs",
                ]
            ].sum(),
        )
        assert np.isclose(company["Net profit"], company[["EBITDA", "Depreciation", "Interest", "Tax"]].sum())
        assert np.isclose(company["Cash flow from operations"], company["Net profit"] - company["Depreciation"])
    assert np.isclose(ebitda_gain, plan_cards.loc[BOTH, "gain"]) and both_duel["low"] > 0
    assert (scenarios["EBITDA gain"] > 0).all()


def test_every_topic_was_demonstrated():
    assert not_covered == [] and len(TOPICS) == 25
    assert set(covered()) >= {en for _, en, _ in TOPICS}


def test_the_summary_quotes_what_the_code_produced():
    assert (
        f"{len(bookings):,}",
        f"{gone_share:.1%}",
        f"{kpi.loc['occupancy', DOWNTOWN]:.1%}",
        f"{kpi.loc['occupancy', AIRPORT]:.1%}",
    ) == PINS["data"]
    assert (
        CHOSEN,
        f"{exam.loc[FINAL, 'AUC']:.3f}",
        f"{exam.loc[FINAL, 'ECE']:.2%}",
        f"{exam.loc[RIVAL, 'AUC']:.3f}",
    ) == PINS["model"]
    assert (
        usd(cards.loc[FLAT, "gain"]),
        f"{cards.loc[FLAT, 'guests walked']:.0f}",
        usd(cards.loc[BY_MODEL, "gain"]),
        f"{cards.loc[BY_MODEL, 'guests walked']:.0f}",
        usd(cards.loc[ORACLE, "gain"]),
    ) == PINS["rules"]
    assert (usd(vs_flat["difference per year"]), usd(vs_flat["low"]), usd(vs_flat["high"])) == PINS["against the benchmark"]
    assert (
        f"{E[DOWNTOWN]['estimate']:+.2f}",
        f"{E[AIRPORT]['estimate']:+.2f}",
        f"{elasticity.loc[(DOWNTOWN, 'naive'), 'estimate']:+.2f}",
        usd(dt_up["replay"]),
        usd(peak_gain),
    ) == PINS["price"]
    assert (
        usd(plan_cards.loc[BOTH, "gain"]),
        usd(both_duel["low"]),
        usd(both_duel["high"]),
        f"{plan_cards.loc[BOTH, 'guests walked']:.0f}",
    ) == PINS["both"]
    assert (
        usd(pnl_today.loc["EBITDA", "Company"]),
        usd(pnl_new.loc["EBITDA", "Company"]),
        f"{ratios_today.loc['net margin', 'Company']:.1%}",
        f"{ratios_new.loc['net margin', 'Company']:.1%}",
    ) == PINS["accounts"]
    assert (usd(worst["EBITDA gain"]), f"{len(TOPICS)}") == PINS["worst case"]


# %%
PINS = {
    "data": ("120,364", "28.4%", "79.5%", "76.0%"),
    "model": ("Logistic regression", "0.853", "0.68%", "0.849"),
    "rules": ("$95,479", "145", "$139,369", "73", "$220,870"),
    "against the benchmark": ("$43,890", "$28,731", "$59,722"),
    "price": ("-0.58", "-1.25", "+1.26", "$329,730", "$48,182"),
    "both": ("$496,324", "$444,016", "$546,041", "60"),
    "accounts": ("$1,818,282", "$2,314,606", "9.6%", "13.8%"),
    "worst case": ("$421,907", "25"),
}  # the figures quoted in the summary at the top; the last test fails if the code no longer produces them
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "a test failed: the page must not be built"


# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
series_of = lambda values, nd=4: [round(float(v), nd) for v in np.asarray(values, dtype=float).ravel()]  # noqa: E731
records = lambda frame: json.loads(frame.to_json(orient="records", date_format="iso"))  # noqa: E731
z_grid = np.round(
    np.arange(-0.5, 2.51, 0.25), 2
)  # the safety margin of the rule, the same in both hotels, for the page's first chart
z_cards = pd.DataFrame(
    {z: rv.scorecard(rv.run(world, "model", table=chance_tables[RULE], z=float(z)).nights, YEAR) for z in z_grid}
).T
cut_grid = np.round(np.arange(0.04, 0.61, 0.02), 2)  # thresholds of the call list
cut_rows = [{"threshold": float(c), "calls": float((p_three >= c).sum() / days_held), "share": float((p_three >= c).mean()), "precision": float(y_three[p_three >= c].mean()) if (p_three >= c).any() else 0.0,
             "recall": float(y_three[p_three >= c].sum() / y_three.sum())} for c in cut_grid]  # fmt: skip
reliability = {}
for label, name in (("raw", f"{CHOSEN}, as fitted"), ("fixed", FINAL)):
    reliability[label] = {}
    for channel in CHANNELS:
        k = first_held & (channel_held == channel)
        curve = cal.reliability(y_held[k], final_p[name][k], bins=8)
        reliability[label][channel] = {"predicted": series_of(curve["predicted"]), "observed": series_of(curve["observed"])}
hist_values, hist_counts = np.unique(draws, return_counts=True)
results = {
    "seed": SEED,
    "year": YEAR,
    "data": {
        "bookings": int(len(bookings)), "raw_rows": int(len(raw)), "duplicates": repairs["bookings exported twice"], "typos": repairs["rates without decimal point"], "bad_leads": repairs["lead times that disagree with the dates"],
        "no_children": repairs["bookings without a number of children"], "nights": int(len(night_log) // 2), "rooms": {name: int(ROOMS[name]) for name in HOTELS}, "gone": float(gone_share), "cancelled": float(bookings["cancelled"].mean()),
        "no_show": float(bookings["no_show"].mean()), "turned_away": turned_total, "late_share": late_share, "late_of_bookings": float(late_of_bookings + bookings["no_show"].mean()), "learn_rows": int(len(learn)),
        "rows_per_booking": float(rows_per_booking), "features": len(bk.FEATURES), "checkpoints": [int(g) for g in bk.CHECKPOINTS],
        "sets": {name: {"bookings": int(p["at_booking"].sum()), "rows": int(len(p)), "gone": float(p.loc[p["at_booking"], "gone"].mean())} for name, p in parts.items()},
        "requests": int(hidden["history"].exists.sum()), "median_lead": {name: float(median_lead[name]) for name in CHANNELS},
    },  # fmt: skip
    "costs": {
        "variable": {n: float(costs.loc[n, "variable cost per occupied room"]) for n in HOTELS},
        "walk": {n: float(WALK[n]) for n in HOTELS},
        "fixed": {n: float(costs.loc[n, "fixed costs per year"]) for n in HOTELS},
    },
    "kpis": {name: {k: float(v) for k, v in kpi[name].items()} for name in kpi.columns},
    "calendar": {
        "months": month_names, "days": day_names,
        "occupancy": {name: series_of(by_month.loc[name, "occupancy"]) for name in HOTELS}, "adr": {name: series_of(by_month.loc[name, "ADR"], 2) for name in HOTELS},
        "revpar_by_day": {name: series_of(by_day.loc[name, "RevPAR"], 2) for name in HOTELS}, "turned": {name: series_of(turned_month.loc[name]) for name in HOTELS},
    },  # fmt: skip
    "full_nights": records(full_view.reset_index()),
    "conference": {
        "turned": float(event_view.loc[DOWNTOWN, "turned"]),
        "occupancy": float(event_view.loc[DOWNTOWN, "occupancy"]),
        "agency_blocks": agency_blocks,
        "prepaid_holiday": prepaid_holiday,
    },
    "outcomes": {col: [{"name": name, "cancelled": float(table.loc[name, "cancelled"]), "no_show": float(table.loc[name, "no_show"]), "bookings": int(table.loc[name, "bookings"])} for name in order]
                 for col, order, table in (("channel", CHANNELS, outcome_by["channel"]), ("deposit", DEPOSITS, outcome_by["deposit_type"]))},  # fmt: skip
    "anova": {
        "weeks": int(len(weekly)), "seasons": SEASONS, "means": {name: series_of(cell_view.loc[name], 2) for name in HOTELS}, "half": {name: series_of(1.96 * cell_sd.loc[name] / np.sqrt(cell_n.loc[name]), 2) for name in HOTELS},
        "terms": {name: {"F": float(r.statistic), "p": float(r.p), "partial_eta": float(r.effect), "eta": float(r.extra["eta_squared"]), "df": list(r.extra["df"])} for name, r in term.items()},
        "robust": {name: float(r.statistic) for name, r in sturdy.items()}, "assumptions": [{"name": name, "ok": bool(ok), "detail": detail} for name, ok, detail in anova.assumptions],
        "simple": records(simple), "interaction": INTERACTION, "log_interaction": float(log_anova.results[INTERACTION].effect),
    },  # fmt: skip
    "effects": {
        "deposit_v": float(deposit_test.effect), "channel_v": float(channel_test.effect), "or_ota": float(or_ota), "rr_ota": float(rr_ota), "or_flex": float(or_flex), "rr_flex": float(rr_flex), "rank_biserial": float(ranks.effect),
        "p_longer": float(ranks.extra["p_a_greater"]), "cohen_d_log": float(means_log.effect), "cohen_d_raw": float(d_raw), "median_gone": float(np.median(lead_gone)), "median_came": float(np.median(lead_came)),
    },  # fmt: skip
    "lead_curve": records(lead_curve.drop(columns="bin")),
    "daily_risk": records(daily_risk.reset_index()),
    "curve_gap": curve_gap,
    "models": {
        "chosen": CHOSEN, "rival": RIVAL_MODEL, "ladder": records(ladder.reset_index(names="model")), "delong": {k: float(v) for k, v in duel.items()}, "seconds": {LOGIT: seconds_logit, BOOST: seconds_boost},
        "readings": records(readings), "leak_auc": float(auc_leaky), "lead_only_auc": float(auc_lead_only), "tied": bool(tied_models),
    },  # fmt: skip
    "calibration": {
        "ece_valid_raw": float(ece_raw), "gaps_raw": records(gaps_raw.reset_index()), "fixes": records(fix_table.reset_index()), "correction": CORRECTION, "lines": {name: {"shift": a, "slope": b} for name, (a, b) in calibrator.lines.items()},
        "exam": records(exam.reset_index(names="probabilities")), "final": FINAL, "as_fitted": f"{CHOSEN}, as fitted", "rival": RIVAL, "table": TABLE, "hl": {"statistic": float(hl.statistic), "p": float(hl.p)},
        "gaps_final": records(gaps_final.reset_index()), "reliability": reliability, "ota_before": {"expected": float(before_after.loc[False, "raw"]), "observed": float(before_after.loc[False, "gone"])},
        "ota_after": {"expected": float(before_after.loc[True, "raw"]), "observed": float(before_after.loc[True, "gone"])}, "observed_2026": float(y_held[first_held].mean()), "bookings_2026": int(first_held.sum()),
    },  # fmt: skip
    "counts": records(count_table.reset_index(names="probabilities")),
    "calls": {"per_day_target": CALLS_PER_DAY, "threshold": THRESHOLD, "per_day": float(flagged.sum() / days_held), "share": float(flagged.mean()), "precision": precision_at, "recall": recall_at, "base": float(y_three.mean()),
              "precision_table": precision_table, "recall_table": recall_table, "grid": cut_rows},  # fmt: skip
    "night": {
        "date": f"{case['date']:%A %d %B %Y}", "bookings": int(len(books)), "rooms": int(rooms_case), "expected": float(draws.mean()), "sd": float(draws.std()), "came": came_case, "empty": float(case["empty"]),
        "turned_away": float(case["turned_away"]), "best_extra": best_extra, "best_gain": float(more["gain"].max()), "walk_chance": float(more.loc[best_extra, "chance of a walk"]), "hist": {"guests": [int(v) for v in hist_values],
        "share": series_of(hist_counts / hist_counts.sum(), 5)}, "more": records(more), "agents": float(mix_case.get("Travel agent", 0)),
    },  # fmt: skip
    "rule": {
        "margin": {n: float(MARGIN[n]) for n in HOTELS},
        "walk": {n: float(WALK[n]) for n in HOTELS},
        "critical": {n: float(critical[n]) for n in HOTELS},
        "z": {n: float(Z[n]) for n in HOTELS},
    },
    "rules": records(cards.reset_index(names="rule")),
    "flat": {"levels": series_of(flat_levels, 2), "gain_2025": series_of(flat_total[2025], 0), "gain_exam": series_of(flat_total[YEAR], 0), "walked": series_of(flat_walks, 0), "chosen": {n: float(FLAT_LEVEL[n]) for n in HOTELS},
             "best_hindsight": flat_best_hindsight},  # fmt: skip
    "z_grid": {"z": series_of(z_grid, 2), "gain": series_of(z_cards["contribution"] - cards.loc[TODAY, "contribution"], 0), "walked": series_of(z_cards["guests walked"], 0), "nights": series_of(z_cards["nights with a walk"], 0),
               "occupancy": series_of(z_cards["occupancy"], 4), "turned": series_of(z_cards["requests turned away"], 0)},  # fmt: skip
    "duels": records(duels.reset_index(names="comparison")),
    "n_boot": N_BOOT,
    "origin": records(origin.reset_index(names="kind")),
    "sensitivity": records(sensitivity.reset_index()),
    "elasticity": records(elasticity.reset_index()),
    "price_checks": records(checks),
    "price_grid": records(price_grid.reset_index()),
    "price": {
        "up": PRICE_UP,
        "peak_months": [month_names[m - 1] for m in PEAK_MONTHS[AIRPORT]],
        "peak_gain": peak_gain,
        "manager_link": manager_link,
        "test_nights": int(E[DOWNTOWN]["nights"]),
        "arms": series_of(sim.TEST_ARMS, 2),
    },
    "plan": {
        "cards": records(plan_cards.reset_index(names="plan")), "low": float(both_duel["low"]), "high": float(both_duel["high"]), "overlap": float(overlap),
        "hotels": {label: {hotel: {k: float(v) for k, v in hotel_cards[name][hotel].items()} for hotel in HOTELS} for label, name in (("today", TODAY), ("both", BOTH))},
    },  # fmt: skip
    "pnl": {"today": {who: {line: float(v) for line, v in pnl_today[who].items()} for who in pnl_today.columns}, "new": {who: {line: float(v) for line, v in pnl_new[who].items()} for who in pnl_new.columns},
            "margins_today": {who: {m: float(v) for m, v in ratios_today[who].items()} for who in ratios_today.columns}, "margins_new": {who: {m: float(v) for m, v in ratios_new[who].items()} for who in ratios_new.columns},
            "bridge": [{"label": label, "value": float(value)} for label, value in bridge]},  # fmt: skip
    "scenarios": records(scenarios.reset_index()),
    "alarm": {"months": [f"{m:%Y-%m}" for m in alarm_raw.index], "raw": series_of(alarm_raw, 2), "fixed_months": [f"{m:%Y-%m}" for m in alarm_fixed.index], "fixed": series_of(alarm_fixed, 2), "others": series_of(other_alarm.mean(axis=1), 2),
              "first": f"{first_alarm:%B %Y}", "months_out": months_out},  # fmt: skip
    "stress": records(stress_view),
    "pilot": {"weeks_needed": float(weeks_needed), "nights_needed": float(nights_needed), "pilot_weeks": float(pilot_weeks), "empty_today": float(empty_today.mean()), "empty_rule": float(empty_rule.mean()), "weekly_gain": weekly_gain,
              "weekly_spread": weekly_spread, "busy_per_week": float(busy_per_week)},  # fmt: skip
    "names": {"today": TODAY, "flat": FLAT, "by_table": BY_TABLE, "by_model": BY_MODEL, "by_rival": BY_RIVAL, "oracle": ORACLE, "as_fitted": AS_FITTED, "only_rule": ONLY_RULE, "only_price": ONLY_PRICE, "both": BOTH, "hotels": HOTELS,
              "channels": CHANNELS, "deposits": DEPOSITS, "ota": OTA, "logit": LOGIT, "boost": BOOST, "table": TABLE},  # fmt: skip
    "tests_run": 18,
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {
        p: version(p)
        for p in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "catboost", "numba", "matplotlib")
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml10_hotel_revenue.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
