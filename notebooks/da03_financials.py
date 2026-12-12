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
# # Three financial statements, one story
#
# **Question.** Profit is up. So why is there less cash coming in, and who has to act?
#
# **Why the obvious analysis fails.**
#
# - **"Net income grew, so the year was good."** Profit is counted when a sale is invoiced. Cash arrives when
#   the customer pays, and leaves when stock is bought. A company can post a record profit and run out of money
#   in the same quarter.
# - **"Days sales outstanding jumped, so collections are slipping."** The usual formula divides year-end
#   receivables by the year's average sales, so it moves with the season and with growth. And no formula on
#   totals can tell customers who pay late from customers who were sold longer terms. Those are different
#   problems with different owners.
# - **"The new accounts eat cash, so they are bad business."** Cash tied up is an investment. Whether it is a
#   good one depends on the return it earns, not on the sign of the cash flow.
#
# **Approach.**
#
# 1. Simulate a distributor's books as a double-entry ledger: every invoice, payment, purchase and payroll run
#    is a journal entry.
# 2. Build the income statement, the balance sheet and the cash flow statement from the ledger in SQL, and prove
#    that they tie out.
# 3. Walk from profit to cash, line by line.
# 4. Measure how long customers take to pay three ways, and split the change into terms and lateness.
# 5. Ask whether the business that uses the cash earns its keep.
# 6. Put the 2026 sales plan through the balance sheet: how much growth the company can pay for, and which lever
#    buys the most room.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import duckdb
import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.0f}".format, "display.width", 190)
INK = plt.rcParams["text.color"]
T0 = time.time()
sql = lambda q: duckdb.sql(q).df()

# %% [markdown]
# ## 1 · The books
#
# A distributor of equipment and supplies to restaurants. It invoices customers on credit, buys stock from
# suppliers on credit, and sells prepaid annual service contracts. What is planted:
#
# | Planted | Detail |
# |---|---|
# | A new kind of customer | From January 2025 two national chains come on board, ramping from \$0.15 million to \$0.85 million a month, at a 6% discount and on 75-day terms. Independents are on 30 days and regional chains on 45. |
# | More stock | To serve them, the stock target rises from 55 to 80 days of sales during the first half of 2025. |
# | A warehouse | \$2.4 million of building work in August 2024, with a \$2.0 million loan. |
# | Nobody pays late | Every kind of customer pays a few days either side of its terms, in every year. |
#
# The ledger starts six months before 2023 so that receivables, payables and stock are already in motion when
# the first reported year begins.

# %%
ACCOUNTS = pd.DataFrame(
    [
        (1000, "Cash", "asset"),
        (1100, "Accounts receivable", "asset"),
        (1200, "Inventory", "asset"),
        (1500, "Property and equipment", "asset"),
        (1590, "Accumulated depreciation", "asset"),
        (2000, "Accounts payable", "liability"),
        (2100, "Deferred revenue", "liability"),
        (2300, "Debt", "liability"),
        (3000, "Share capital", "equity"),
        (3200, "Dividends", "equity"),
        (4010, "Revenue: equipment", "revenue"),
        (4020, "Revenue: consumables", "revenue"),
        (4030, "Revenue: service contracts", "revenue"),
        (5000, "Cost of goods sold", "expense"),
        (6010, "Payroll", "expense"),
        (6020, "Marketing", "expense"),
        (6030, "Rent", "expense"),
        (6040, "Technology", "expense"),
        (6500, "Depreciation", "expense"),
        (7000, "Interest", "expense"),
        (8000, "Income tax", "expense"),
    ],
    columns=["account", "name", "type"],
)
SEGMENTS = ["Independent restaurants", "Regional chains", "National chains"]
TERMS = dict(zip(SEGMENTS, [30, 45, 75]))
PAY_DAYS = dict(zip(SEGMENTS, [(27, 8), (46, 9), (82, 10)]))
EQUIPMENT_SHARE = dict(zip(SEGMENTS, [0.45, 0.55, 0.65]))
COST = {"Equipment": 0.68, "Consumables": 0.60}
CUTOFF, RATE, TAX, PAY_SUPPLIERS = pd.Timestamp("2026-01-01"), 0.075, 0.24, 35
MONTHS = pd.period_range("2022-07", "2025-12", freq="M")


def stock_days(month: pd.Period) -> float:
    """Days of sales the warehouse aims to hold."""
    if month < pd.Period("2025-01"):
        return 55.0
    return min(80.0, 55.0 + 25.0 * month.month / 6)


def make_company(seed: int = 303) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The general ledger, the invoice register and the service-contract register, July 2022 to December 2025."""
    rng = np.random.default_rng(seed)
    inv = []
    for k, m in enumerate(MONTHS):
        years = (k - 6) / 12
        season = 1 + 0.10 * np.sin(2 * np.pi * (m.month - 3) / 12)
        volume = {
            "Independent restaurants": 1.90e6 * 1.04**years,
            "Regional chains": 0.90e6 * 1.08**years,
            "National chains": 0.0 if m < pd.Period("2025-01") else 0.15e6 + 0.70e6 * (m.month - 1) / 11,
        }
        for seg, count, customers in zip(SEGMENTS, (600, 120, 45), (900, 25, 2)):
            if volume[seg] == 0:
                continue
            n = rng.poisson(count)
            amount = rng.lognormal(0, 0.6, n)
            amount *= volume[seg] * season / amount.sum()
            line = np.where(rng.random(n) < EQUIPMENT_SHARE[seg], "Equipment", "Consumables")
            cost = (
                amount
                * np.where(line == "Equipment", COST["Equipment"], COST["Consumables"])
                / (0.94 if seg == "National chains" else 1.0)
            )
            date = m.to_timestamp() + pd.to_timedelta(rng.integers(0, m.days_in_month, n), unit="D")
            days = np.clip(np.rint(rng.normal(*PAY_DAYS[seg], n)), 3, None)
            inv.append(
                pd.DataFrame(
                    {
                        "date": date,
                        "customer": [f"{seg[:3].upper()}-{c:03d}" for c in rng.integers(0, customers, n)],
                        "segment": seg,
                        "line": line,
                        "amount": amount.round(2),
                        "cost": cost.round(2),
                        "days_to_pay": days,
                    }
                )
            )
    invoices = pd.concat(inv, ignore_index=True).sort_values("date").reset_index(drop=True)
    invoices.insert(0, "invoice_id", np.arange(len(invoices)))
    invoices["due_date"] = invoices.date + pd.to_timedelta(invoices.segment.map(TERMS), unit="D")
    invoices["paid_date"] = (invoices.date + pd.to_timedelta(invoices.days_to_pay, unit="D")).where(lambda d: d < CUTOFF)
    invoices = invoices.drop(columns="days_to_pay")

    con = []
    for k, m in enumerate(MONTHS):
        n = rng.poisson(40 * 1.10 ** ((k - 6) / 12))
        con.append(
            pd.DataFrame(
                {
                    "date": m.to_timestamp() + pd.to_timedelta(rng.integers(0, m.days_in_month, n), unit="D"),
                    "amount": 4800.0,
                }
            )
        )
    contracts = pd.concat(con, ignore_index=True)

    posts = []

    def post(date, debit: int, credit: int, amount, source: str) -> None:
        d = pd.DataFrame(
            {
                "date": pd.to_datetime(date),
                "debit_account": debit,
                "credit_account": credit,
                "amount": np.round(amount, 2),
                "source": source,
            }
        )
        posts.append(d[(d.date < CUTOFF) & (d.amount != 0)])

    month_end = lambda m: m.to_timestamp(how="end").normalize()
    for line, account in (("Equipment", 4010), ("Consumables", 4020)):
        sel = invoices[invoices.line == line]
        post(sel.date, 1100, account, sel.amount, "invoice")
    post(invoices.date, 5000, 1200, invoices.cost, "cost of goods sold")
    paid = invoices[invoices.paid_date.notna()]
    post(paid.paid_date, 1000, 1100, paid.amount, "customer payment")
    post(contracts.date, 1000, 2100, contracts.amount, "contract sold")
    for j in range(12):  # a contract is earned in twelve equal months, starting with the month it is sold
        post(
            (contracts.date.dt.to_period("M") + j).dt.to_timestamp(how="end").dt.normalize(),
            2100,
            4030,
            contracts.amount / 12,
            "contract earned",
        )

    sales = invoices.groupby(invoices.date.dt.to_period("M")).amount.sum().reindex(MONTHS)
    cogs = invoices.groupby(invoices.date.dt.to_period("M")).cost.sum().reindex(MONTHS)
    earned = pd.Series(0.0, index=MONTHS)
    for j in range(12):
        earned = earned.add(
            (contracts.groupby(contracts.date.dt.to_period("M") + j).amount.sum() / 12).reindex(MONTHS).fillna(0)
        )
    opening_stock = stock_days(MONTHS[0]) / 30 * cogs.iloc[0]
    post(
        [MONTHS[0].to_timestamp()] * 4,
        [1500, 1200, 1000, 3000],
        [3000, 3000, 3000, 2300],
        [4.0e6, opening_stock, 3.2e6, 3.0e6],
        "opening balance",
    )
    stock, gross_ppe, debt = opening_stock, 4.0e6, 3.0e6
    for k, m in enumerate(MONTHS):
        years, end = (k - 6) / 12, month_end(m)
        target = stock_days(m) / 30 * (cogs.iloc[k + 1] if k + 1 < len(MONTHS) else cogs.iloc[k] * 1.02)
        purchase = max(cogs.iloc[k] + target - stock, 0.0)
        stock += purchase - cogs.iloc[k]
        bought = m.to_timestamp() + pd.Timedelta(days=14)
        post([bought], 1200, 2000, [purchase], "stock purchase")
        post([bought + pd.Timedelta(days=PAY_SUPPLIERS)], 2000, 1000, [purchase], "supplier payment")
        payroll = 0.75e6 * 1.05**years + (0.06e6 if m >= pd.Period("2025-01") else 0.0)
        opex = {6010: payroll, 6020: 0.022 * sales.iloc[k], 6030: 0.09e6, 6040: 0.05e6 * 1.08**years}
        for account, value in opex.items():
            post([end], account, 1000, [value], "operating expense")
        capex = 0.03e6 + (2.4e6 if m == pd.Period("2024-08") else 0.0)
        post([bought], 1500, 1000, [capex], "capital expenditure")
        gross_ppe += capex
        if m == pd.Period("2024-08"):
            post([m.to_timestamp() + pd.Timedelta(days=9)], 1000, 2300, [2.0e6], "loan drawn")
            debt += 2.0e6
        depreciation, interest = gross_ppe / 96, debt * RATE / 12
        post([end], 6500, 1590, [depreciation], "depreciation")
        post([end], 7000, 1000, [interest], "interest")
        post([end], 2300, 1000, [0.04e6], "loan repayment")
        debt -= 0.04e6
        pretax = sales.iloc[k] + earned.iloc[k] - cogs.iloc[k] - sum(opex.values()) - depreciation - interest
        post([end], 8000, 1000, [TAX * max(pretax, 0.0)], "income tax")
        if m.year >= 2024 and m.month % 3 == 0:
            post([end], 3200, 1000, [0.15e6], "dividend")
    j = pd.concat(posts, ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
    j.insert(0, "entry_id", np.arange(len(j)))
    ledger = pd.concat(
        [
            j.assign(account=j.debit_account, debit=j.amount, credit=0.0),
            j.assign(account=j.credit_account, debit=0.0, credit=j.amount),
        ]
    )[["entry_id", "date", "account", "debit", "credit", "source"]]
    return ledger.sort_values(["entry_id", "debit"], ascending=[True, False]).reset_index(drop=True), invoices, contracts


ledger, invoices, contracts = make_company()
accounts = ACCOUNTS
print(
    f"{ledger.entry_id.nunique():,} journal entries, {len(ledger):,} lines | {len(invoices):,} invoices to {invoices.customer.nunique():,} customers | {len(contracts):,} service contracts"
)
print(ledger.head(4).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
print("\nentries by source:", ledger.groupby("source").entry_id.nunique().sort_values(ascending=False).to_dict())

# %% [markdown]
# ## 2 · Three statements from one ledger
#
# Everything below is a query on the ledger. Nothing is typed in.
#
# - **Income statement**: revenue and expense accounts, summed over the year.
# - **Balance sheet**: every balance-sheet account, summed from the first entry to the last day of the year. Equity
#   is share capital, less dividends, plus all profit to date.
# - **Cash flow statement**, indirect method: profit, plus depreciation, less the growth in receivables and stock,
#   plus the growth in payables and deferred revenue; then investing and financing.
#
# Three checks make the statements trustworthy, and all three are tests in section 8: every journal entry
# balances; assets equal liabilities plus equity at every month end; and the cash flow statement built from the
# balance sheet equals the one built by adding up the cash account directly.

# %%
INCOME_SQL = """
WITH lines AS (
    SELECT year(l.date) AS year,
           CASE WHEN a.type = 'revenue' THEN 'Revenue'
                WHEN a.account = 5000 THEN 'Cost of goods sold'
                WHEN a.account BETWEEN 6010 AND 6040 THEN 'Operating expenses'
                ELSE a.name END                                   AS line,
           sum(CASE WHEN a.type = 'revenue' THEN l.credit - l.debit ELSE l.debit - l.credit END) AS amount
    FROM ledger l JOIN accounts a USING (account)
    WHERE a.type IN ('revenue', 'expense') AND l.date >= DATE '2023-01-01'
    GROUP BY ALL
)
PIVOT lines ON line USING sum(amount) GROUP BY year ORDER BY year
"""
income = sql(INCOME_SQL).set_index("year")
income["Gross profit"] = income["Revenue"] - income["Cost of goods sold"]
income["EBITDA"] = income["Gross profit"] - income["Operating expenses"]
income["Net income"] = income["EBITDA"] - income["Depreciation"] - income["Interest"] - income["Income tax"]
IS_ROWS = [
    "Revenue",
    "Cost of goods sold",
    "Gross profit",
    "Operating expenses",
    "EBITDA",
    "Depreciation",
    "Interest",
    "Income tax",
    "Net income",
]
print("INCOME STATEMENT ($)")
print(income[IS_ROWS].T.to_string())

BALANCE_SQL = """
WITH month_ends AS (
    SELECT DISTINCT last_day(date) AS as_of FROM ledger
), balances AS (
    SELECT m.as_of, a.account, a.name, a.type, sum(l.debit - l.credit) AS balance
    FROM month_ends m JOIN ledger l ON l.date <= m.as_of JOIN accounts a USING (account)
    GROUP BY ALL
)
SELECT as_of,
       sum(balance) FILTER (WHERE account = 1000)                          AS cash,
       sum(balance) FILTER (WHERE account = 1100)                          AS receivables,
       sum(balance) FILTER (WHERE account = 1200)                          AS inventory,
       sum(balance) FILTER (WHERE account = 1500)                          AS gross_ppe,
       sum(balance) FILTER (WHERE account IN (1500, 1590))                 AS net_ppe,
       sum(balance) FILTER (WHERE type = 'asset')                          AS assets,
       -sum(balance) FILTER (WHERE account = 2000)                         AS payables,
       -sum(balance) FILTER (WHERE account = 2100)                         AS deferred_revenue,
       -sum(balance) FILTER (WHERE account = 2300)                         AS debt,
       -sum(balance) FILTER (WHERE type = 'liability')                     AS liabilities,
       -sum(balance) FILTER (WHERE account = 3000)                         AS share_capital,
       coalesce(sum(balance) FILTER (WHERE account = 3200), 0)            AS dividends_to_date,
       -sum(balance) FILTER (WHERE type IN ('revenue', 'expense'))         AS profit_to_date
FROM balances GROUP BY as_of ORDER BY as_of
"""
bs = sql(BALANCE_SQL).set_index("as_of")
bs["equity"] = bs.share_capital - bs.dividends_to_date + bs.profit_to_date
year_end = bs[bs.index.month == 12]
year_end.index = year_end.index.year
BS_ROWS = [
    "cash",
    "receivables",
    "inventory",
    "net_ppe",
    "assets",
    "payables",
    "deferred_revenue",
    "debt",
    "liabilities",
    "equity",
]
print("\nBALANCE SHEET, 31 December ($)")
print(year_end[BS_ROWS].T.to_string())

d = year_end.diff().loc[2023:]
cash_flow = pd.DataFrame(
    {
        "Net income": income["Net income"],
        "Depreciation": income["Depreciation"],
        "Growth in receivables": -d.receivables,
        "Growth in inventory": -d.inventory,
        "Growth in payables": d.payables,
        "Growth in deferred revenue": d.deferred_revenue,
    }
).loc[2023:]
cash_flow["Cash from operations"] = cash_flow.sum(axis=1)
cash_flow["Capital expenditure"] = -d.gross_ppe
cash_flow["Free cash flow"] = cash_flow["Cash from operations"] + cash_flow["Capital expenditure"]
cash_flow["Borrowing less repayment"] = d.debt
cash_flow["Dividends"] = -d.dividends_to_date
cash_flow["Change in cash"] = cash_flow["Free cash flow"] + cash_flow["Borrowing less repayment"] + cash_flow["Dividends"]
cash_flow["Cash at year end"] = year_end.cash
print("\nCASH FLOW STATEMENT ($)")
print(cash_flow.T.to_string())

DIRECT_SQL = """
SELECT year(date) AS year,
       sum(debit - credit) FILTER (WHERE source NOT IN ('capital expenditure', 'loan drawn', 'loan repayment', 'dividend', 'opening balance')) AS operations,
       sum(debit - credit) FILTER (WHERE source = 'capital expenditure')                        AS investing,
       sum(debit - credit) FILTER (WHERE source IN ('loan drawn', 'loan repayment', 'dividend')) AS financing
FROM ledger WHERE account = 1000 AND date >= DATE '2023-01-01' GROUP BY 1 ORDER BY 1
"""
direct = sql(DIRECT_SQL).set_index("year")

# %% [markdown]
# > **Insight.** The income statement of 2025 is the best the company has had: revenue up 21% to \$46.8 million,
# > EBITDA up 36%, net income up 38% to \$2.63 million. The balance sheet of the same date shows cash down from
# > \$5.34 million to \$3.07 million, receivables up from \$3.13 million to \$5.13 million and stock up from
# > \$3.51 million to \$6.51 million.

# %% [markdown]
# ## 3 · From profit to cash
#
# The same walk the cash flow statement makes, for 2024 and 2025 side by side, and the monthly picture: profit
# and cash from operations over the trailing twelve months.

# %%
bridge = cash_flow.loc[
    [2024, 2025],
    [
        "Net income",
        "Depreciation",
        "Growth in receivables",
        "Growth in inventory",
        "Growth in payables",
        "Growth in deferred revenue",
        "Cash from operations",
        "Capital expenditure",
        "Free cash flow",
    ],
].T
bridge["change"] = bridge[2025] - bridge[2024]
print(bridge.to_string(float_format=lambda v: f"{v:,.0f}"))
change = income.loc[[2024, 2025], ["Revenue", "Gross profit", "EBITDA", "Net income"]].T
change["growth"] = change[2025] / change[2024] - 1
change.loc["Cash from operations"] = [
    cash_flow.loc[2024, "Cash from operations"],
    cash_flow.loc[2025, "Cash from operations"],
    cash_flow.loc[2025, "Cash from operations"] / cash_flow.loc[2024, "Cash from operations"] - 1,
]
print()
print(change.to_string(formatters={"growth": "{:+.1%}".format, 2024: "{:,.0f}".format, 2025: "{:,.0f}".format}))
print(
    f"\ngross margin: {income.loc[2024, 'Gross profit'] / income.loc[2024, 'Revenue']:.1%} in 2024, {income.loc[2025, 'Gross profit'] / income.loc[2025, 'Revenue']:.1%} in 2025"
)

MONTHLY_SQL = """
SELECT last_day(l.date) AS month,
       sum(CASE WHEN a.type = 'revenue' THEN l.credit - l.debit WHEN a.type = 'expense' THEN l.credit - l.debit ELSE 0 END) AS net_income,
       sum(l.debit - l.credit) FILTER (WHERE l.account = 1000 AND l.source NOT IN ('capital expenditure', 'loan drawn', 'loan repayment', 'dividend', 'opening balance')) AS cash_from_operations
FROM ledger l JOIN accounts a USING (account) GROUP BY 1 ORDER BY 1
"""
monthly = sql(MONTHLY_SQL).set_index("month")
ttm = monthly.rolling(12).sum().loc["2023-06-30":]

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
axes[0].plot(ttm.index, ttm.net_income / 1e6, color="C0", label="net income")
axes[0].plot(ttm.index, ttm.cash_from_operations / 1e6, color="C1", label="cash from operations")
axes[0].axhline(0, color=INK, lw=0.6)
axes[0].set(title="Trailing twelve months ($ million)")
axes[0].legend(fontsize=8)
axes[1].plot(bs.loc["2023":].index, bs.loc["2023":].cash / 1e6, color="C1", label="cash")
axes[1].plot(bs.loc["2023":].index, bs.loc["2023":].receivables / 1e6, color="C0", label="receivables")
axes[1].plot(bs.loc["2023":].index, bs.loc["2023":].inventory / 1e6, color="C2", label="inventory")
axes[1].set(title="Balance sheet, month end ($ million)")
axes[1].legend(fontsize=8)
import matplotlib.dates as mdates

for a in axes:  # one tick every six months, so the dates do not run into each other
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** Cash from operations went from plus \$2.38 million to minus \$0.83 million, a swing of \$3.2 million
# > in a year when profit rose \$0.73 million. Two lines carry it: stock absorbed \$3.0 million and receivables
# > \$2.0 million, and suppliers financed \$0.5 million of that.
# >
# > **Insight.** The usual suspect is the smaller one. Customers account for two fifths of the cash absorbed and
# > the warehouse for three fifths. EBITDA, at \$4.67 million, says nothing about either.
# >
# > **Insight.** Free cash flow was negative in 2024 too (minus \$0.38 million), for a different reason: \$2.4
# > million of building work, paid for with a loan. That was an investment decision with a date and a budget.
# > The 2025 figure comes from operations and nobody decided it.
# >
# > **Decision.** The monthly pack carries the walk from profit to cash beside the income statement, with stock
# > days and receivable days as the two lines to explain every month.

# %% [markdown]
# ## 4 · How long customers take to pay, measured three ways
#
# 1. **The textbook formula**: receivables at year end, divided by the year's sales per day.
# 2. **Countback**: start from the receivables balance and take away the most recent months of sales, newest
#    first, until it is used up. The days those months cover are the days outstanding. It follows the sales that
#    are actually unpaid instead of an annual average.
# 3. **From the invoices**: the days between invoice and payment, by kind of customer, which no formula on
#    totals can give.
#
# Then the question the first two cannot answer: of the days gained, how many are **terms** the company agreed
# to and how many are customers **paying after the due date**?


# %%
def countback_days(receivables: float, sales_by_month: pd.Series) -> float:
    """Days of the most recent sales needed to add up to the receivables balance (newest month first)."""
    left, days = receivables, 0.0
    for period, sold in sales_by_month.iloc[::-1].items():
        if left <= sold:
            return days + period.days_in_month * left / sold
        left, days = left - sold, days + period.days_in_month
    return float("nan")


credit_sales = invoices.groupby(invoices.date.dt.to_period("M")).amount.sum()
dso = pd.DataFrame(
    {
        "textbook formula": {
            y: year_end.receivables[y] / (credit_sales[credit_sales.index.year == y].sum() / 365)
            for y in (2023, 2024, 2025)
        },
        "countback": {y: countback_days(year_end.receivables[y], credit_sales[:f"{y}-12"]) for y in (2023, 2024, 2025)},
    }
)
paid = invoices[invoices.paid_date.notna()].assign(
    year=lambda f: f.date.dt.year,
    days=lambda f: (f.paid_date - f.date).dt.days,
    late=lambda f: (f.paid_date - f.due_date).dt.days,
)
settled = paid[
    paid.date < "2025-09-01"
]  # invoices old enough that all of them have been paid: no bias towards quick payers
print(dso.to_string(float_format=lambda v: f"{v:.1f}"))
print(
    f"December is the slow month: its sales are {credit_sales['2024-12'] / credit_sales['2024'].mean():.0%} of the 2024 monthly average"
)

by_segment = (
    settled[settled.year >= 2023]
    .groupby(["segment", "year"])
    .apply(
        lambda f: pd.Series(
            {
                "invoiced": f.amount.sum(),
                "days to pay": np.average(f.days, weights=f.amount),
                "days after due date": np.average(f.late, weights=f.amount),
                "paid late": np.average(f.late > 0, weights=f.amount),
            }
        )
    )
    .reindex(SEGMENTS, level=0)
)
print()
print(
    by_segment.to_string(
        float_format=lambda v: f"{v:,.2f}" if abs(v) < 1 else f"{v:,.1f}" if abs(v) < 1000 else f"{v:,.0f}"
    )
)

open_items = invoices[invoices.paid_date.isna()].assign(overdue=lambda f: (CUTOFF - f.due_date).dt.days)
ar_2025 = (
    open_items.groupby("segment")
    .agg(receivable=("amount", "sum"), overdue=("amount", lambda a: a[open_items.loc[a.index, "overdue"] > 0].sum()))
    .reindex(SEGMENTS)
)
unpaid_2024 = invoices[(invoices.date < "2025-01-01") & ((invoices.paid_date >= "2025-01-01") | invoices.paid_date.isna())]
ar = pd.DataFrame(
    {
        "receivable, end 2024": unpaid_2024.groupby("segment").amount.sum().reindex(SEGMENTS).fillna(0),
        "receivable, end 2025": ar_2025.receivable,
        "of which past due": ar_2025.overdue,
    }
)
ar["growth"] = ar["receivable, end 2025"] - ar["receivable, end 2024"]
ar["share of the growth"] = ar.growth / ar.growth.sum()
print()
print(ar.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 2 else f"{v:,.0f}"))


# What is in the receivables at year end is the last quarter's sales, so the split uses that quarter's mix of customers.
def year_end_mix(year: int) -> pd.Series:
    q4 = (
        invoices[(invoices.date >= f"{year}-10-01") & (invoices.date < f"{year + 1}-01-01")]
        .groupby("segment")
        .amount.sum()
        .reindex(SEGMENTS)
        .fillna(0)
    )
    w = q4 / q4.sum()
    seg_days = by_segment.xs(year, level="year").reindex(SEGMENTS)
    return pd.Series(
        {
            "national accounts, share of sales": w["National chains"],
            "days to pay": (w * seg_days["days to pay"]).sum(),
            "terms agreed": (w * pd.Series(TERMS)).sum(),
            "days after due date": (w * seg_days["days after due date"]).sum(),
        }
    )


split = pd.DataFrame({y: year_end_mix(y) for y in (2024, 2025)}).T
split.loc["change"] = split.loc[2025] - split.loc[2024]
print()
print(split.to_string(float_format=lambda v: f"{v:+.2f}"))
print(
    f"\nchange in days outstanding, 2024 to 2025: textbook {dso['textbook formula'][2025] - dso['textbook formula'][2024]:+.1f}, countback {dso['countback'][2025] - dso['countback'][2024]:+.1f}, from the invoices at the year-end mix {split.loc['change', 'days to pay']:+.1f}"
)

# %% [markdown]
# > **Insight.** Days outstanding rose by 8 to 11 days, depending on the measure. The textbook formula reads three
# > days low in an ordinary year, because December is a slow month (92% of the average) and the formula sets
# > December's receivables against a whole year of sales. In 2025 the ramp of the new accounts pushes it the
# > other way, so it lands on the right level (42.5 against 42.7 by countback) and overstates the rise (10.9 days
# > against 8.0).
# >
# > **Insight.** Nobody is paying later than before. Independent restaurants pay in 27 days in every year, three
# > days before the due date, and regional chains in 45 to 46. Of the \$2.0 million of new receivables, 92% is the
# > national accounts.
# >
# > **Insight.** At the year-end mix of customers, days to pay rose 9.4: 7.9 of them are terms the company agreed
# > to and 1.5 are payment after the due date. The lateness is real and small: the national accounts pay 6.7
# > days after their 75 days, and 74% of what they are invoiced is paid late. \$0.45 million of the \$5.13 million
# > outstanding is past due.
# >
# > **Decision.** This is a contract matter and not a collections failure. Collections gets one task, the week the
# > national accounts take beyond their terms. The terms themselves go to whoever negotiates the next national
# > contract, with the cost of each extra day worked out in section 6.

# %% [markdown]
# ## 5 · Is the business that uses the cash worth it?
#
# The national accounts tie up receivables and stock. That capital has a cost, and the accounts have a margin.
# Both are put on the same line: profit of the segment in 2025 after the people hired to serve it, and after a
# charge for the capital it uses at the company's borrowing rate.

# %%
y25 = invoices[invoices.date.dt.year == 2025]
seg = y25.groupby("segment").agg(revenue=("amount", "sum"), cost=("cost", "sum")).reindex(SEGMENTS)
seg["gross profit"] = seg.revenue - seg.cost
seg["gross margin"] = seg["gross profit"] / seg.revenue
seg["receivables, end 2025"] = ar_2025.receivable
extra_stock = year_end.inventory[2025] - 55 / 30 * invoices[invoices.date.dt.to_period("M") == "2025-12"].cost.sum() * 1.02
seg["stock held for it"] = [
    0.0,
    0.0,
    extra_stock,
]  # the stock above the old 55-day target is there for the national accounts
seg["capital used"] = seg["receivables, end 2025"] + seg["stock held for it"]
seg["account team"] = [0.0, 0.0, 12 * 0.06e6]
seg["capital charge"] = RATE * seg["capital used"]
seg["profit after capital charge"] = seg["gross profit"] - seg["account team"] - seg["capital charge"]
seg["return on capital used"] = (seg["gross profit"] - seg["account team"]) / seg["capital used"]
december = invoices[(invoices.date.dt.to_period("M") == "2025-12") & (invoices.segment == "National chains")]
run_rate = 12 * (december.amount.sum() - december.cost.sum()) - 12 * 0.06e6
print(seg.T.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 5 else f"{v:,.0f}"))
print(
    f"\nnational accounts at December's rate: ${run_rate:,.0f} a year before the capital charge, {run_rate / seg.loc['National chains', 'capital used']:.0%} on the capital they use; the loan costs {RATE:.1%}"
)

# %% [markdown]
# > **Insight.** In their first year the national accounts brought \$5.96 million of sales at a 30.6% gross margin,
# > against 36% for the other customers. After the \$0.72 million account team they earned \$1.1 million on \$3.9
# > million of capital: \$1.85 million of receivables and \$2.04 million of stock above the old target. That is a
# > 28% return in a ramp year, and 56% at December's rate of sales. The company borrows at 7.5%.
# >
# > **Decision.** Keep the accounts. The problem to solve is how to finance them, not whether to have them. Charging
# > each segment for the capital it uses (\$0.29 million here) belongs in the segment report, so that the next
# > contract is priced with it.

# %% [markdown]
# ## 6 · 2026: how much growth can the company pay for?
#
# The sales plan for 2026 signs two more national chains and takes the national accounts from \$0.85 million a
# month to \$2.4 million by December. Every dollar of those sales needs about 82 days of receivables and 80 days
# of stock before it returns as cash.
#
# A driver-based projection puts the plan through the balance sheet. Independents grow 4% a year and regional
# chains 8%, as before. Receivables are days-to-pay times daily sales, stock is the target days times daily
# cost, payables are 35 days of purchases. Costs, tax, loan service and dividends continue as in 2025, and the
# national account team grows with the accounts. The bank requires \$1.0 million of cash at all times.

# %%
MIN_CASH, PLAN = 1.0e6, 2.4e6
last_q = invoices[invoices.date >= "2025-10-01"]
BASE = {s: last_q[last_q.segment == s].amount.sum() / 3 for s in SEGMENTS}
COST_RATIO = {s: last_q[last_q.segment == s].cost.sum() / last_q[last_q.segment == s].amount.sum() for s in SEGMENTS}
DAYS_NOW = by_segment.xs(2025, level="year")["days to pay"].to_dict()
NATIONAL_NOW = float(
    invoices[(invoices.date.dt.to_period("M") == "2025-12") & (invoices.segment == "National chains")].amount.sum()
)
CONTRACT_REVENUE = float(ledger[(ledger.account == 4030) & (ledger.date >= "2025-10-01")].credit.sum() / 3) * 1.10
DEFERRED_DRIFT = float(bs.deferred_revenue.iloc[-1] - bs.deferred_revenue.iloc[-13]) / 12


def project(
    national_december: float = PLAN, national_terms: float = 75.0, stock_target: float = 80.0, dividends: bool = True
) -> pd.DataFrame:
    """Month-by-month 2026 under the stated drivers: sales, profit, working capital and cash."""
    last = bs.iloc[-1]
    cash, receivables, stock, payables, gross_ppe, debt = (
        last.cash,
        last.receivables,
        last.inventory,
        last.payables,
        last.gross_ppe,
        last.debt,
    )
    rows = []
    for k, m in enumerate(pd.period_range("2026-01", "2026-12", freq="M")):
        season = 1 + 0.10 * np.sin(2 * np.pi * (m.month - 3) / 12)
        sales = {
            "Independent restaurants": BASE["Independent restaurants"] / 0.95 * 1.04 ** ((k + 1.5) / 12) * season,
            "Regional chains": BASE["Regional chains"] / 0.95 * 1.08 ** ((k + 1.5) / 12) * season,
            "National chains": NATIONAL_NOW + (national_december - NATIONAL_NOW) * (k + 1) / 12,
        }
        days = {**DAYS_NOW, "National chains": national_terms + DAYS_NOW["National chains"] - TERMS["National chains"]}
        cost = sum(sales[s] * COST_RATIO[s] for s in SEGMENTS)
        new_receivables = sum(sales[s] * days[s] / 30 for s in SEGMENTS)
        new_stock = stock_target / 30 * cost
        new_payables = (cost + new_stock - stock) * PAY_SUPPLIERS / 30
        opex = (
            0.75e6 * 1.05 ** (3 + k / 12)
            + 0.06e6 * sales["National chains"] / NATIONAL_NOW
            + 0.022 * sum(sales.values())
            + 0.09e6
            + 0.05e6 * 1.08 ** (3 + k / 12)
        )
        gross_ppe += 0.03e6
        depreciation, interest = gross_ppe / 96, debt * RATE / 12
        pretax = sum(sales.values()) + CONTRACT_REVENUE - cost - opex - depreciation - interest
        net_income = pretax - TAX * max(pretax, 0)
        operations = (
            net_income
            + depreciation
            - (new_receivables - receivables)
            - (new_stock - stock)
            + (new_payables - payables)
            + DEFERRED_DRIFT
        )
        cash += operations - 0.03e6 - 0.04e6 - (0.15e6 if dividends and m.month % 3 == 0 else 0.0)
        receivables, stock, payables, debt = new_receivables, new_stock, new_payables, debt - 0.04e6
        rows.append(
            {
                "month": str(m),
                "sales": sum(sales.values()),
                "net income": net_income,
                "cash from operations": operations,
                "receivables": receivables,
                "stock": stock,
                "cash": cash,
            }
        )
    return pd.DataFrame(rows).set_index("month")


plan = project()
print(plan.to_string(float_format=lambda v: f"{v:,.0f}"))
OPTIONS = {
    "The sales plan as written": {},
    "No new national business": {"national_december": NATIONAL_NOW},
    "Plan, national terms at 60 days": {"national_terms": 60.0},
    "Plan, stock target back to 65 days": {"stock_target": 65.0},
    "Plan, both": {"national_terms": 60.0, "stock_target": 65.0},
    "Plan, no dividends": {"dividends": False},
}
paths = pd.DataFrame({name: project(**kw).cash for name, kw in OPTIONS.items()})
profits = pd.Series({name: project(**kw)["net income"].sum() for name, kw in OPTIONS.items()})
summary = pd.DataFrame(
    {
        "net income 2026": profits,
        "lowest cash": paths.min(),
        "in": paths.idxmin(),
        "cash at the end of 2026": paths.iloc[-1],
        "months below the bank's minimum": (paths < MIN_CASH).sum(),
    }
)
print()
print(summary.to_string(float_format=lambda v: f"{v:,.0f}"))

GROWTH_GRID = np.round(np.linspace(NATIONAL_NOW, 3.2e6, 13), -3)
POLICIES = {
    "75-day terms, 80 days of stock": (75.0, 80.0),
    "60-day terms, 80 days of stock": (60.0, 80.0),
    "60-day terms, 65 days of stock": (60.0, 65.0),
}
growth = pd.DataFrame(
    {name: [project(g, *policy).cash.min() for g in GROWTH_GRID] for name, policy in POLICIES.items()}, index=GROWTH_GRID
)
growth["net income 2026"] = [project(g)["net income"].sum() for g in GROWTH_GRID]
growth.index.name = "national sales a month by December 2026"


def affordable(policy: str) -> float:
    """Largest December run-rate of national sales that keeps cash above the bank's minimum all year (linear interpolation)."""
    y = growth[policy].to_numpy()
    if (y >= MIN_CASH).all():
        return float("inf")
    i = int(np.argmax(y < MIN_CASH))
    return (
        float(GROWTH_GRID[i - 1] + (GROWTH_GRID[i] - GROWTH_GRID[i - 1]) * (y[i - 1] - MIN_CASH) / (y[i - 1] - y[i]))
        if i
        else float(GROWTH_GRID[0])
    )


limits = pd.Series({name: affordable(name) for name in POLICIES})
LATE_GRID = np.arange(0, 15.5, 0.5)
later = pd.Series({x: project(PLAN, 75 + x).cash.min() for x in LATE_GRID})
slack_days = float(LATE_GRID[np.argmax(later.to_numpy() < MIN_CASH)])
print()
print(growth.to_string(float_format=lambda v: f"{v:,.0f}"))
print(
    "\nlargest national run-rate the company can finance itself: "
    + " | ".join(f"{k}: " + (f"${v:,.0f} a month" if np.isfinite(v) else f"no limit up to ${GROWTH_GRID.max():,.0f} a month, the top of the range tested") for k, v in limits.items())
)
print(
    f"on the plan, the bank's minimum is breached if the national accounts pay {slack_days:.1f} days later than they do now"
)

# %% [markdown]
# > **Insight.** The plan doubles profit, to \$5.1 million, and takes cash down to \$1.27 million in July: \$0.27
# > million above the bank's minimum. On today's terms and stock target the company can finance national sales
# > of up to \$2.57 million a month by December; the plan asks for \$2.40 million. A 7% overshoot, or national
# > accounts paying five days later, breaches the covenant in a record year.
# >
# > **Insight.** The levers, by the cash they add at the lowest point: stock target back to 65 days, \$1.67
# > million; 60-day terms for the national accounts, \$0.86 million; skipping the dividend, \$0.30 million. The
# > largest lever is the one that needs no negotiation with anyone outside the building. Moving to it costs a
# > month: buying less shrinks what is owed to suppliers before the stock comes down.
# >
# > **Decision.** Approve the plan on two conditions. The stock target returns to 65 days unless operations can
# > show that service to the national accounts needs 80. New national contracts are signed at 60 days. A
# > revolving credit line of about \$1 million is arranged now, while the accounts look their best, as insurance
# > and not as the plan.

# %% [markdown]
# ## 7 · The dashboard's data
#
# The page's live dashboard reads the invoice register grouped by quarter, product line and kind of customer.

# %%
CUBE_SQL = """
SELECT CAST(year(date) AS VARCHAR)                                        AS year,
       CAST(year(date) AS VARCHAR) || ' Q' || CAST(quarter(date) AS VARCHAR) AS quarter,
       line, segment,
       count(*)                                                           AS invoices,
       sum(amount)                                                        AS revenue,
       sum(amount - cost)                                                 AS gross_profit,
       count(paid_date)                                                   AS paid,
       coalesce(sum(amount) FILTER (WHERE paid_date IS NOT NULL), 0)      AS paid_value,
       coalesce(sum(amount * date_diff('day', date, paid_date)), 0)       AS value_days,
       coalesce(sum(amount) FILTER (WHERE paid_date IS NULL), 0)          AS unpaid
FROM invoices WHERE date >= DATE '2023-01-01'
GROUP BY ALL ORDER BY ALL
"""
cube = sql(CUBE_SQL)
print(f"{len(cube):,} rows for {len(invoices[invoices.date >= '2023-01-01']):,} invoices")

# %% [markdown]
# ## 8 · Tests


# %%
def test_every_journal_entry_balances():
    by_entry = ledger.groupby("entry_id").agg(debit=("debit", "sum"), credit=("credit", "sum"), lines=("account", "size"))
    assert (
        (by_entry.lines == 2).all()
        and np.allclose(by_entry.debit, by_entry.credit)
        and (ledger[["debit", "credit"]] >= 0).all().all()
    )
    assert ledger.account.isin(ACCOUNTS.account).all() and (ledger.date < CUTOFF).all()


def test_assets_equal_liabilities_plus_equity_at_every_month_end():
    assert len(bs) == len(MONTHS) and np.allclose(bs.assets, bs.liabilities + bs.equity, atol=0.01)
    assert (bs[["receivables", "inventory", "payables", "deferred_revenue", "debt"]] >= -0.01).all().all()


def test_statements_match_pandas():
    names = ACCOUNTS.set_index("account")
    l23 = ledger[ledger.date >= "2023-01-01"].assign(
        type=lambda f: f.account.map(names.type), year=lambda f: f.date.dt.year
    )
    revenue = (l23[l23.type == "revenue"].credit - l23[l23.type == "revenue"].debit).groupby(l23.year).sum()
    expenses = (l23[l23.type == "expense"].debit - l23[l23.type == "expense"].credit).groupby(l23.year).sum()
    assert np.allclose(income["Revenue"], revenue) and np.allclose(income["Net income"], revenue - expenses)
    cash = ledger[ledger.account == 1000]
    assert year_end.cash[2025] == pytest.approx((cash.debit - cash.credit).sum())


def test_indirect_cash_flow_equals_direct_cash_flow():
    assert np.allclose(cash_flow["Cash from operations"], direct.operations.loc[2023:], atol=0.01)
    assert np.allclose(cash_flow["Capital expenditure"], direct.investing.loc[2023:], atol=0.01)
    assert np.allclose(
        cash_flow["Borrowing less repayment"] + cash_flow["Dividends"], direct.financing.loc[2023:], atol=0.01
    )
    assert np.allclose(cash_flow["Change in cash"], year_end.cash.diff().loc[2023:], atol=0.01)


def test_receivables_in_the_ledger_are_the_unpaid_invoices():
    assert year_end.receivables[2025] == pytest.approx(invoices[invoices.paid_date.isna()].amount.sum(), abs=0.01)
    assert year_end.receivables[2024] == pytest.approx(unpaid_2024.amount.sum(), abs=0.01)
    assert year_end.deferred_revenue[2025] == pytest.approx(
        sum(a * max(0, 12 - ((2026 - d.year) * 12 + 1 - d.month)) / 12 for d, a in zip(contracts.date, contracts.amount)),
        rel=1e-6,
    )


def test_countback_on_cases_worked_by_hand():
    sales = pd.Series([300.0, 310.0, 620.0], index=pd.period_range("2025-10", periods=3, freq="M"))
    assert countback_days(310.0, sales) == pytest.approx(15.5)  # half of December
    assert countback_days(620.0 + 155.0, sales) == pytest.approx(31 + 15)  # all of December and half of November
    assert np.isnan(countback_days(5000.0, sales))


def test_monthly_series_add_up_to_the_annual_statements():
    m = monthly.loc["2023":]
    assert np.allclose(m.net_income.groupby(m.index.year).sum(), income["Net income"]) and np.allclose(
        m.cash_from_operations.groupby(m.index.year).sum(), cash_flow["Cash from operations"]
    )


def test_projection_continues_the_books_and_responds_to_the_levers():
    flat = project(NATIONAL_NOW)
    assert (
        abs(flat.receivables.iloc[0] / bs.receivables.iloc[-1] - 1) < 0.15
        and abs(flat.stock.iloc[0] / bs.inventory.iloc[-1] - 1) < 0.15
    )
    assert (project(PLAN, 60).cash > project(PLAN, 75).cash).all()
    leaner = project(
        PLAN, 75, 65
    ).cash  # buying less shrinks payables first, so the first month is worse and the year is better
    assert (
        leaner.iloc[-1] > project().cash.iloc[-1]
        and leaner.min() > project().cash.min()
        and leaner.iloc[0] < project().cash.iloc[0]
    )
    assert project(PLAN, 60).receivables.iloc[-1] - project(PLAN, 75).receivables.iloc[-1] == pytest.approx(-15 / 30 * PLAN)
    assert (
        project(3.0e6)["net income"].sum() > project(1.0e6)["net income"].sum()
        and project(3.0e6).cash.min() < project(1.0e6).cash.min()
    )
    assert project(dividends=False).cash.iloc[-1] - project().cash.iloc[-1] == pytest.approx(0.6e6)


def test_cube_reproduces_the_invoice_register():
    i23 = invoices[invoices.date >= "2023-01-01"]
    assert cube.revenue.sum() == pytest.approx(i23.amount.sum()) and cube.unpaid.sum() == pytest.approx(
        year_end.receivables[2025], abs=0.01
    )
    assert cube.value_days.sum() / cube.paid_value.sum() == pytest.approx(
        np.average(
            (paid[paid.date >= "2023-01-01"].paid_date - paid[paid.date >= "2023-01-01"].date).dt.days,
            weights=paid[paid.date >= "2023-01-01"].amount,
        )
    )


# The tests below pin the claims made in the text.


def test_claim_profit_up_and_cash_down_and_stock_is_the_larger_part():
    assert income.loc[2025, "Net income"] / income.loc[2024, "Net income"] > 1.3
    assert (
        cash_flow.loc[2025, "Cash from operations"] < 0 < cash_flow.loc[2024, "Cash from operations"]
        and year_end.cash[2025] < year_end.cash[2024]
    )
    assert cash_flow.loc[2025, "Growth in inventory"] < cash_flow.loc[2025, "Growth in receivables"] < -1.5e6
    assert cash_flow.loc[2024, "Free cash flow"] < 0 < cash_flow.loc[2024, "Cash from operations"]


def test_claim_the_textbook_formula_reads_low_in_ordinary_years_and_overstates_the_rise():
    gap = dso.countback - dso["textbook formula"]
    assert 2 < gap[2023] < 4.5 and 2 < gap[2024] < 4.5 and abs(gap[2025]) < 1
    assert dso["textbook formula"][2025] - dso["textbook formula"][2024] > dso.countback[2025] - dso.countback[2024] + 2


def test_claim_nobody_pays_later_and_the_rise_is_terms():
    independents = by_segment.loc["Independent restaurants", "days to pay"]
    assert (
        independents.max() - independents.min() < 0.5
        and (by_segment.loc["Independent restaurants", "days after due date"] < 0).all()
    )
    assert ar.loc["National chains", "share of the growth"] > 0.85
    change = split.loc["change"]
    assert change["terms agreed"] > 0.75 * change["days to pay"] and 0 < change["days after due date"] < 3
    assert 4 < by_segment.loc[("National chains", 2025), "days after due date"] < 10


def test_claim_the_national_accounts_earn_far_more_than_the_cost_of_capital():
    national = seg.loc["National chains"]
    assert national["gross margin"] < seg["gross margin"].iloc[:2].min() - 0.03
    assert national["return on capital used"] > 3 * RATE and national["profit after capital charge"] > 0


def test_claim_the_plan_fits_with_little_to_spare_and_stock_is_the_largest_lever():
    low = summary["lowest cash"]
    assert (
        MIN_CASH < low["The sales plan as written"] < MIN_CASH + 0.5e6
        and PLAN < limits.iloc[0] < 1.15 * PLAN
        and 2 <= slack_days <= 10
    )
    gain = low - low["The sales plan as written"]
    assert (
        gain["Plan, stock target back to 65 days"]
        > gain["Plan, national terms at 60 days"]
        > gain["Plan, no dividends"]
        > 0
    )
    assert summary.loc["The sales plan as written", "net income 2026"] > 1.8 * income.loc[2025, "Net income"]


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **Simulated books.** No bad debts, no credit notes, no stock write-offs, no foreign currency and tax paid in
#   the month it arises. Each would add accounts and none would change the method.
# - **The split of stock between customers is an assumption.** All stock above the old 55-day target is charged to
#   the national accounts. The ledger does not say whose stock it is; a warehouse system would.
# - **Whether 80 days of stock is needed is not a question the books can answer.** It needs fill rates and lead
#   times. The notebook prices the decision and leaves its merits to operations.
# - **The projection is a single path.** It uses steady-state formulas (receivables are days times daily sales)
#   and has no uncertainty around the sales plan. The five days of slack are a sensitivity, not a probability.
# - **Countback assumes the newest sales are the unpaid ones.** With customers on very different terms that is
#   only roughly true, which is why the invoice-level figures are the reference.
# - **Lateness is measured on invoices old enough to have been paid.** Invoices of the last four months of 2025
#   are left out of that measure so that quick payers do not flatter it; the national accounts ramp up exactly
#   then, so their lateness rests on eight months of history.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
results = {
    "entries": int(ledger.entry_id.nunique()),
    "invoices": int(len(invoices)),
    "customers": int(invoices.customer.nunique()),
    "contracts": int(len(contracts)),
    "rate": RATE,
    "min_cash": MIN_CASH,
    "plan": PLAN,
    "national_now": NATIONAL_NOW,
    "income": records(income[IS_ROWS], "year"),
    "balance": records(year_end[BS_ROWS], "year"),
    "cash_flow": records(cash_flow, "year"),
    "gross_margin": {int(y): float(income.loc[y, "Gross profit"] / income.loc[y, "Revenue"]) for y in income.index},
    "ttm": {
        "month": [str(m.date())[:7] for m in ttm.index],
        "net_income": ttm.net_income.tolist(),
        "cash_from_operations": ttm.cash_from_operations.tolist(),
    },
    "month_end": {
        "month": [str(m.date())[:7] for m in bs.loc["2023":].index],
        "cash": bs.loc["2023":].cash.tolist(),
        "receivables": bs.loc["2023":].receivables.tolist(),
        "inventory": bs.loc["2023":].inventory.tolist(),
    },
    "dso": records(dso, "year"),
    "by_segment": by_segment.reset_index().to_dict("records"),
    "receivables": records(ar, "segment"),
    "split": records(split, "year"),
    "segments": records(seg, "segment"),
    "run_rate": {"profit": float(run_rate), "return": float(run_rate / seg.loc["National chains", "capital used"])},
    "projection": records(plan, "month"),
    "paths": {name: paths[name].tolist() for name in paths},
    "summary": records(summary, "option"),
    "growth": records(growth, "december"),
    "limits": {k: (None if np.isinf(v) else v) for k, v in limits.items()},
    "slack_days": slack_days,
    "past_due": float(open_items[open_items.overdue > 0].amount.sum()),
    "cube": {c: cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da03_financials.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | duckdb {version('duckdb')} | ran in {time.time() - T0:.0f} s"
)
