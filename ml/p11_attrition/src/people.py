"""From the HR exports to the tables the project works with: a clean master file, the indicators an HR department
reports, and the table a model learns from (one row per person and prediction date)."""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_MONTHS = 6
SCHEDULED_DAYS = 21.67  # working days in an average month
LEAK_COLUMNS = ["status", "exit_interview_date", "rehire_eligible", "last_login_date"]  # filled in after somebody leaves
SENSITIVE = ["gender", "age", "age_band"]  # kept to audit the model, never given to it
AGE_BANDS = ["Under 30", "30 to 39", "40 to 49", "50 and over"]

# Public references used only to check that the invented company is of this world. They are national figures for the
# United States; a single company is not expected to match them, only to stay near them for reasons one can name.
BENCHMARKS = pd.DataFrame(
    [
        ("Resignations as a share of all separations", "60.6%", "BLS, Job Openings and Labor Turnover, annual 2025", "https://www.bls.gov/news.release/jolts.nr0.htm"),
        ("Resignations per month, share of staff", "about 2.0%", "BLS, Job Openings and Labor Turnover, 2025 and 2026", "https://www.bls.gov/news.release/jolts.t04.htm"),
        ("Median years with the current employer", "4.1 (3.9 in the private sector)", "BLS, Employee Tenure in 2026", "https://www.bls.gov/news.release/tenure.nr0.htm"),
        ("Staff with 12 months or less of tenure", "20.6%", "BLS, Employee Tenure in 2026", "https://www.bls.gov/news.release/tenure.nr0.htm"),
        ("Working time lost to absences, full-time staff", "1.7%", "BLS, Current Population Survey, table 46, 2025", "https://www.bls.gov/cps/cpsaat46.htm"),
        ("Days from opening a vacancy to an accepted offer (median, non-executive)", "39", "SHRM, 2026 recruiting benchmarking", "https://www.shrm.org/topics-tools/research/recruiting-benchmarking"),
        ("Recruiting cost per hire (average)", "nearly $4,700", "SHRM, benchmarking report quoted in 2022", "https://shrm.org/resourcesandtools/hr-topics/talent-acquisition/pages/the-real-costs-of-recruitment.aspx"),
    ],
    columns=["measure", "public figure", "source", "link"],
)


# ------------------------------------------------------------------------------------------------------- cleaning
def leave_type(reason: pd.Series, notice: pd.Series, age: pd.Series) -> pd.Series:
    """One of four ways of leaving from the free-text reason; when the reason is empty, from whether a notice is on file."""
    text = reason.fillna("").str.strip().str.lower()
    kind = np.select(
        [text.str.contains("resign") | text.str.startswith("vol"), text.str.contains("retire"), text.str.contains("layoff|eliminated"), text.ne("")],  # "involuntary" contains "vol"
        ["Resignation", "Retirement", "Layoff", "Dismissal"],
        default="",
    )
    empty = text.eq("") & reason.isna()
    by_notice = np.where(notice.notna(), np.where(age >= 60, "Retirement", "Resignation"), "Dismissal")
    return pd.Series(np.where(empty, by_notice, kind), index=reason.index)


def clean(employees: pd.DataFrame, monthly: pd.DataFrame, export_date: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Repair the master file and the monthly file. Returns both and a table of what was repaired and how."""
    repairs = []
    emp = employees.drop_duplicates().copy()
    repairs.append(("rows exported twice", len(employees) - len(emp), "dropped: the two copies are identical in every column"))
    emp = emp.drop_duplicates("employee_id")
    bad_birth = emp["birth_year"] < 1930
    emp["birth_year"] = emp["birth_year"].where(~bad_birth).astype(float)
    repairs.append(("birth year 1900 (the old system's default)", int(bad_birth.sum()), "set to missing; these people are left out of the audit by age, not out of the model"))
    first_seen = monthly.groupby("employee_id")["month"].min()
    bad_hire = emp["termination_date"].notna() & (emp["hire_date"] > emp["termination_date"])
    seen = emp["employee_id"].map(first_seen)
    recovered = bad_hire & (seen > monthly["month"].min())
    emp.loc[bad_hire, "hire_date"] = pd.NaT
    emp.loc[recovered, "hire_date"] = seen[recovered].dt.to_period("M").dt.start_time
    repairs.append(("hire date after the termination date", int(bad_hire.sum()), f"hire date taken from the first monthly file the person appears in ({int(recovered.sum())}); unknown for the rest"))
    left = emp["termination_date"].notna()
    age_then = emp["termination_date"].dt.year - emp["birth_year"]
    no_reason = left & emp["termination_reason"].isna()
    emp["leave_type"] = np.where(left, leave_type(emp["termination_reason"], emp["resignation_notice_date"], age_then), "")
    labels = emp.loc[left, "termination_reason"].nunique()
    repairs.append((f"{labels} spellings of the reason for leaving", int(left.sum()), "mapped to four types: resignation, dismissal, layoff, retirement"))
    repairs.append(("leavers without a reason", int(no_reason.sum()), "typed from the notice on file: a resignation or a retirement has one, a dismissal does not"))
    lost = emp["commute_km"].isna() & emp["work_mode"].ne("Remote")
    repairs.append(("commute missing for people who come to a site", int(lost.sum()), "left missing here; filled inside the model pipeline, with a flag"))

    mon = monthly.copy()
    typical = mon.groupby("employee_id")["base_salary"].transform("median")
    ratio = mon["base_salary"] / typical
    per_month, extra_zero = ratio < 0.2, ratio > 5
    mon.loc[per_month, "base_salary"] *= 12
    mon.loc[extra_zero, "base_salary"] /= 10
    repairs.append(("salaries typed per month instead of per year", int(per_month.sum()), "multiplied by 12 (found because they are a twelfth of the person's usual salary)"))
    repairs.append(("salaries with a zero too many", int(extra_zero.sum()), "divided by 10 (ten times the person's usual salary)"))
    return emp.reset_index(drop=True), mon, pd.DataFrame(repairs, columns=["flaw", "rows", "what was done"])


# ------------------------------------------------------------------------------------------------- HR indicators
def turnover(emp: pd.DataFrame, mon: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Yearly turnover rate: people who left in the year divided by the average month-end headcount, split by way of leaving."""
    head = mon.assign(year=mon["month"].dt.year)
    left = emp[emp["leave_type"].ne("") & (emp["termination_date"] <= mon["month"].max())].assign(year=lambda f: f["termination_date"].dt.year)
    keys = ["year"] + ([by] if by else [])
    if by:
        head = head.merge(emp[["employee_id", by]], on="employee_id")
    average = head.groupby(keys).size() / head.groupby("year")["month"].nunique().reindex(head.groupby(keys).size().index, level=0).to_numpy()
    counts = left.groupby(keys + ["leave_type"]).size().unstack(fill_value=0).reindex(average.index, fill_value=0)
    out = counts.div(average, axis=0)
    out["Total"] = out.sum(axis=1)
    out.insert(0, "average headcount", average)
    out.insert(1, "leavers", counts.sum(axis=1))
    return out


def monthly_turnover(emp: pd.DataFrame, mon: pd.DataFrame) -> pd.DataFrame:
    """Resignations and all exits per month over the headcount at the end of the month before."""
    head = mon.groupby("month").size()
    month = emp["termination_date"].dt.to_period("M").dt.end_time.dt.normalize()
    left = emp[emp["leave_type"].ne("")].assign(month=month)
    out = pd.DataFrame({"headcount": head})
    out["resignations"] = left[left["leave_type"] == "Resignation"].groupby("month").size().reindex(head.index, fill_value=0)
    out["exits"] = left.groupby("month").size().reindex(head.index, fill_value=0)
    before = out["headcount"].shift(1).fillna(out["headcount"])
    out["resignation rate"], out["exit rate"] = out["resignations"] / before, out["exits"] / before
    out["resignations, 12 months"] = out["resignations"].rolling(12).sum() / out["headcount"].rolling(12).mean()
    return out


def recruiting(requisitions: pd.DataFrame, by: str = "department") -> pd.DataFrame:
    """Time to hire (vacancy opened to offer accepted), time to fill (to the first day) and recruiting cost per hire."""
    hired = requisitions[requisitions["hired_employee_id"].notna()].copy()
    hired["time to hire"] = (hired["offer_accepted"] - hired["opened"]).dt.days
    hired["time to fill"] = (hired["start_date"] - hired["opened"]).dt.days
    hired["cost"] = hired[COST_COLUMNS].sum(axis=1)
    out = hired.groupby(by).agg(hires=("cost", "size"), time_to_hire=("time to hire", "median"), time_to_fill=("time to fill", "median"), cost_per_hire=("cost", "mean"), median_cost=("cost", "median"))
    total = pd.DataFrame({"hires": len(hired), "time_to_hire": hired["time to hire"].median(), "time_to_fill": hired["time to fill"].median(), "cost_per_hire": hired["cost"].mean(), "median_cost": hired["cost"].median()}, index=["Company"])
    return pd.concat([out, total])


COST_COLUMNS = ["advertising", "agency_fee", "referral_bonus", "recruiter_cost", "screening"]


def absenteeism(mon: pd.DataFrame, emp: pd.DataFrame, by: str = "department") -> pd.Series:
    """Unplanned absence days over scheduled days."""
    frame = mon.merge(emp[["employee_id", by]], on="employee_id") if by not in mon else mon
    scheduled = frame["fte"] * SCHEDULED_DAYS
    return frame["absence_days"].groupby(frame[by]).sum() / scheduled.groupby(frame[by]).sum()


def enps(table: pd.DataFrame, by: list[str] | str = "year") -> pd.DataFrame:
    """Employee net promoter score: share answering 9 or 10 minus share answering 0 to 6, in points, over those who answered."""
    g = table.groupby(by)[["invited", "responses", "promoters", "detractors"]].sum()
    g["response rate"] = g["responses"] / g["invited"]
    g["eNPS"] = 100 * (g["promoters"] - g["detractors"]) / g["responses"]
    return g


# -------------------------------------------------------------------------------------------- the learning table
def snapshot_dates(years: list[int]) -> list[pd.Timestamp]:
    return [pd.Timestamp(year=y, month=m, day=1) for y in years for m in (1, 7)]


class History:
    """The monthly file turned into one row per person and one column per month, so that 'the last six months before a
    date' is a slice. Built once and reused for every prediction date."""

    def __init__(self, mon: pd.DataFrame):
        self.months = np.sort(mon["month"].unique())
        self.ids = np.sort(mon["employee_id"].unique())
        row = np.searchsorted(self.ids, mon["employee_id"].to_numpy())
        col = np.searchsorted(self.months, mon["month"].to_numpy())
        shape = (len(self.ids), len(self.months))
        self.present = np.zeros(shape, bool)
        self.present[row, col] = True
        self.values = {}
        for name in ("base_salary", "overtime_hours", "absence_days", "leave_days", "manager_id", "team_id", "fte"):
            grid = np.full(shape, np.nan)
            grid[row, col] = mon[name].to_numpy(float)
            self.values[name] = grid
        level = np.full(shape, np.nan)
        level[row, col] = mon["level"].cat.codes.to_numpy() + 1
        self.values["level"] = level

    def column(self, date: pd.Timestamp) -> int:
        """Index of the last month-end file closed before the date."""
        return int(np.searchsorted(self.months, np.datetime64(date), side="left") - 1)


def learning_table(emp: pd.DataFrame, history: History, world, dates: list[pd.Timestamp]) -> pd.DataFrame:  # noqa: PLR0915
    """One row per person employed on each date who has not already resigned, with what was known the day before
    and whether they handed in their notice in the following six months."""
    static = emp.set_index("employee_id")
    bands = world.bands.set_index(["pay_year", "department", "level", "site"])["market_pay"]
    level_names = list(world.monthly["level"].cat.categories)
    reviews = world.reviews.set_index(["year", "employee_id"])["rating"]
    promos = world.promotions.sort_values("date")
    flags = world.talent.set_index(["review_date", "employee_id"])["flight_risk_flag"]
    survey = world.survey.set_index(["year", "team_id"])
    quits = emp.loc[emp["leave_type"] == "Resignation", ["team_id", "resignation_notice_date"]]
    frames = []
    for date in dates:
        j = history.column(date)
        rows = np.flatnonzero(history.present[:, j])
        ids = history.ids[rows]
        s = static.loc[ids]
        known = s["resignation_notice_date"].notna() & (s["resignation_notice_date"] < date)  # already resigned or announced a retirement
        rows, ids, s = rows[~known.to_numpy()], ids[~known.to_numpy()], s[~known.to_numpy()]
        end = date + pd.DateOffset(months=HORIZON_MONTHS)
        f = pd.DataFrame({"date": date, "employee_id": ids})
        f["leaves"] = ((s["leave_type"] == "Resignation") & (s["resignation_notice_date"] >= date) & (s["resignation_notice_date"] < end)).to_numpy()
        f["other_exit"] = (s["leave_type"].isin(["Dismissal", "Layoff", "Retirement"]) & (s["termination_date"] < end)).to_numpy()
        for name in ("department", "site", "work_mode", "hire_source"):
            f[name] = s[name].to_numpy()
        f["part_time"] = (history.values["fte"][rows, j] < 1).astype(int)
        level = history.values["level"][rows, j].astype(int)
        f["level"] = level
        f["tenure_months"] = ((date - s["hire_date"]).dt.days / 30.44).to_numpy()
        pay_year = date.year if date.month >= 4 else date.year - 1
        market = bands.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), pay_year), f["department"], np.array(level_names)[level - 1], f["site"]])).to_numpy()
        salary = history.values["base_salary"][rows, j]
        f["salary"] = salary
        f["pay_position"] = salary / market
        april = history.column(pd.Timestamp(year=pay_year, month=5, day=1))  # the file closed at the end of April, after the merit round
        f["last_raise"] = history.values["base_salary"][rows, april] / history.values["base_salary"][rows, april - 1] - 1 if april >= 1 else np.nan
        last = promos[promos["date"] < date].groupby("employee_id")["date"].agg(["max", "size"])
        since = pd.Series(ids).map(last["max"])
        f["months_since_promotion"] = np.where(since.notna(), (date - since).dt.days / 30.44, f["tenure_months"])
        f["promotions"] = pd.Series(ids).map(last["size"]).fillna(0).to_numpy()
        review_year = date.year if date.month >= 4 else date.year - 1
        f["rating"] = reviews.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), review_year), ids])).to_numpy()
        window = slice(max(j - 5, 0), j + 1)
        seen = history.present[rows, window].sum(1)
        absent = np.nan_to_num(history.values["absence_days"][rows, window])
        f["absence_per_month"] = absent.sum(1) / seen
        recent, earlier = absent[:, -3:].sum(1) / 3, absent[:, :-3].sum(1) / np.maximum(seen - 3, 1)
        f["absence_change"] = np.where(seen >= 6, recent - earlier, 0.0)
        last3 = history.present[rows, j - 2 : j + 1]
        f["leave_per_month"] = np.nan_to_num(history.values["leave_days"][rows, j - 2 : j + 1]).sum(1) / np.maximum(last3.sum(1), 1)
        hours = history.values["overtime_hours"][rows, j - 2 : j + 1]
        worked = last3 & ~np.isnan(hours)
        f["overtime"] = np.where(worked.any(1), np.nan_to_num(hours).sum(1) / np.maximum(worked.sum(1), 1), np.nan)
        f["commute_km"] = s["commute_km"].to_numpy()
        boss = history.values["manager_id"][rows, : j + 1]
        now = boss[:, -1]
        same = (boss == now[:, None]) | (np.isnan(boss) & np.isnan(now)[:, None])
        f["months_with_manager"] = np.minimum(np.where(same.all(1), j + 1, np.argmin(same[:, ::-1], axis=1)), 12).astype(float)
        f["no_manager"] = np.isnan(now).astype(int)
        team = history.values["team_id"][rows, j].astype(int)
        f["team_id"] = team
        size = pd.Series(team).map(pd.Series(team).value_counts()).to_numpy()
        f["team_size"] = size
        recent_quits = quits[(quits["resignation_notice_date"] < date) & (quits["resignation_notice_date"] >= date - pd.DateOffset(months=12))].groupby("team_id").size()
        f["team_resignations"] = pd.Series(team).map(recent_quits).fillna(0).to_numpy() / size
        survey_year = date.year - 1  # the survey closes in October
        team_survey = survey.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), survey_year), team]))
        f["team_engagement"] = team_survey["engagement"].to_numpy()
        f["team_response_rate"] = (team_survey["responses"] / team_survey["invited"]).to_numpy()
        f["manager_flag"] = flags.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), date - pd.Timedelta(days=1)), ids])).fillna(False).to_numpy().astype(int)
        f["gender"] = s["gender"].to_numpy()
        f["age"] = date.year - s["birth_year"].to_numpy()
        frames.append(f)
    table = pd.concat(frames, ignore_index=True)
    table["age_band"] = pd.cut(table["age"], [0, 29, 39, 49, 120], labels=AGE_BANDS)
    return table


NUMERIC = ["tenure_months", "level", "pay_position", "last_raise", "months_since_promotion", "promotions", "rating", "absence_per_month", "absence_change", "leave_per_month", "overtime", "commute_km",
           "months_with_manager", "no_manager", "team_size", "team_resignations", "team_engagement", "team_response_rate", "part_time"]  # fmt: skip
CATEGORICAL = ["department", "site", "work_mode", "hire_source"]
