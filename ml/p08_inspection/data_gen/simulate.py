"""A year at an invented plant that stamps and brushes metal cover plates, with the truth kept apart.

Three lines run two shifts, six days a week. Every plate gets a row: when it was made, on which line and shift,
in which lot, how thick it came out, and whether the inspector at the end of the line rejected it. What the
plant does not know is kept in `truth`: which plates really carry a defect, of what kind, where and how visible.

Planted on purpose, so that the notebook can be checked against something known:
- a worn roller on line B from 17 August 2026 scratches plates along the direction of travel, always at the same place;
- a new alloy from 12 October 2026 brings a defect nobody has a name for yet (pitting);
- the lamp over line C ages from May, so its pictures get darker month after month;
- line B runs thick (off-centre), line C varies too much, and thin plates crack more often;
- some coils are bad: their lots carry many more stains;
- the inspector misses faint defects, more at night and late in the shift, and rejects some sound plates;
- two new finishes are introduced on line A on 5 October 2026, each with few labelled pictures: satin (a finer brushing) and
  blasted (matt, no brushing at all).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import render

SEED = 20280214
START, END = pd.Timestamp("2026-01-05"), pd.Timestamp("2026-12-27")
LINES, SHIFTS = ("A", "B", "C"), ("day", "night")
PLANNED_MIN, IDEAL_CYCLE_MIN, LOT_SIZE = 450, 3.0, 400
LEARN_END, EXAM_START = pd.Timestamp("2026-06-28"), pd.Timestamp("2026-09-28")  # learn until June, choose in summer, examine in autumn
EVENTS = {
    "roller": {"line": "B", "start": pd.Timestamp("2026-08-17"), "rate": 0.055},
    "alloy": {"start": pd.Timestamp("2026-10-12"), "rate": 0.011},
    "lamp": {"line": "C", "start": pd.Timestamp("2026-05-04"), "final": 0.84},
    "finish": {"line": "A", "start": pd.Timestamp("2026-10-05"), "share": {"satin": 0.22, "blasted": 0.22}},
}
SPEC = {"thickness_low": 1.90, "thickness_high": 2.10, "thickness_target": 2.00, "outgoing_defect_rate": 0.01, "rework_max_area": {"scratch": 50, "stain": 150}}
COST = {"scrap": 9.0, "rework": 2.5, "escape": 120.0, "escape_crack": 450.0, "inspector_per_plate": 0.35, "camera_once": 52_000.0, "camera_per_year": 9_000.0}
PROCESS = {"A": (2.000, 0.022), "B": (2.035, 0.024), "C": (1.995, 0.036)}  # mean and spread of thickness, mm
RATES = {"scratch": 0.019, "stain": 0.012, "crack": 0.0010, "night_scratch": 1.15, "bad_coil_share": 0.05, "bad_coil_factor": 7.0, "crack_per_mm": 0.045}
INSPECTOR = {"half_seen": 0.40, "slope": 2.2, "night": 0.93, "fatigue": 0.10, "unbriefed_pit": 0.5, "false_reject_day": 0.012, "false_reject_night": 0.017}
LAB = {"half_seen_library": 0.20, "half_seen_audit": 0.14, "slope": 3.0, "sound_called_stain": 0.004}
SETS = {"library": 6000, "library_rejects": 2600, "duplicates": 90, "choose": 4000, "exam": 6000, "new_learn": 300, "new_exam": 1500}


@dataclass
class World:
    """What the plant has on file (tables) and what only the simulator knows (truth)."""

    shifts: pd.DataFrame
    plates: pd.DataFrame
    lots: pd.DataFrame
    frames: pd.DataFrame
    claims: pd.DataFrame
    truth: dict = field(repr=False)

    def pictures(self, frames: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[list[dict]]]:
        """Render the pictures of these frames: images (n, 64, 64) uint8, true masks, and the true boxes of each."""
        t = self.truth
        strength, light, blur, finish = t["strength"], t["light"], t["blur"], self.plates["finish"].to_numpy()
        imgs, masks, boxes = np.empty((len(frames), render.SIZE, render.SIZE), np.uint8), np.empty((len(frames), render.SIZE, render.SIZE), np.uint8), []
        for i, (pid, take) in enumerate(zip(frames["plate_id"].to_numpy(), frames["take"].to_numpy())):
            img, mask, bx = render.plate(pid, SEED, finish[pid], strength[pid], light[pid], blur[pid], t["defects"].get(int(pid), ()))
            if take:  # the camera fired twice: same plate, fresh sensor noise
                img = np.clip(img.astype(np.float32) + np.random.default_rng([SEED, 5, int(pid)]).normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
            imgs[i], masks[i] = img, mask
            boxes.append(bx)
        return imgs, masks, boxes

    def label_pictures(self, lots: pd.DataFrame) -> list[np.ndarray]:
        return [render.label(text, SEED, key, wear) for text, key, wear in zip(lots["label"], lots.index, lots["print_wear"])]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate(seed: int = SEED) -> World:
    """Play the year. The same seed always gives the same plant."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END, freq="D")
    days = days[days.dayofweek < 6]
    # ---------------------------------------------------------------------------------------------- the shifts
    rows = [(d, line, shift) for d in days for line in LINES for shift in SHIFTS]
    shifts = pd.DataFrame(rows, columns=["date", "line", "shift"])
    n = len(shifts)
    stop_scale = shifts["line"].map({"A": 14.0, "B": 18.0, "C": 26.0}).to_numpy() * np.where(shifts["shift"] == "night", 1.15, 1.0)
    downtime = rng.gamma(1.6, stop_scale) + np.where(rng.random(n) < 0.03, rng.uniform(90, 200, n), 0)
    run = np.clip(PLANNED_MIN - downtime, 120, PLANNED_MIN)
    speed = np.clip(rng.normal(shifts["line"].map({"A": 0.96, "B": 0.94, "C": 0.90}).to_numpy(), shifts["line"].map({"A": 0.02, "B": 0.025, "C": 0.035}).to_numpy()), 0.6, 1.0)
    produced = np.floor(run * speed / IDEAL_CYCLE_MIN).astype(int)
    shifts = shifts.assign(planned_min=PLANNED_MIN, run_min=run.round(1), produced=produced)
    # ---------------------------------------------------------------------------------------------- the plates
    which = np.repeat(np.arange(n), produced)
    position = np.concatenate([np.arange(k) for k in produced])
    fraction = position / np.maximum(produced[which] - 1, 1)
    date = shifts["date"].to_numpy()[which]
    line, shift = shifts["line"].to_numpy()[which], shifts["shift"].to_numpy()[which]
    time = date + pd.to_timedelta(np.where(shift == "day", 6, 18) * 60 + fraction * run[which], unit="m")
    order = np.argsort(time, kind="stable")
    which, fraction, date, line, shift, time = which[order], fraction[order], date[order], line[order], shift[order], np.asarray(time)[order]
    m = len(which)
    plates = pd.DataFrame({"plate_id": np.arange(m), "time": time, "date": date, "line": line, "shift": shift})
    plates["week"] = plates["date"].dt.to_period("W-SUN").dt.start_time
    serial = plates.groupby("line").cumcount() // LOT_SIZE
    plates["lot"] = plates["line"] + "-" + serial.astype(str).str.zfill(4)
    # ------------------------------------------------------------------------------------------------ the lots
    lots = plates.groupby("lot", sort=False).agg(line=("line", "first"), first_date=("date", "min"), plates=("plate_id", "size")).reset_index()
    lots["serial"] = lots["lot"].str[2:].astype(int)
    lots["label"] = [render.label_text(ln, d, s) for ln, d, s in zip(lots["line"], lots["first_date"], lots["serial"])]
    lots["print_wear"] = np.where(lots["line"] == "C", rng.uniform(0.8, 1.9, len(lots)), rng.uniform(0.5, 1.4, len(lots))).round(3)
    bad_coil = rng.random(len(lots)) < RATES["bad_coil_share"]
    lot_strength, lot_shift = rng.uniform(0.045, 0.08, len(lots)), rng.normal(0, 0.006, len(lots))
    after_finish = (lots["line"] == EVENTS["finish"]["line"]) & (lots["first_date"] >= EVENTS["finish"]["start"])
    draw = rng.random(len(lots))
    share = EVENTS["finish"]["share"]
    lots["finish"] = np.where(after_finish & (draw < share["satin"]), "satin", np.where(after_finish & (draw < share["satin"] + share["blasted"]), "blasted", "brushed"))
    at = lots.set_index("lot")
    lot_of = plates["lot"].to_numpy()
    plates["finish"] = at["finish"].reindex(lot_of).to_numpy()
    mean, spread = np.array([PROCESS[c][0] for c in line]), np.array([PROCESS[c][1] for c in line])
    plates["thickness"] = (rng.normal(mean, spread) + pd.Series(lot_shift, index=lots["lot"]).reindex(lot_of).to_numpy()).round(3)
    # --------------------------------------------------------------------------------- what really happened to it
    night = shift == "night"
    day_number = (plates["date"] - START).dt.days.to_numpy()
    p_scratch = RATES["scratch"] * np.where(night, RATES["night_scratch"], 1.0)
    p_roller = np.where((line == EVENTS["roller"]["line"]) & (plates["date"] >= EVENTS["roller"]["start"]).to_numpy(), EVENTS["roller"]["rate"], 0.0)
    p_stain = RATES["stain"] * np.where(pd.Series(bad_coil, index=lots["lot"]).reindex(lot_of).to_numpy(), RATES["bad_coil_factor"], 1.0)
    p_crack = RATES["crack"] * np.exp((SPEC["thickness_target"] - plates["thickness"].to_numpy()) / RATES["crack_per_mm"])
    p_pit = np.where((plates["date"] >= EVENTS["alloy"]["start"]).to_numpy(), EVENTS["alloy"]["rate"], 0.0)
    flags = {"scratch": rng.random(m) < p_scratch, "roller": rng.random(m) < p_roller, "stain": rng.random(m) < p_stain, "crack": rng.random(m) < p_crack, "pit": rng.random(m) < p_pit}
    defects: dict[int, list[dict]] = {}
    kind, seen, area = np.full(m, "good", dtype=object), np.zeros(m), np.zeros(m)
    for pid in np.flatnonzero(flags["scratch"] | flags["roller"] | flags["stain"] | flags["crack"] | flags["pit"]):
        r = np.random.default_rng([seed, 3, int(pid)])
        found = [render.describe(r, "scratch" if name == "roller" else name, roller=name == "roller") for name in ("scratch", "roller", "stain", "crack", "pit") if flags[name][pid]]
        defects[int(pid)] = found
        kinds = {d["kind"] for d in found}
        kind[pid] = next(k for k in render.SEVERITY if k in kinds)
        seen[pid] = max(render.visibility(d) for d in found)
        area[pid] = sum(d["size"] if d["kind"] in ("stain", "pit") else 1.6 * d["size"] for d in found)
    defective = kind != "good"
    lamp = EVENTS["lamp"]
    ageing = np.clip((plates["date"] - lamp["start"]).dt.days.to_numpy() / (END - lamp["start"]).days, 0, 1)
    light = np.array([{"A": 1.00, "B": 0.97, "C": 1.03}[c] for c in line]) * np.where(line == lamp["line"], 1 - (1 - lamp["final"]) * ageing, 1.0) * rng.normal(1, 0.01, m)
    blur = np.where(rng.random(m) < 0.025, rng.uniform(0.8, 1.4, m), 0.0)
    # -------------------------------------------------------------------------------------- the inspector's eye
    catch = _sigmoid(INSPECTOR["slope"] * (np.log(np.maximum(seen, 1e-6)) - np.log(INSPECTOR["half_seen"])))
    catch = catch * np.where(night, INSPECTOR["night"], 1.0) * (1 - INSPECTOR["fatigue"] * fraction) * np.where(kind == "pit", INSPECTOR["unbriefed_pit"], 1.0)
    caught = defective & (rng.random(m) < catch)
    false_reject = ~defective & (rng.random(m) < np.where(night, INSPECTOR["false_reject_night"], INSPECTOR["false_reject_day"]))
    plates["rejected"] = caught | false_reject
    rejected_by_shift = np.bincount(which, weights=plates["rejected"].to_numpy(), minlength=n).astype(int)
    shifts["rejected"] = rejected_by_shift
    shifts["good"] = shifts["produced"] - shifts["rejected"]
    # -------------------------------------------------------- pictures the quality lab looked at, one by one
    brushed = (plates["finish"] == "brushed").to_numpy()
    learn, exam = (plates["date"] <= LEARN_END).to_numpy(), (plates["date"] >= EXAM_START).to_numpy()
    choose = ~learn & ~exam
    pick = lambda mask, k: np.sort(rng.choice(np.flatnonzero(mask), size=min(k, int(mask.sum())), replace=False))  # noqa: E731
    lib = np.r_[pick(learn & brushed & plates["rejected"].to_numpy(), SETS["library_rejects"]), pick(learn & brushed & ~plates["rejected"].to_numpy(), SETS["library"] - SETS["library_rejects"])]
    new_month = (plates["date"] <= pd.Timestamp("2026-10-31")).to_numpy()
    parts = {"library": np.sort(lib), "choose": pick(choose & brushed, SETS["choose"]), "exam": pick(exam & brushed, SETS["exam"])}
    for finish in EVENTS["finish"]["share"]:  # for each new finish: what the lab examined in October, and a random audit of November and December
        this = (plates["finish"] == finish).to_numpy()
        rejects = pick(this & new_month & plates["rejected"].to_numpy(), 100)
        parts[f"{finish}_learn"] = np.r_[rejects, pick(this & new_month & ~plates["rejected"].to_numpy(), SETS["new_learn"] - len(rejects))]
        parts[f"{finish}_exam"] = pick(this & ~new_month, SETS["new_exam"])
    taken = np.concatenate(list(parts.values()))
    parts["crack_file"] = np.setdiff1d(np.flatnonzero((kind == "crack") & brushed & ~learn), taken)  # a cracked plate always comes back: caught here or returned by the customer
    frames = pd.concat([pd.DataFrame({"plate_id": ids, "set": name, "take": 0}) for name, ids in parts.items()], ignore_index=True)
    twice = frames[frames["set"] == "library"].sample(SETS["duplicates"], random_state=seed).assign(take=1)
    frames = pd.concat([frames, twice], ignore_index=True).sort_values(["set", "plate_id", "take"], kind="stable").reset_index(drop=True)
    pid = frames["plate_id"].to_numpy()
    careful = frames["set"].isin(["choose", "exam", "satin_exam", "blasted_exam", "crack_file"]).to_numpy()
    lab_rng = np.random.default_rng([seed, 11])
    lab_sees = _sigmoid(LAB["slope"] * (np.log(np.maximum(seen[pid], 1e-6)) - np.log(np.where(careful, LAB["half_seen_audit"], LAB["half_seen_library"]))))
    u, v = lab_rng.random(m), lab_rng.random(m)  # one draw per plate, so a plate photographed twice gets one label
    lab_label = np.where(defective[pid] & (u[pid] < lab_sees), kind[pid], "good")
    lab_label = np.where(~defective[pid] & (v[pid] < LAB["sound_called_stain"]), "stain", lab_label)
    lab_label = np.where(frames["set"].to_numpy() == "crack_file", "crack", lab_label)  # these were confirmed under the microscope
    frames["label"] = lab_label
    frames.insert(0, "frame_id", np.arange(len(frames)))
    frames["outlined"] = (frames["label"] != "good") & frames["set"].isin(["library", "choose", "exam", "crack_file"]) & (frames["take"] == 0)  # the lab drew a box and an outline around every defect it named
    frames = frames.merge(plates[["plate_id", "time", "date", "line", "shift", "lot"]], on="plate_id", how="left")
    # ------------------------------------------------------ what the customer finds in what was sent to them
    sent = ~plates["rejected"].to_numpy()
    quarter = plates["date"].dt.to_period("Q").astype(str).to_numpy()
    claims, customer = [], np.random.default_rng([seed, 17])  # the customer's incoming inspection: 1,500 plates drawn at random from each quarter's deliveries
    for q in sorted(set(quarter)):
        sample = customer.choice(np.flatnonzero(sent & (quarter == q) & brushed), size=1500, replace=False)
        claims.append({"quarter": q, "checked": len(sample), "defective": int(defective[sample].sum())})
    truth = {"kind": kind, "defective": defective, "seen": seen, "area": area, "defects": defects, "strength": pd.Series(lot_strength, index=lots["lot"]).reindex(lot_of).to_numpy(),
             "light": light, "blur": blur, "roller": flags["roller"], "bad_coil": pd.Series(bad_coil, index=lots["lot"]), "caught": caught, "false_reject": false_reject, "catch_probability": catch}
    return World(shifts=shifts, plates=plates, lots=lots.drop(columns="serial"), frames=frames, claims=pd.DataFrame(claims), truth=truth)
