"""Deterministic generation of the Northfield University warehouse extract.

The generator simulates a coherent institution rather than drawing independent
columns: a student's prior attainment drives a latent academic liability, which
in turn drives assessment scores, attendance, LMS engagement, advising contact,
helpdesk tickets, financial holds and the end-of-term outcome. That structure is
what makes the downstream model meaningful instead of a random-number exercise.

All randomness flows from a single seed, so the extract is byte-for-byte
reproducible. ``defects.py`` then injects the operational mess a real warehouse
accumulates (duplicates, missing values, format drift, orphan keys).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from . import reference as ref
from .defects import inject_defects

ASSESSMENT_SCHEDULE = [
    # type, week, weight, max_score, difficulty_offset
    ("Quiz", 3, 0.15, 20.0, 2.0),
    ("Assignment", 5, 0.25, 100.0, 3.0),
    ("Midterm", 7, 0.25, 100.0, -1.5),
    ("Final", 14, 0.35, 100.0, -3.5),
]

COURSE_CREDITS = {100: 20, 200: 20, 300: 15}
UNDERGRAD_PROGRAM_WEIGHTS = [0.16, 0.13, 0.11, 0.14, 0.09, 0.12, 0.08, 0.06, 0.06, 0.05]


@dataclass
class WarehouseBundle:
    """Container for one generated snapshot of the source warehouse."""

    tables: dict[str, pd.DataFrame]
    outcomes: pd.DataFrame
    defect_log: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def all_tables(self) -> dict[str, pd.DataFrame]:
        return {**self.tables, "term_outcomes": self.outcomes}

    def summary(self) -> dict[str, int]:
        return {name: int(len(df)) for name, df in self.all_tables.items()}


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _sigmoid(value: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-value))


def _clip(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def _weighted_choice(rng: np.random.Generator, options: list[str], weights: list[float]) -> str:
    return str(rng.choice(options, p=np.asarray(weights) / np.sum(weights)))


def _sample(rng: np.random.Generator, options: list[str]) -> str:
    return options[int(rng.integers(0, len(options)))]


def _continuation_probability(prior_gpa: float, last_gpa: float | None) -> float:
    if prior_gpa >= 3.2:
        base = 0.975
    elif prior_gpa >= 2.6:
        base = 0.94
    elif prior_gpa >= 2.0:
        base = 0.87
    else:
        base = 0.76
    if last_gpa is not None:
        base *= 0.98 if last_gpa >= 2.5 else 0.85
    return min(0.99, base)


# ---------------------------------------------------------------------------
# Dimension tables
# ---------------------------------------------------------------------------
def _build_programs() -> pd.DataFrame:
    rows = []
    for program in ref.PROGRAMS:
        core_count = sum(1 for _, _, is_core in program["courses"] if is_core)
        rows.append(
            {
                "program_id": program["program_id"],
                "program_name": program["program_name"],
                "faculty": program["faculty"],
                "level": program["level"],
                "duration_years": program["duration_years"],
                "core_course_count": core_count,
                "entry_difficulty": program["entry_difficulty"],
            }
        )
    return pd.DataFrame(rows)


def _build_courses() -> pd.DataFrame:
    rows = []
    for program in ref.PROGRAMS:
        for index, (title, level, is_core) in enumerate(program["courses"], start=1):
            rows.append(
                {
                    "course_id": f"{program['program_id']}-C{index:02d}",
                    "program_id": program["program_id"],
                    "course_code": f"{program['program_id'][1:]}{level}{index:02d}",
                    "course_title": title,
                    "credits": COURSE_CREDITS[level],
                    "level": level,
                    "is_core": bool(is_core),
                    "term_offered": "Both" if index % 3 else "Fall",
                    "typical_class_size": int(28 + (index * 7) % 55),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Students
# ---------------------------------------------------------------------------
def _build_students(rng: np.random.Generator, config: dict[str, Any]) -> pd.DataFrame:
    n_students = int(config["data"]["n_students"])
    terms = list(config["data"]["terms"])
    snapshot = pd.Timestamp(config["data"]["snapshot_date"])

    # Intake mix: most students start in the first term of the extract.
    raw_weights = np.ones(len(terms))
    if len(terms) >= 4:
        raw_weights = np.array([0.55, 0.10, 0.25, 0.10])
    intake_counts = rng.multinomial(n_students, raw_weights / raw_weights.sum())
    intake_terms = np.repeat(np.array(terms, dtype=object), intake_counts)
    rng.shuffle(intake_terms)

    program_ids = [program["program_id"] for program in ref.PROGRAMS]
    program_weights = np.array(UNDERGRAD_PROGRAM_WEIGHTS[: len(program_ids)], dtype=float)
    program_weights = program_weights / program_weights.sum()

    rows: list[dict[str, Any]] = []
    for index in range(n_students):
        first = _sample(rng, ref.FIRST_NAMES)
        last = _sample(rng, ref.LAST_NAMES)
        entry_term = str(intake_terms[index])
        entry_date = ref.TERM_CALENDAR[entry_term]
        student_id = f"NSU-{entry_date.year}-{index + 1:05d}"

        is_international = bool(rng.random() < 0.22)
        if is_international:
            country, _ = ref.COUNTRIES[1 + int(rng.integers(0, len(ref.COUNTRIES) - 1))]
            entry_mode = "International"
        else:
            country = ref.DOMESTIC_COUNTRY[0]
            entry_mode = _weighted_choice(rng, ["Direct", "Transfer", "Mature"], [0.83, 0.12, 0.05])

        first_generation = bool(rng.random() < (0.24 if is_international else 0.36))
        scholarship = _weighted_choice(rng, ref.SCHOLARSHIPS, ref.SCHOLARSHIP_WEIGHTS)
        accommodation = _weighted_choice(rng, ref.ACCOMMODATION, ref.ACCOMMODATION_WEIGHTS)

        prior_gpa = 3.02
        prior_gpa -= 0.24 * first_generation
        prior_gpa += 0.16 * (scholarship == "Merit")
        prior_gpa += 0.06 * (entry_mode == "Direct")
        prior_gpa -= 0.10 * is_international
        prior_gpa += float(rng.normal(0, 0.40))
        prior_gpa = _clip(prior_gpa, 1.55, 4.0)

        if entry_mode == "Mature":
            age_at_entry = int(rng.integers(25, 46))
        else:
            age_at_entry = int(18 + rng.poisson(0.9))

        birth_date = entry_date - timedelta(days=int(age_at_entry * 365.25 + rng.integers(0, 320)))
        program_id = str(rng.choice(program_ids, p=program_weights))
        faculty = ref.PROGRAM_FACULTY[program_id]
        advisor_id = str(rng.choice(ref.ADVISOR_BY_FACULTY[faculty]))
        city, region = ref.CITIES[int(rng.integers(0, len(ref.CITIES)))]

        email_local = f"{first[0]}.{last}{index + 1:04d}".lower()
        rows.append(
            {
                "student_id": student_id,
                "first_name": first,
                "last_name": last,
                "email": f"{email_local}@students.northfield.ac.uk",
                "phone": f"+44 7{rng.integers(100000000, 999999999)}",
                "birth_date": birth_date,
                "gender": _weighted_choice(rng, ref.GENDERS, ref.GENDER_WEIGHTS),
                "city": city,
                "region": region,
                "country": country,
                "is_international": is_international,
                "program_id": program_id,
                "entry_term": entry_term,
                "entry_mode": entry_mode,
                "first_generation": first_generation,
                "scholarship": scholarship,
                "accommodation": accommodation,
                "has_disability": bool(rng.random() < 0.09),
                "prior_gpa": round(prior_gpa, 2),
                "age_at_entry": age_at_entry,
                "advisor_id": advisor_id,
                "financial_hardship": bool(
                    rng.random() < (0.10 + 0.14 * first_generation + 0.08 * is_international)
                ),
                "record_updated_at": snapshot
                - pd.Timedelta(days=float(rng.uniform(0, 120))),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Student-term plan (the spine of the simulation)
# ---------------------------------------------------------------------------
def _build_plan(
    students: pd.DataFrame,
    courses: pd.DataFrame,
    rng: np.random.Generator,
    config: dict[str, Any],
) -> pd.DataFrame:
    terms = list(config["data"]["terms"])
    courses_per_student = config["data"]["courses_per_student"]
    census_week = int(config["data"]["census_week"])
    snapshot = pd.Timestamp(config["data"]["snapshot_date"])

    courses_by_program_level: dict[tuple[str, int], list[str]] = {}
    for (program_id, level), group in courses.groupby(["program_id", "level"]):
        courses_by_program_level[(program_id, int(level))] = sorted(group["course_id"].tolist())
    course_core = dict(zip(courses["course_id"], courses["is_core"], strict=True))
    course_credits = dict(zip(courses["course_id"], courses["credits"], strict=True))

    rows: list[dict[str, Any]] = []
    for student in students.itertuples(index=False):
        entry_index = ref.TERM_ORDER.index(student.entry_term)
        last_gpa: float | None = None
        last_liability: float | None = None
        study_term = 0

        for term_index in range(entry_index, len(terms)):
            if term_index > entry_index:
                if rng.random() > _continuation_probability(student.prior_gpa, last_gpa):
                    break

            term_name = terms[term_index]
            term_start = pd.Timestamp(ref.TERM_CALENDAR[term_name])
            census_date = term_start + pd.Timedelta(days=7 * census_week - 1)
            level_band = ref.LEVEL_BY_TERM_INDEX.get(study_term, 300)
            n_courses = int(rng.choice(courses_per_student))
            candidates = courses_by_program_level.get((student.program_id, level_band), [])
            if len(candidates) < n_courses:
                for fallback in (100, 200, 300):
                    candidates = list(
                        dict.fromkeys(
                            candidates
                            + courses_by_program_level.get((student.program_id, fallback), [])
                        )
                    )
                    if len(candidates) >= n_courses:
                        break
            chosen = list(rng.choice(candidates, size=min(n_courses, len(candidates)), replace=False))

            difficulty = ref.PROGRAM_DIFFICULTY[student.program_id]
            # Prior-term momentum is derived from the previous term's latent
            # liability (not a fresh random draw), which keeps risk stable over
            # time instead of compounding artificially.
            previous_component = 0.0
            if last_liability is not None:
                implied_gpa = _clip(4.0 * (78.0 - 11.0 * last_liability) / 100.0, 0.5, 4.0)
                last_gpa = implied_gpa
                previous_component = -0.45 * (implied_gpa - 3.0) / 0.45

            liability = (
                0.10
                + 0.10 * (study_term == 0)
                - 1.05 * (student.prior_gpa - 3.0) / 0.45
                + previous_component
                + 0.50 * student.first_generation
                + 0.38 * student.is_international
                + 0.30 * (student.accommodation == "Commuting")
                + 0.55 * student.financial_hardship
                + 0.40 * (student.entry_mode in ("Transfer", "Mature"))
                - 0.30 * (student.scholarship != "None")
                + 0.70 * (difficulty - 0.45)
                + 0.20 * (len(chosen) - 3.5)
                + float(rng.logistic(0, 0.55))
            )

            rows.append(
                {
                    "student_id": student.student_id,
                    "program_id": student.program_id,
                    "term_name": term_name,
                    "term_index": term_index,
                    "study_term": study_term,
                    "term_start": term_start,
                    "census_date": census_date,
                    "census_week": census_week,
                    "n_courses": len(chosen),
                    "courses": chosen,
                    "credits": int(sum(course_credits[c] for c in chosen)),
                    "core_courses": int(sum(bool(course_core[c]) for c in chosen)),
                    "liability": float(liability),
                    "difficulty": difficulty,
                    "prior_gpa": student.prior_gpa,
                    "last_gpa": last_gpa,
                    "first_generation": student.first_generation,
                    "is_international": student.is_international,
                    "entry_mode": student.entry_mode,
                    "scholarship": student.scholarship,
                    "accommodation": student.accommodation,
                    "financial_hardship": student.financial_hardship,
                    "advisor_id": student.advisor_id,
                    "snapshot_date": snapshot,
                }
            )
            study_term += 1
            last_liability = float(liability)

    plan = pd.DataFrame(rows)
    return plan


# ---------------------------------------------------------------------------
# Fact tables
# ---------------------------------------------------------------------------
def _build_enrolments(plan: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    counter = 1
    for row in plan.itertuples(index=False):
        for course_id in row.courses:
            enrolled_at = row.term_start - pd.Timedelta(days=int(rng.integers(7, 45)))
            records.append(
                {
                    "enrolment_id": f"ENR-{counter:06d}",
                    "student_id": row.student_id,
                    "course_id": course_id,
                    "term_name": row.term_name,
                    "term_start_date": row.term_start.date(),
                    "census_date": row.census_date.date(),
                    "enrolled_at": enrolled_at.date(),
                    "credits": 20 if row.study_term < 4 else 15,
                    "is_core": None,  # filled from the course catalogue
                    "status": "Completed",
                    "liability": row.liability,
                }
            )
            counter += 1
    return pd.DataFrame(records)


def _assign_course_attributes(enrolments: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    lookup = courses.set_index("course_id")[["is_core", "credits"]]
    merged = enrolments.drop(columns=["is_core", "credits"]).join(lookup, on="course_id")
    merged["is_core"] = merged["is_core"].astype(bool)
    merged["credits"] = merged["credits"].astype(int)
    return merged


def _build_assessments(enrolments: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n_enrolments = len(enrolments)
    enrol_mean = 78.0 - 11.0 * enrolments["liability"].to_numpy()
    enrol_mean = enrol_mean + rng.normal(0, 4.0, n_enrolments)
    withdraw_prob = np.clip(0.0015 + 0.010 * np.maximum(enrolments["liability"].to_numpy(), 0) ** 1.6, 0, 0.40)
    withdrawn = rng.random(n_enrolments) < withdraw_prob

    records: list[dict[str, Any]] = []
    counter = 1
    term_start = pd.to_datetime(enrolments["term_start_date"]).to_numpy()
    enrolment_ids = enrolments["enrolment_id"].to_numpy()
    liability = enrolments["liability"].to_numpy()

    for position in range(n_enrolments):
        mean_score = float(enrol_mean[position])
        is_withdrawn = bool(withdrawn[position])
        late_probability = 0.18 + 0.05 * max(0.0, float(liability[position]))
        # Finals carry an independent shock: exam conditions, illness and
        # personal circumstances mean early coursework is informative but not
        # deterministic. This keeps the learning problem realistic.
        final_shock = float(rng.normal(0, 8.0))
        for atype, week, weight, max_score, offset in ASSESSMENT_SCHEDULE:
            # A withdrawn student stops submitting around the midterm window.
            if is_withdrawn and atype == "Final":
                continue
            if is_withdrawn and atype == "Midterm" and rng.random() < 0.55:
                continue
            type_offset = offset + (final_shock if atype == "Final" else 0.0)
            pct = _clip(float(rng.normal(mean_score + type_offset, 9.0)), 0.0, 100.0)
            score = round(pct / 100.0 * max_score, 1)
            due = pd.Timestamp(term_start[position]) + pd.Timedelta(days=week * 7 - 3)
            late = int(rng.integers(0, 4)) if rng.random() < late_probability else 0
            records.append(
                {
                    "assessment_id": f"ASM-{counter:07d}",
                    "enrolment_id": enrolment_ids[position],
                    "assessment_type": atype,
                    "week": week,
                    "weight": weight,
                    "score": score,
                    "max_score": max_score,
                    "pct": pct,
                    "submitted_at": due + pd.Timedelta(days=late),
                    "days_late": late,
                }
            )
            counter += 1
    assessments = pd.DataFrame(records)
    return assessments


def _build_attendance(plan: pd.DataFrame, rng: np.random.Generator, term_weeks: int, census_week: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    counter = 1
    for row in plan.itertuples(index=False):
        base = _clip(0.93 - 0.075 * row.liability + float(rng.normal(0, 0.045)), 0.15, 0.99)
        scheduled = int(rng.integers(3, 6))
        for week in range(1, term_weeks + 1):
            penalty = 0.0
            if week > census_week:
                penalty = 0.022 * max(0.0, row.liability) * (week - census_week)
            rate = _clip(base - penalty + float(rng.normal(0, 0.04)), 0.0, 1.0)
            attended = int(rng.binomial(scheduled, rate))
            rows.append(
                {
                    "attendance_id": f"ATT-{counter:07d}",
                    "student_id": row.student_id,
                    "term_name": row.term_name,
                    "week": week,
                    "sessions_scheduled": scheduled,
                    "sessions_attended": attended,
                    "attendance_rate": round(attended / scheduled, 3),
                }
            )
            counter += 1
    return pd.DataFrame(rows)


def _build_lms(plan: pd.DataFrame, rng: np.random.Generator, term_weeks: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    counter = 1
    for row in plan.itertuples(index=False):
        liability = row.liability
        for week in range(1, term_weeks + 1):
            engagement = _clip(0.72 - 0.085 * liability + float(rng.normal(0, 0.05)), 0.03, 0.99)
            active_days = int(rng.binomial(7, engagement))
            video = max(0.0, float(rng.normal(80 - 18 * liability, 22)))
            forum = int(rng.poisson(max(0.05, 1.4 - 0.55 * liability)))
            views = int(rng.poisson(max(0.1, 9 - 2.6 * liability)))
            on_time = int(rng.binomial(2, _clip(0.9 - 0.12 * liability, 0.1, 0.99)))
            late = int(rng.binomial(1, _clip(0.05 + 0.10 * max(0.0, liability), 0.0, 0.9)))
            rows.append(
                {
                    "event_id": f"LMS-{counter:07d}",
                    "student_id": row.student_id,
                    "term_name": row.term_name,
                    "week": week,
                    "active_days": active_days,
                    "video_minutes": round(video, 1),
                    "forum_posts": forum,
                    "resource_views": views,
                    "submissions_on_time": on_time,
                    "submissions_late": late,
                }
            )
            counter += 1
    return pd.DataFrame(rows)


def _build_advising(plan: pd.DataFrame, rng: np.random.Generator, term_weeks: int, census_week: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    counter = 1
    for row in plan.itertuples(index=False):
        expected = 0.30 + 0.55 * max(0.0, row.liability)
        count = int(rng.poisson(max(0.05, expected)))
        count = min(count, 4)
        for _ in range(count):
            # Two thirds of contacts happen before census, the rest after.
            if rng.random() < 0.68:
                week = int(rng.integers(2, census_week + 1))
            else:
                week = int(rng.integers(census_week + 1, term_weeks + 1))
            reason = _weighted_choice(
                rng,
                ref.ADVISING_REASONS,
                [0.34 + 0.15 * max(0.0, row.liability), 0.24, 0.16, 0.16, 0.10],
            )
            notes = _sample(rng, ref.ADVISING_NOTES[reason])
            if row.liability > 1.0 and rng.random() < 0.7:
                notes = f"{notes} {_sample(rng, ref.ADVISING_AT_RISK_SUFFIXES)}"
            session_date = row.term_start + pd.Timedelta(days=(week - 1) * 7 + int(rng.integers(0, 5)))
            rows.append(
                {
                    "session_id": f"SES-{counter:06d}",
                    "student_id": row.student_id,
                    "term_name": row.term_name,
                    "session_date": session_date.date(),
                    "advisor_id": row.advisor_id,
                    "reason": reason,
                    "duration_min": int(rng.choice([15, 20, 30, 30, 45])),
                    "mode": _weighted_choice(rng, ref.ADVISING_MODES, [0.55, 0.30, 0.15]),
                    "notes": notes,
                }
            )
            counter += 1
    return pd.DataFrame(rows)


def _build_tickets(plan: pd.DataFrame, rng: np.random.Generator, term_weeks: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    counter = 1
    for row in plan.itertuples(index=False):
        expected = 0.35 + 0.55 * max(0.0, row.liability)
        count = int(rng.poisson(max(0.02, expected)))
        count = min(count, 3)
        for _ in range(count):
            category = _weighted_choice(
                rng, ref.TICKET_CATEGORIES, [0.26, 0.24, 0.14, 0.20 + 0.10 * max(0.0, row.liability), 0.16]
            )
            comment = _sample(rng, ref.TICKET_COMMENTS[category])
            if row.liability > 1.1 and rng.random() < 0.45:
                comment = f"{comment} {_sample(rng, ref.TICKET_AT_RISK_COMMENTS)}"
            week = int(rng.integers(1, term_weeks + 1))
            created = row.term_start + pd.Timedelta(days=(week - 1) * 7 + int(rng.integers(0, 6)))
            resolution = round(max(1.0, float(rng.gamma(2.0, 18.0))), 1)
            satisfaction = int(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.08, 0.18, 0.38, 0.31]))
            if row.liability > 1.2 and rng.random() < 0.35:
                satisfaction = max(1, satisfaction - 1)
            rows.append(
                {
                    "ticket_id": f"TKT-{counter:06d}",
                    "student_id": row.student_id,
                    "term_name": row.term_name,
                    "created_at": created,
                    "category": category,
                    "priority": _weighted_choice(rng, ref.TICKET_PRIORITIES, [0.34, 0.40, 0.20, 0.06]),
                    "status": _weighted_choice(rng, ref.TICKET_STATUS, [0.10, 0.12, 0.48, 0.30]),
                    "resolution_hours": resolution,
                    "satisfaction": satisfaction,
                    "comment": comment,
                }
            )
            counter += 1
    return pd.DataFrame(rows)


def _build_finance(plan: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    counter = 1
    for row in plan.itertuples(index=False):
        tuition = 4200.0
        scholarship = {"None": 0.0, "Merit": 1200.0, "Need-based": 2000.0, "Sports": 900.0}[row.scholarship]
        payable = tuition - scholarship
        hardship = bool(row.financial_hardship)
        payment_plan = bool(hardship and rng.random() < 0.55)
        if hardship and rng.random() < 0.45:
            paid_ratio = float(rng.uniform(0.45, 0.95))
        else:
            paid_ratio = 1.0 if rng.random() > 0.06 else float(rng.uniform(0.7, 0.99))
        amount_paid = round(payable * paid_ratio, 2)
        balance = payable - amount_paid
        hold = bool(balance > 0 and rng.random() < 0.65)
        days_late = 0 if balance <= 0 else int(rng.integers(1, 60))
        rows.append(
            {
                "finance_id": f"FIN-{counter:06d}",
                "student_id": row.student_id,
                "term_name": row.term_name,
                "tuition_due": tuition,
                "scholarship_amount": scholarship,
                "amount_paid": amount_paid,
                "payment_plan": payment_plan,
                "hold_flag": hold,
                "days_late_payment": days_late,
            }
        )
        counter += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------
def _build_outcomes(
    enrolments: pd.DataFrame,
    assessments: pd.DataFrame,
    plan: pd.DataFrame,
) -> pd.DataFrame:
    scored = assessments.dropna(subset=["score"]).copy()
    scored["weighted"] = scored["weight"] * scored["pct"]
    grouped = (
        scored.groupby("enrolment_id", as_index=False)
        .agg(weight_present=("weight", "sum"), weighted_pct=("weighted", "sum"))
        .assign(weighted_pct=lambda frame: frame["weighted_pct"] / frame["weight_present"])
    )
    enrolment_outcomes = enrolments[["enrolment_id", "student_id", "term_name", "credits", "status"]].merge(
        grouped, on="enrolment_id", how="left"
    )
    enrolment_outcomes["weighted_pct"] = enrolment_outcomes["weighted_pct"].fillna(0.0)
    enrolment_outcomes["credits_if_pass"] = np.where(
        enrolment_outcomes["weighted_pct"] >= 50.0, enrolment_outcomes["credits"], 0
    )
    enrolment_outcomes["withdrawn_flag"] = (enrolment_outcomes["status"] == "Withdrawn").astype(int)

    per_term = (
        enrolment_outcomes.groupby(["student_id", "term_name"], as_index=False)
        .agg(
            credits_earned=("credits_if_pass", "sum"),
            courses_enrolled=("enrolment_id", "count"),
            courses_withdrawn=("withdrawn_flag", "sum"),
            mean_pct=("weighted_pct", "mean"),
        )
        .assign(credits_earned=lambda frame: frame["credits_earned"].astype(int))
    )
    per_term["term_gpa"] = (per_term["mean_pct"] / 100.0 * 4.0).clip(0, 4).round(2)
    per_term["at_risk"] = ((per_term["term_gpa"] < 2.0) | (per_term["courses_withdrawn"] > 0)).astype(int)

    outcomes = per_term.merge(
        plan[["student_id", "term_name", "term_index", "study_term"]],
        on=["student_id", "term_name"],
        how="left",
    )
    outcomes["outcome_id"] = [f"OUT-{index + 1:06d}" for index in range(len(outcomes))]
    outcomes["label_reason"] = np.select(
        [
            (outcomes["term_gpa"] < 2.0) & (outcomes["courses_withdrawn"] > 0),
            outcomes["term_gpa"] < 2.0,
            outcomes["courses_withdrawn"] > 0,
        ],
        ["low_gpa_and_withdrawal", "low_gpa", "withdrawal"],
        default="on_track",
    )
    outcomes["risk_band"] = pd.cut(
        outcomes["term_gpa"],
        bins=[-0.01, 1.6, 2.0, 2.8, 4.01],
        labels=["Critical", "High", "Moderate", "Healthy"],
    ).astype(str)
    return outcomes[
        [
            "outcome_id",
            "student_id",
            "term_name",
            "term_gpa",
            "credits_earned",
            "courses_enrolled",
            "courses_withdrawn",
            "at_risk",
            "label_reason",
            "risk_band",
        ]
    ].sort_values(["student_id", "term_name"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_warehouse(
    config: dict[str, Any],
    *,
    apply_defects: bool = True,
) -> WarehouseBundle:
    """Generate one coherent snapshot of the warehouse extract."""
    seed = int(config["project"]["seed"])
    rng = np.random.default_rng(seed)
    term_weeks = int(config["data"]["term_weeks"])
    census_week = int(config["data"]["census_week"])

    programs = _build_programs()
    courses = _build_courses()
    students = _build_students(rng, config)
    plan = _build_plan(students, courses, rng, config)

    enrolments = _build_enrolments(plan, rng)
    enrolments = _assign_course_attributes(enrolments, courses)
    assessments = _build_assessments(enrolments, rng)

    # Withdrawal is decided inside assessment generation (a withdrawn student
    # stops submitting); mirror that decision onto the enrolment record.
    final_present = (
        assessments[assessments["assessment_type"] == "Final"]
        .groupby("enrolment_id")
        .size()
        .rename("final_count")
    )
    enrolments = enrolments.merge(final_present, on="enrolment_id", how="left")
    enrolments["final_count"] = enrolments["final_count"].fillna(0)
    enrolments["status"] = np.where(enrolments["final_count"] > 0, "Completed", "Withdrawn")
    enrolments = enrolments.drop(columns=["final_count"])

    attendance = _build_attendance(plan, rng, term_weeks, census_week)
    lms = _build_lms(plan, rng, term_weeks)
    advising = _build_advising(plan, rng, term_weeks, census_week)
    tickets = _build_tickets(plan, rng, term_weeks)
    finance = _build_finance(plan, rng)
    outcomes = _build_outcomes(enrolments, assessments, plan)

    clean_tables = {
        "students": students.drop(columns=["financial_hardship"]),
        "programs": programs,
        "courses": courses,
        "enrolments": enrolments.drop(columns=["liability"]),
        "assessments": assessments.drop(columns=["pct"]),
        "attendance": attendance,
        "lms_events": lms,
        "advising_sessions": advising,
        "support_tickets": tickets,
        "finance": finance,
    }

    metadata = {
        "source": config["source"]["name"],
        "snapshot_date": config["data"]["snapshot_date"],
        "seed": seed,
        "n_students": int(len(students)),
        "terms": list(config["data"]["terms"]),
        "census_week": census_week,
        "term_weeks": term_weeks,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }

    defect_log: list[dict[str, Any]] = []
    if apply_defects:
        clean_tables, defect_log = inject_defects(clean_tables, seed=seed, config=config)
        metadata["defects_injected"] = len(defect_log)
        metadata["defect_rows"] = int(sum(entry["rows_affected"] for entry in defect_log))

    # The label store is never corrupted in this pipeline: it is written by the
    # registrar after grades are ratified, and it is excluded from features.
    return WarehouseBundle(
        tables=clean_tables,
        outcomes=outcomes,
        defect_log=defect_log,
        metadata=metadata,
    )


def write_source_export(
    bundle: WarehouseBundle,
    destination: str,
    *,
    dataset_version: str = "v1",
) -> dict[str, Any]:
    """Write the raw source system export as CSV (what the API will serve)."""
    from pathlib import Path

    from aurora.io import sha256_file, write_json

    out_dir = Path(destination) / dataset_version
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "dataset_version": dataset_version,
        "snapshot_date": bundle.metadata["snapshot_date"],
        "seed": bundle.metadata["seed"],
        "tables": {},
    }
    for name, frame in bundle.all_tables.items():
        path = out_dir / f"{name}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        manifest["tables"][name] = {
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    write_json(manifest, out_dir / "manifest.json")
    write_json(bundle.defect_log, out_dir.parent / "defects.json")
    return manifest


def write_sample(
    bundle: WarehouseBundle,
    destination: str,
    *,
    n_students: int = 300,
) -> dict[str, Any]:
    """Write a small, commit-friendly slice of the extract."""
    from pathlib import Path

    import json

    out_dir = Path(destination)
    out_dir.mkdir(parents=True, exist_ok=True)
    student_ids = bundle.tables["students"]["student_id"].drop_duplicates().head(n_students)
    selected = set(student_ids)

    # Assessments carry ``enrolment_id`` rather than ``student_id``, so resolve
    # the selected students' enrolments first and filter on that key too.
    enrolments = bundle.tables["enrolments"]
    enrolment_ids = set(enrolments.loc[enrolments["student_id"].isin(selected), "enrolment_id"])

    counts: dict[str, int] = {}
    for name, frame in bundle.all_tables.items():
        if "student_id" in frame.columns:
            frame = frame[frame["student_id"].isin(selected)]
        elif "enrolment_id" in frame.columns:
            frame = frame[frame["enrolment_id"].isin(enrolment_ids)]
        frame.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")
        counts[name] = int(len(frame))

    (out_dir / "README.md").write_text(
        "# Sample extract\n\n"
        f"A {n_students}-student slice of the same deterministic warehouse export used by the\n"
        "full pipeline. Column names, dtypes and defect patterns are identical; only the\n"
        "row count differs. Use `python scripts/run_all.py` to regenerate the full extract.\n",
        encoding="utf-8",
    )
    (out_dir / "sample_manifest.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts
