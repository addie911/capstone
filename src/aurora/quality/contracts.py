"""Declarative data contract for the Northfield warehouse.

One definition drives three things: the validation checks, the generated data
dictionary, and the feature builder's column selection. Keeping them in sync by
hand is how data platforms rot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DType = str  # "string" | "integer" | "float" | "boolean" | "datetime" | "date" | "category" | "text"


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    dtype: DType
    description: str = ""
    required: bool = True
    max_null_rate: float = 0.0
    unique: bool = False
    primary_key: bool = False
    foreign_key: str | None = None
    allowed: tuple[str, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    pattern: str | None = None
    sensitive: bool = False
    derived: bool = False
    unit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["allowed"] = list(self.allowed) if self.allowed else None
        return data


@dataclass(frozen=True)
class TableSpec:
    name: str
    primary_key: str
    columns: tuple[ColumnSpec, ...]
    description: str = ""
    grain: str = ""
    owner: str = "Registry"
    checks: tuple[str, ...] = field(default_factory=tuple)

    def column(self, name: str) -> ColumnSpec:
        for spec in self.columns:
            if spec.name == name:
                return spec
        raise KeyError(f"{self.name}.{name} is not in the contract")

    @property
    def column_names(self) -> list[str]:
        return [column.name for column in self.columns]

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": self.name,
            "description": self.description,
            "grain": self.grain,
            "owner": self.owner,
            "primary_key": self.primary_key,
            "columns": [column.to_dict() for column in self.columns],
        }


def col(name: str, dtype: DType, description: str = "", **kwargs: Any) -> ColumnSpec:
    return ColumnSpec(name=name, dtype=dtype, description=description, **kwargs)


TERMS = ("2024-Fall", "2025-Spring", "2025-Fall", "2026-Spring")

STUDENTS = TableSpec(
    name="students",
    primary_key="student_id",
    description="One row per enrolled student, refreshed by the SIS sync job.",
    grain="student",
    owner="Student Records Office",
    columns=(
        col("student_id", "string", "Institutional student identifier", unique=True, primary_key=True),
        col("first_name", "string", "Given name as captured at application"),
        col("last_name", "string", "Family name as captured at application"),
        col(
            "email",
            "string",
            "University email address",
            pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        ),
        col("phone", "string", "Mobile contact number", max_null_rate=0.10),
        col("birth_date", "date", "Date of birth", minimum=1940, maximum=2012, unit="year"),
        col("gender", "category", "Self-reported gender", allowed=("Female", "Male", "Non-binary", "Prefer not to say"), sensitive=True),
        col("city", "string", "Term-time city"),
        col("region", "string", "Term-time region"),
        col("country", "string", "Country of domicile"),
        col("is_international", "boolean", "International fee status"),
        col("program_id", "string", "Programme of study", foreign_key="programs.program_id"),
        col("entry_term", "category", "Term of first enrolment", allowed=TERMS),
        col("entry_mode", "category", "Admission route", allowed=("Direct", "Transfer", "Mature", "International")),
        col("first_generation", "boolean", "First in family to attend university", sensitive=True),
        col("scholarship", "category", "Scholarship held", allowed=("None", "Merit", "Need-based", "Sports")),
        col("accommodation", "category", "Term-time accommodation", allowed=("On-campus", "Off-campus", "Commuting")),
        col("has_disability", "boolean", "Declared disability (fairness audit only)", sensitive=True),
        col("prior_gpa", "float", "School-leaving GPA on a 4.0 scale", minimum=0.0, maximum=4.0),
        col("age_at_entry", "integer", "Age at first enrolment", minimum=16, maximum=70),
        col("advisor_id", "string", "Assigned academic advisor"),
        col("record_updated_at", "datetime", "Last SIS update timestamp"),
    ),
)

PROGRAMS = TableSpec(
    name="programs",
    primary_key="program_id",
    description="Programme catalogue with faculty and entry difficulty.",
    grain="programme",
    owner="Academic Registry",
    columns=(
        col("program_id", "string", "Programme identifier", unique=True, primary_key=True),
        col("program_name", "string", "Programme title"),
        col("faculty", "category", "Owning faculty"),
        col("level", "category", "Award level", allowed=("Undergraduate", "Postgraduate")),
        col("duration_years", "integer", "Nominal duration", minimum=1, maximum=6),
        col("core_course_count", "integer", "Number of core courses", minimum=1, maximum=20),
        col("entry_difficulty", "float", "Internal entry difficulty index", minimum=0.0, maximum=1.0),
    ),
)

COURSES = TableSpec(
    name="courses",
    primary_key="course_id",
    description="Course catalogue, including core/elective status.",
    grain="course",
    owner="Academic Registry",
    columns=(
        col("course_id", "string", "Course identifier", unique=True, primary_key=True),
        col("program_id", "string", "Owning programme", foreign_key="programs.program_id"),
        col("course_code", "string", "Human-readable course code"),
        col("course_title", "string", "Course title"),
        col("credits", "integer", "Credit value", minimum=5, maximum=40),
        col("level", "integer", "Academic level", allowed=("100", "200", "300")),
        col("is_core", "boolean", "Core requirement"),
        col("term_offered", "category", "Teaching pattern", allowed=("Fall", "Spring", "Both")),
        col("typical_class_size", "integer", "Typical enrolment", minimum=5, maximum=400),
    ),
)

ENROLMENTS = TableSpec(
    name="enrolments",
    primary_key="enrolment_id",
    description="Student-by-course-by-term registration records.",
    grain="student x course x term",
    owner="Academic Registry",
    columns=(
        col("enrolment_id", "string", "Enrolment identifier", unique=True, primary_key=True),
        col("student_id", "string", "Student", foreign_key="students.student_id"),
        col("course_id", "string", "Course", foreign_key="courses.course_id"),
        col("term_name", "category", "Term label", allowed=TERMS),
        col("term_start_date", "date", "First day of teaching"),
        col("census_date", "date", "Day-42 census date"),
        col("enrolled_at", "date", "Registration date"),
        col("credits", "integer", "Registered credits", minimum=5, maximum=40),
        col("is_core", "boolean", "Core course flag"),
        col("status", "category", "Enrolment status", allowed=("Completed", "Withdrawn", "In progress")),
    ),
)

ASSESSMENTS = TableSpec(
    name="assessments",
    primary_key="assessment_id",
    description="Every graded component, including post-census finals.",
    grain="assessment",
    owner="Assessment Office",
    columns=(
        col("assessment_id", "string", "Assessment identifier", unique=True, primary_key=True),
        col("enrolment_id", "string", "Enrolment", foreign_key="enrolments.enrolment_id"),
        col("assessment_type", "category", "Component type", allowed=("Quiz", "Assignment", "Midterm", "Final")),
        col("week", "integer", "Teaching week", minimum=1, maximum=14),
        col("weight", "float", "Contribution to the final grade", minimum=0.0, maximum=1.0),
        col("score", "float", "Mark awarded", minimum=0.0, maximum=100.0, max_null_rate=0.05),
        col("max_score", "float", "Maximum available mark", minimum=1.0),
        col("submitted_at", "datetime", "Submission timestamp", max_null_rate=0.10),
        col("days_late", "integer", "Days past the deadline", minimum=0, max_null_rate=0.10),
    ),
)

ATTENDANCE = TableSpec(
    name="attendance",
    primary_key="attendance_id",
    description="Weekly attendance register rollup per student and term.",
    grain="student x term x week",
    owner="Faculty Offices",
    columns=(
        col("attendance_id", "string", "Register identifier", unique=True, primary_key=True),
        col("student_id", "string", "Student", foreign_key="students.student_id"),
        col("term_name", "category", "Term label", allowed=TERMS),
        col("week", "integer", "Teaching week", minimum=1, maximum=14),
        col("sessions_scheduled", "integer", "Sessions timetabled", minimum=0, maximum=10),
        col("sessions_attended", "integer", "Sessions attended", minimum=0, maximum=10),
        col("attendance_rate", "float", "Attended / scheduled", minimum=0.0, maximum=1.0, max_null_rate=0.05),
    ),
)

LMS_EVENTS = TableSpec(
    name="lms_events",
    primary_key="event_id",
    description="Weekly learning-platform engagement rollup.",
    grain="student x term x week",
    owner="Digital Learning",
    columns=(
        col("event_id", "string", "Rollup identifier", unique=True, primary_key=True),
        col("student_id", "string", "Student", foreign_key="students.student_id"),
        col("term_name", "category", "Term label", allowed=TERMS),
        col("week", "integer", "Teaching week", minimum=1, maximum=14),
        col("active_days", "integer", "Days with at least one event", minimum=0, maximum=7),
        col("video_minutes", "float", "Minutes of video watched", minimum=0.0),
        col("forum_posts", "integer", "Forum contributions", minimum=0),
        col("resource_views", "integer", "Resource opens", minimum=0),
        col("submissions_on_time", "integer", "On-time submissions", minimum=0, maximum=5),
        col("submissions_late", "integer", "Late submissions", minimum=0, maximum=5),
    ),
)

ADVISING = TableSpec(
    name="advising_sessions",
    primary_key="session_id",
    description="Advisor contact log with free-text notes.",
    grain="session",
    owner="Student Success Office",
    columns=(
        col("session_id", "string", "Session identifier", unique=True, primary_key=True),
        col("student_id", "string", "Student", foreign_key="students.student_id"),
        col("term_name", "category", "Term label", allowed=TERMS),
        col("session_date", "date", "Date of contact"),
        col("advisor_id", "string", "Advisor"),
        col("reason", "category", "Primary reason", allowed=("Academic", "Attendance", "Financial", "Personal", "Career")),
        col("duration_min", "integer", "Duration in minutes", minimum=5, maximum=180),
        col("mode", "category", "Contact mode", allowed=("In-person", "Online", "Phone")),
        col("notes", "text", "Advisor notes", max_null_rate=0.10),
    ),
)

TICKETS = TableSpec(
    name="support_tickets",
    primary_key="ticket_id",
    description="Helpdesk tickets raised by students.",
    grain="ticket",
    owner="Student Services",
    columns=(
        col("ticket_id", "string", "Ticket identifier", unique=True, primary_key=True),
        col("student_id", "string", "Student", foreign_key="students.student_id"),
        col("term_name", "category", "Term label", allowed=TERMS),
        col("created_at", "datetime", "Creation timestamp"),
        col("category", "category", "Service category", allowed=("IT", "Finance", "Accommodation", "Wellbeing", "Academic")),
        col("priority", "category", "Priority", allowed=("Low", "Medium", "High", "Urgent")),
        col("status", "category", "Ticket status", allowed=("Open", "In progress", "Resolved", "Closed")),
        col("resolution_hours", "float", "Hours to resolution", minimum=0.0),
        col("satisfaction", "integer", "Post-resolution satisfaction (1-5)", minimum=1, maximum=5, max_null_rate=0.15),
        col("comment", "text", "Free-text description"),
    ),
)

FINANCE = TableSpec(
    name="finance",
    primary_key="finance_id",
    description="Tuition and scholarship position per student and term.",
    grain="student x term",
    owner="Finance Office",
    columns=(
        col("finance_id", "string", "Finance record identifier", unique=True, primary_key=True),
        col("student_id", "string", "Student", foreign_key="students.student_id"),
        col("term_name", "category", "Term label", allowed=TERMS),
        col("tuition_due", "float", "Gross tuition", minimum=0.0),
        col("scholarship_amount", "float", "Scholarship applied", minimum=0.0),
        col("amount_paid", "float", "Amount received", minimum=0.0),
        col("payment_plan", "boolean", "Instalment plan in place", max_null_rate=0.05),
        col("hold_flag", "boolean", "Financial hold on the account"),
        col("days_late_payment", "integer", "Days past the payment deadline", minimum=0),
    ),
)

OUTCOMES = TableSpec(
    name="term_outcomes",
    primary_key="outcome_id",
    description="Ratified end-of-term outcomes. Label store - never a feature source.",
    grain="student x term",
    owner="Registry",
    columns=(
        col("outcome_id", "string", "Outcome identifier", unique=True, primary_key=True),
        col("student_id", "string", "Student", foreign_key="students.student_id"),
        col("term_name", "category", "Term label", allowed=TERMS),
        col("term_gpa", "float", "Term GPA on a 4.0 scale", minimum=0.0, maximum=4.0),
        col("credits_earned", "integer", "Credits passed", minimum=0),
        col("courses_enrolled", "integer", "Courses registered", minimum=0),
        col("courses_withdrawn", "integer", "Courses withdrawn", minimum=0),
        col("at_risk", "integer", "Failed a core course or withdrew (target)", allowed=("0", "1"), derived=True),
        col("label_reason", "category", "Why the student is labelled at risk", derived=True),
        col("risk_band", "category", "Descriptive GPA band", derived=True),
    ),
)

TABLES: dict[str, TableSpec] = {
    spec.name: spec
    for spec in (
        STUDENTS,
        PROGRAMS,
        COURSES,
        ENROLMENTS,
        ASSESSMENTS,
        ATTENDANCE,
        LMS_EVENTS,
        ADVISING,
        TICKETS,
        FINANCE,
        OUTCOMES,
    )
}

TARGET_COLUMN = "at_risk"
LABEL_TABLE = "term_outcomes"

#: Columns that must never enter the feature matrix, with the reason.
LEAKAGE_COLUMNS: dict[str, str] = {
    "at_risk": "Target label",
    "label_reason": "Derived from the label",
    "risk_band": "Derived from the label (GPA band)",
    "term_gpa": "End-of-term outcome, only known after finals",
    "credits_earned": "End-of-term outcome",
    "courses_withdrawn": "End-of-term outcome",
    "outcome_id": "Label store identifier",
}


def all_columns() -> list[tuple[str, ColumnSpec]]:
    return [(table, column) for table, spec in TABLES.items() for column in spec.columns]


def data_dictionary() -> list[dict[str, Any]]:
    return [spec.to_dict() for spec in TABLES.values()]
