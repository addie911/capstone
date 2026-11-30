"""Reference data for the Northfield University warehouse extract.

Everything here is invented for this project: institution, programmes, course
catalogue, towns, staff IDs and text templates. There is no connection to any
real institution or individual.
"""

from __future__ import annotations

from datetime import date

# ---------------------------------------------------------------------------
# Academic calendar
# ---------------------------------------------------------------------------
# 14 teaching weeks per term; census (day-42) is the prediction cutoff.
TERM_CALENDAR: dict[str, date] = {
    "2024-Fall": date(2024, 9, 2),
    "2025-Spring": date(2025, 1, 13),
    "2025-Fall": date(2025, 9, 1),
    "2026-Spring": date(2026, 1, 12),
}

TERM_WEEKS = 14
CENSUS_WEEK = 6

#: Ordered list used for term_index features and "prior term" lookups.
TERM_ORDER = list(TERM_CALENDAR)

TERM_LABELS = {
    "2024-Fall": "2024 Fall",
    "2025-Spring": "2025 Spring",
    "2025-Fall": "2025 Fall",
    "2026-Spring": "2026 Spring",
}

# ---------------------------------------------------------------------------
# Faculties, programmes and course catalogue
# ---------------------------------------------------------------------------
FACULTIES = [
    "Computing & Engineering",
    "Business & Economics",
    "Health & Social Sciences",
    "Education & Humanities",
]

PROGRAMS = [
    {
        "program_id": "P01",
        "program_name": "BSc Computer Science",
        "faculty": "Computing & Engineering",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.62,
        "courses": [
            ("Foundations of Computing", 100, True),
            ("Programming Fundamentals", 100, True),
            ("Discrete Mathematics", 100, True),
            ("Computer Systems", 100, False),
            ("Data Structures & Algorithms", 200, True),
            ("Object-Oriented Design", 200, True),
            ("Databases & Information Systems", 200, False),
            ("Operating Systems", 200, False),
            ("Machine Learning", 300, True),
            ("Distributed Systems", 300, False),
            ("Software Security", 300, False),
            ("Capstone Project", 300, True),
        ],
    },
    {
        "program_id": "P02",
        "program_name": "BSc Data Science & Analytics",
        "faculty": "Computing & Engineering",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.58,
        "courses": [
            ("Introduction to Data Science", 100, True),
            ("Statistical Thinking", 100, True),
            ("Python for Analytics", 100, True),
            ("Data Ethics & Governance", 100, False),
            ("Data Wrangling", 200, True),
            ("Regression Modelling", 200, True),
            ("Data Visualisation", 200, False),
            ("Relational Databases", 200, False),
            ("Predictive Analytics", 300, True),
            ("Big Data Platforms", 300, False),
            ("Experimentation & Causal Inference", 300, False),
            ("Analytics Capstone", 300, True),
        ],
    },
    {
        "program_id": "P03",
        "program_name": "BSc Software Engineering",
        "faculty": "Computing & Engineering",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.55,
        "courses": [
            ("Introduction to Software Engineering", 100, True),
            ("Web Development Fundamentals", 100, True),
            ("Requirements Engineering", 100, False),
            ("Mathematics for Engineers", 100, True),
            ("Agile Methods & Testing", 200, True),
            ("Human-Computer Interaction", 200, False),
            ("Cloud & DevOps", 200, False),
            ("Database Engineering", 200, True),
            ("Software Architecture", 300, True),
            ("Mobile Application Development", 300, False),
            ("Engineering Team Project", 300, True),
            ("Professional Practice", 300, False),
        ],
    },
    {
        "program_id": "P04",
        "program_name": "BSc Business Administration",
        "faculty": "Business & Economics",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.40,
        "courses": [
            ("Principles of Management", 100, True),
            ("Introduction to Marketing", 100, True),
            ("Business Mathematics", 100, True),
            ("Organisational Behaviour", 100, False),
            ("Financial Accounting", 200, True),
            ("Operations Management", 200, True),
            ("Consumer Behaviour", 200, False),
            ("Business Analytics", 200, False),
            ("Strategic Management", 300, True),
            ("International Business", 300, False),
            ("Entrepreneurship", 300, False),
            ("Business Consulting Project", 300, True),
        ],
    },
    {
        "program_id": "P05",
        "program_name": "BSc Accounting & Finance",
        "faculty": "Business & Economics",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.52,
        "courses": [
            ("Foundations of Accounting", 100, True),
            ("Business Law", 100, False),
            ("Quantitative Methods", 100, True),
            ("Principles of Economics", 100, True),
            ("Financial Reporting", 200, True),
            ("Management Accounting", 200, True),
            ("Corporate Finance", 200, True),
            ("Taxation Principles", 200, False),
            ("Audit & Assurance", 300, True),
            ("Financial Modelling", 300, False),
            ("Investment Analysis", 300, False),
            ("Accounting Capstone", 300, True),
        ],
    },
    {
        "program_id": "P06",
        "program_name": "BSc Psychology",
        "faculty": "Health & Social Sciences",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.44,
        "courses": [
            ("Introduction to Psychology", 100, True),
            ("Research Methods I", 100, True),
            ("Biological Psychology", 100, True),
            ("Developmental Psychology", 100, False),
            ("Cognitive Psychology", 200, True),
            ("Social Psychology", 200, True),
            ("Research Methods II", 200, True),
            ("Personality & Individual Differences", 200, False),
            ("Clinical Psychology", 300, True),
            ("Neuroscience", 300, False),
            ("Applied Psychology Project", 300, True),
            ("Professional Ethics in Psychology", 300, False),
        ],
    },
    {
        "program_id": "P07",
        "program_name": "BSc Nursing",
        "faculty": "Health & Social Sciences",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.60,
        "courses": [
            ("Foundations of Nursing Practice", 100, True),
            ("Anatomy & Physiology", 100, True),
            ("Professional Values", 100, True),
            ("Communication in Healthcare", 100, False),
            ("Adult Nursing Care", 200, True),
            ("Pharmacology", 200, True),
            ("Clinical Placement I", 200, True),
            ("Public Health Nursing", 200, False),
            ("Complex Care", 300, True),
            ("Clinical Placement II", 300, True),
            ("Leadership in Nursing", 300, False),
            ("Evidence-Based Practice", 300, False),
        ],
    },
    {
        "program_id": "P08",
        "program_name": "BSc Public Health",
        "faculty": "Health & Social Sciences",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.42,
        "courses": [
            ("Introduction to Public Health", 100, True),
            ("Epidemiology Foundations", 100, True),
            ("Health Promotion", 100, False),
            ("Biostatistics", 100, True),
            ("Health Policy & Systems", 200, True),
            ("Environmental Health", 200, False),
            ("Community Health Practice", 200, True),
            ("Research Methods in Health", 200, True),
            ("Global Health", 300, False),
            ("Health Programme Evaluation", 300, True),
            ("Public Health Dissertation", 300, True),
            ("Digital Health", 300, False),
        ],
    },
    {
        "program_id": "P09",
        "program_name": "BA Education Studies",
        "faculty": "Education & Humanities",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.36,
        "courses": [
            ("Introduction to Education", 100, True),
            ("Learning & Development", 100, True),
            ("Educational Philosophy", 100, False),
            ("Academic Literacies", 100, True),
            ("Curriculum Studies", 200, True),
            ("Assessment & Feedback", 200, True),
            ("Inclusive Education", 200, False),
            ("Classroom Practice", 200, True),
            ("Education Policy", 300, False),
            ("Research Project in Education", 300, True),
            ("Digital Learning Design", 300, False),
            ("Professional Studies", 300, True),
        ],
    },
    {
        "program_id": "P10",
        "program_name": "BA Communication & Media",
        "faculty": "Education & Humanities",
        "level": "Undergraduate",
        "duration_years": 3,
        "entry_difficulty": 0.34,
        "courses": [
            ("Introduction to Communication", 100, True),
            ("Media & Society", 100, True),
            ("Writing for Media", 100, True),
            ("Visual Communication", 100, False),
            ("Digital Storytelling", 200, True),
            ("Journalism Practice", 200, True),
            ("Public Relations", 200, False),
            ("Media Research Methods", 200, True),
            ("Strategic Communication", 300, True),
            ("Media Production Project", 300, True),
            ("Communication Ethics", 300, False),
            ("Audience Analytics", 300, False),
        ],
    },
]

PROGRAM_DIFFICULTY = {program["program_id"]: program["entry_difficulty"] for program in PROGRAMS}
PROGRAM_FACULTY = {program["program_id"]: program["faculty"] for program in PROGRAMS}

# ---------------------------------------------------------------------------
# People and places
# ---------------------------------------------------------------------------
FIRST_NAMES = [
    "Amara", "Noah", "Priya", "Liam", "Zara", "Ethan", "Mei", "Lucas", "Aisha", "Owen",
    "Chidi", "Isla", "Rafael", "Nadia", "Kwame", "Elena", "Jonas", "Fatima", "Marcus", "Leila",
    "Daniel", "Sofia", "Arjun", "Hannah", "Tobi", "Ingrid", "Mateo", "Yuki", "Samuel", "Anika",
    "Grace", "Emeka", "Clara", "Hassan", "Nora", "Diego", "Amelia", "Kofi", "Sara", "Victor",
    "Lisa", "Omar", "Ruth", "Felix", "Adaeze", "Tom", "Maya", "Ibrahim", "Julia", "Peter",
    "Esther", "Leon", "Amina", "Ben", "Chloe", "Ravi", "Naomi", "Andre", "Ivy", "Jamal",
]

LAST_NAMES = [
    "Mensah", "Okafor", "Bennett", "Silva", "Haddad", "Nakamura", "Kowalski", "Adeyemi",
    "Fernandes", "Novak", "Osei", "Hughes", "Ibrahim", "Petrov", "Chowdhury", "Van Dijk",
    "Moreau", "Kimani", "Rossi", "Andersen", "Oduya", "Walsh", "Tanaka", "Bello",
    "Grigoryan", "Mwangi", "Dubois", "Lindqvist", "Rahman", "Costa", "Sullivan", "Diallo",
    "Bauer", "Nguyen", "Karanja", "Almeida", "Weber", "Sharma", "Oyelaran", "Murphy",
    "Kovač", "Hoffmann", "Achebe", "Larsen", "Mendes", "Farah", "Sato", "Brennan",
    "Ekwueme", "Ionescu", "Park", "Vargas", "Owusu", "Fischer", "Yilmaz", "Dube", "Castillo",
]

#: (city, region) pairs. All fictitious.
CITIES = [
    ("Riverton", "Northshire"),
    ("Ashford", "Northshire"),
    ("Brightwater", "Northshire"),
    ("Kingsport", "Eastvale"),
    ("Marlowe", "Eastvale"),
    ("Fairhaven", "Eastvale"),
    ("Duncaster", "Westmarch"),
    ("Larkspur", "Westmarch"),
    ("Oakhurst", "Westmarch"),
    ("Thornbury", "Southgate"),
    ("Eldermere", "Southgate"),
    ("Cedar Falls", "Southgate"),
    ("Valebrook", "Highfield"),
    ("Stonewick", "Highfield"),
    ("Hollowcombe", "Highfield"),
    ("Pinecrest", "Highfield"),
    ("Greybridge", "Northshire"),
    ("Saltmarsh", "Eastvale"),
    ("Willowdale", "Westmarch"),
    ("Brookhollow", "Southgate"),
]

COUNTRIES = [
    ("United Kingdom", False),
    ("Ireland", True),
    ("Nigeria", True),
    ("India", True),
    ("Ghana", True),
    ("Kenya", True),
    ("Pakistan", True),
    ("Brazil", True),
    ("Poland", True),
    ("Vietnam", True),
    ("Malaysia", True),
    ("Germany", True),
]
DOMESTIC_COUNTRY = ("United Kingdom", False)

GENDERS = ["Female", "Male", "Non-binary", "Prefer not to say"]
GENDER_WEIGHTS = [0.51, 0.45, 0.025, 0.015]

SCHOLARSHIPS = ["None", "Merit", "Need-based", "Sports"]
SCHOLARSHIP_WEIGHTS = [0.62, 0.18, 0.15, 0.05]

ACCOMMODATION = ["On-campus", "Off-campus", "Commuting"]
ACCOMMODATION_WEIGHTS = [0.42, 0.33, 0.25]

ENTRY_MODES = ["Direct", "Transfer", "Mature", "International"]
ENTRY_MODE_WEIGHTS = [0.66, 0.12, 0.07, 0.15]

ADVISORS = [f"ADV-{index:02d}" for index in range(1, 41)]

ADVISOR_BY_FACULTY = {
    "Computing & Engineering": ADVISORS[0:10],
    "Business & Economics": ADVISORS[10:20],
    "Health & Social Sciences": ADVISORS[20:30],
    "Education & Humanities": ADVISORS[30:40],
}

ADVISING_REASONS = ["Academic", "Attendance", "Financial", "Personal", "Career"]
ADVISING_MODES = ["In-person", "Online", "Phone"]

TICKET_CATEGORIES = ["IT", "Finance", "Accommodation", "Wellbeing", "Academic"]
TICKET_PRIORITIES = ["Low", "Medium", "High", "Urgent"]
TICKET_STATUS = ["Open", "In progress", "Resolved", "Closed"]

# ---------------------------------------------------------------------------
# Free-text templates (short, realistic, and deliberately messy once injected)
# ---------------------------------------------------------------------------
ADVISING_NOTES = {
    "Academic": [
        "Reviewed assessment plan for the term; agreed to attend the weekly study skills workshop.",
        "Discussed low quiz result and workload balance; referred to peer tutoring for two modules.",
        "Student asked about extension policy for the group assignment; advised to submit the extenuating circumstances form.",
        "Mapped out revision timetable ahead of midterms and booked a follow-up in three weeks.",
        "Reviewed module selection and confirmed the credit load is appropriate for the term.",
    ],
    "Attendance": [
        "Attendance flagged at 62 percent for the first six weeks; agreed a morning routine and weekly check-in.",
        "Missed three consecutive seminars; discussed transport issues and referred to the campus travel fund.",
        "Agreed to attend catch-up sessions and to email the module lead after each class.",
        "Reviewed timetable clashes with part-time work; student will request a seminar swap.",
        "Student reported illness during weeks four and five; medical evidence requested for the record.",
    ],
    "Financial": [
        "Discussed outstanding tuition balance and payment plan options; referred to the financial support team.",
        "Account hold is blocking library access; student will complete the hardship application this week.",
        "Reviewed scholarship conditions and the minimum credit requirement for continuation.",
        "Agreed a three-instalment payment plan and removed the late fee on appeal.",
        "Student is waiting for a bursary decision; temporary book loan arranged.",
    ],
    "Personal": [
        "Student disclosed caring responsibilities at home; referred to the wellbeing service.",
        "Discussed anxiety around presentations and agreed to request adjustments with the module lead.",
        "Bereavement in the family affected weeks three to five; extenuating circumstances submitted.",
        "Student is adjusting to living away from home; signposted to the peer mentor scheme.",
        "Reviewed accommodation dispute and escalated to student services.",
    ],
    "Career": [
        "Explored internship options and updated the CV; student will apply to three placements.",
        "Discussed graduate scheme deadlines and booked a mock interview.",
        "Referred to the careers fair and the alumni mentoring programme.",
        "Student is considering a placement year; reviewed the eligibility criteria.",
        "Reviewed portfolio for media roles and agreed two improvements before applications open.",
    ],
}

ADVISING_AT_RISK_SUFFIXES = [
    "Flagged as at risk of failing the term; weekly monitoring agreed.",
    "Agreed an action plan with a review at the end of week eight.",
    "Referred to the retention team for additional support.",
]

TICKET_COMMENTS = {
    "IT": [
        "Cannot access the learning platform from the halls network; password reset attempted twice.",
        "Laptop will not connect to the campus wifi after the update.",
        "Assignment upload failed at the deadline and the file is not showing in the submission box.",
        "Two-factor authentication codes are arriving late.",
        "Student email quota is full and attachments are bouncing.",
    ],
    "Finance": [
        "Tuition invoice shows the wrong scholarship amount for this term.",
        "Payment plan instalment was taken twice from the account.",
        "Library hold is still active although the balance was cleared last week.",
        "Requesting a breakdown of the accommodation charges.",
        "Bursary payment has not arrived and rent is due.",
    ],
    "Accommodation": [
        "Heating has not worked in the flat for five days.",
        "Requesting a room transfer closer to the campus.",
        "Noise complaint from the neighbouring flat after midnight.",
        "Deposit refund still pending three weeks after check-out.",
        "Mould reported in the bathroom and maintenance has not attended.",
    ],
    "Wellbeing": [
        "Feeling overwhelmed with the workload and sleeping badly.",
        "Requesting counselling appointments; the waiting list was quoted as four weeks.",
        "Panic attack before the midterm presentation.",
        "Struggling to balance caring responsibilities and study.",
        "Would like to speak to someone about low mood.",
    ],
    "Academic": [
        "Query about the marking criteria for the group report.",
        "Requesting an extension due to a family emergency.",
        "Timetable clash between two core modules.",
        "Disagreeing with the feedback on the first assignment.",
        "Asking whether the resit opportunity affects the scholarship.",
    ],
}

TICKET_AT_RISK_COMMENTS = [
    "Student mentioned missing several classes and falling behind on assessments.",
    "Asked whether withdrawing from one module would affect the scholarship.",
    "Reported that they are considering leaving the course.",
]

#: Terms in which each level of course is normally offered.
LEVEL_BY_TERM_INDEX = {0: 100, 1: 100, 2: 200, 3: 300, 4: 300}
