"""Column definitions for the Kaggle "Lead Scoring Dataset" (X Education), Leads.csv.

The raw file uses long human-readable headers; the code uses the snake_case names below.
"""

from __future__ import annotations

# Raw header -> snake_case name, in the order the columns appear in Leads.csv.
RAW_TO_SNAKE: dict[str, str] = {
    "Prospect ID": "prospect_id",
    "Lead Number": "lead_number",
    "Lead Origin": "lead_origin",
    "Lead Source": "lead_source",
    "Do Not Email": "do_not_email",
    "Do Not Call": "do_not_call",
    "Converted": "converted",
    "TotalVisits": "total_visits",
    "Total Time Spent on Website": "total_time_spent_on_website",
    "Page Views Per Visit": "page_views_per_visit",
    "Last Activity": "last_activity",
    "Country": "country",
    "Specialization": "specialization",
    "How did you hear about X Education": "how_did_you_hear",
    "What is your current occupation": "current_occupation",
    "What matters most to you in choosing a course": "what_matters_most",
    "Search": "search",
    "Magazine": "magazine",
    "Newspaper Article": "newspaper_article",
    "X Education Forums": "x_education_forums",
    "Newspaper": "newspaper",
    "Digital Advertisement": "digital_advertisement",
    "Through Recommendations": "through_recommendations",
    "Receive More Updates About Our Courses": "receive_course_updates",
    "Tags": "tags",
    "Lead Quality": "lead_quality",
    "Update me on Supply Chain Content": "supply_chain_updates",
    "Get updates on DM Content": "dm_content_updates",
    "Lead Profile": "lead_profile",
    "City": "city",
    "Asymmetrique Activity Index": "asym_activity_index",
    "Asymmetrique Profile Index": "asym_profile_index",
    "Asymmetrique Activity Score": "asym_activity_score",
    "Asymmetrique Profile Score": "asym_profile_score",
    "I agree to pay the amount through cheque": "agree_pay_by_cheque",
    "A free copy of Mastering The Interview": "free_interview_guide",
    "Last Notable Activity": "last_notable_activity",
}
RAW_COLUMNS: list[str] = list(RAW_TO_SNAKE)
SNAKE_COLUMNS: list[str] = list(RAW_TO_SNAKE.values())

TARGET = "converted"
ID_COLUMNS = ["prospect_id", "lead_number"]

NUMERIC_COLUMNS = [
    "total_visits",
    "total_time_spent_on_website",
    "page_views_per_visit",
    "asym_activity_score",
    "asym_profile_score",
]

# Columns that are probably filled in by the sales team or the company *after* the lead has
# been worked, so they would not exist when a brand-new lead is scored. Using them makes a
# model look excellent offline and fail in real use. See docs/DECISIONS.md.
LEAKY_COLUMNS: dict[str, str] = {
    "tags": (
        "Current status written by the sales team (e.g. 'Will revert after reading the "
        "email', 'Closed by ...', 'Lost to ...'). Only exists after contact."
    ),
    "lead_quality": (
        "Quality judgement by the employee assigned to the lead, made while working it."
    ),
    "lead_profile": (
        "Profile level assigned by the company; the timing is unknown and likely after "
        "qualification, so it is treated as unsafe."
    ),
    "asym_activity_index": (
        "Index assigned by the company from the lead's activity; timing unknown."
    ),
    "asym_profile_index": "Index assigned by the company from the lead's profile; timing unknown.",
    "asym_activity_score": (
        "Score assigned by the company from the lead's activity; timing unknown."
    ),
    "asym_profile_score": "Score assigned by the company from the lead's profile; timing unknown.",
    "last_activity": (
        "Latest activity at export time. It includes sales actions such as 'SMS Sent' and "
        "'Had a Phone Conversation', which happen after the lead is worked."
    ),
    "last_notable_activity": (
        "Same problem as last_activity: recorded at export time, not scoring time."
    ),
}

CATEGORICAL_COLUMNS = [
    c for c in SNAKE_COLUMNS if c not in NUMERIC_COLUMNS and c not in ID_COLUMNS and c != TARGET
]

# Features a model may use: everything except identifiers, the target and leaky columns.
# Near-constant columns are dropped later, based on the training data.
CANDIDATE_NUMERIC = [c for c in NUMERIC_COLUMNS if c not in LEAKY_COLUMNS]
CANDIDATE_CATEGORICAL = [c for c in CATEGORICAL_COLUMNS if c not in LEAKY_COLUMNS]

# Readable names used in explanations shown to sales staff.
LABELS: dict[str, str] = {
    "lead_origin": "Lead origin",
    "lead_source": "Lead source",
    "do_not_email": "Email opt-out",
    "do_not_call": "Call opt-out",
    "total_visits": "Number of website visits",
    "total_time_spent_on_website": "Time spent on the website",
    "page_views_per_visit": "Pages viewed per visit",
    "country": "Country",
    "specialization": "Specialization",
    "how_did_you_hear": "How they heard about the courses",
    "current_occupation": "Current occupation",
    "what_matters_most": "What matters most to them",
    "search": "Saw the search ad",
    "city": "City",
    "free_interview_guide": "Free interview guide",
}

# Sentences for yes/no columns, used instead of "X is 'Yes'".
YES_NO_PHRASES: dict[str, tuple[str, str]] = {
    "do_not_email": ("The lead opted out of email", "The lead accepts email"),
    "do_not_call": ("The lead opted out of calls", "The lead accepts calls"),
    "free_interview_guide": (
        "The lead asked for the free interview guide",
        "The lead didn't ask for the free interview guide",
    ),
    "search": ("The lead saw the search ad", "The lead didn't see the search ad"),
}

# Known spellings of lead sources; the raw data mixes "Google" and "google".
KNOWN_LEAD_SOURCES = [
    "Google",
    "Direct Traffic",
    "Olark Chat",
    "Organic Search",
    "Reference",
    "Welingak Website",
    "Referral Sites",
    "Facebook",
    "bing",
    "Click2call",
    "Press_Release",
    "Social Media",
    "Live Chat",
    "youtubechannel",
    "testone",
    "Pay per Click Ads",
    "welearnblog_Home",
    "WeLearn",
    "blog",
    "NC_EDM",
]


def label_for(column: str) -> str:
    return LABELS.get(column, column.replace("_", " ").capitalize())
