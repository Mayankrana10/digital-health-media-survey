"""Codebook for the survey "Digital Healthcare in Entertainment Media:
Consumer Perceptions and Behavioral Impact" (Rana, 2025, n = 152).

Every item of the 26-question instrument is listed here with:

* ``col``      - the column name used in the dataset
* ``q``        - question number in the original Google Form
* ``text``     - question wording (shortened where long)
* ``kind``     - "categorical", "likert" (1-5), "multi" (check all that apply)
                 or "text"
* ``levels``   - ordered answer options (categorical / likert)
* ``counts``   - frequencies reported in Chapter 4 of the thesis. These are
                 the published marginals the synthetic dataset reproduces
                 exactly and that tests check against.

Counts marked in ``ASSUMPTIONS`` were not fully reported in the thesis and
were filled in so that the totals add up; they are documented, not hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field

N_RESPONDENTS = 152

LIKERT = [1, 2, 3, 4, 5]


@dataclass(frozen=True)
class Item:
    col: str
    q: int
    text: str
    kind: str
    levels: list = field(default_factory=list)
    counts: list = field(default_factory=list)
    section: str = ""

    @property
    def n_answered(self) -> int:
        return int(sum(self.counts))

    @property
    def n_missing(self) -> int:
        return N_RESPONDENTS - self.n_answered if self.kind != "multi" else 0


ITEMS: list[Item] = [
    # --- Section A: demographics -------------------------------------------
    Item("age_group", 1, "What is your age?", "categorical",
         ["Under 18", "18-24", "25-34", "35-44", "45-54", "55-64", "65 or above"],
         [0, 28, 69, 24, 16, 10, 5], "demographics"),
    Item("gender", 2, "What is your gender?", "categorical",
         ["Male", "Female", "Prefer not to say"],
         [88, 64, 0], "demographics"),
    Item("education", 3, "What is your highest level of education?", "categorical",
         ["High school or less", "Bachelor's degree", "Master's degree or higher"],
         [23, 57, 72], "demographics"),
    Item("area", 5, "What type of area do you live in?", "categorical",
         ["Urban", "Suburban", "Rural"],
         [86, 53, 13], "demographics"),
    # --- Section B: media consumption ---------------------------------------
    Item("watch_hours", 6, "Hours per week watching TV or streaming video", "categorical",
         ["Less than 5 hours", "5-10 hours", "10-20 hours", "More than 20 hours"],
         [28, 42, 62, 20], "media"),
    Item("media", 7, "Entertainment media consumed regularly (check all)", "multi",
         ["Television shows", "Streaming services", "Movies", "Social media platforms"],
         [14, 121, 55, 139], "media"),
    Item("social_media_freq", 8, "How frequently do you use social media platforms?",
         "likert", LIKERT, [3, 19, 54, 39, 37], "media"),
    Item("health_engagement", 9,
         "How engaged are you with entertainment content that includes health-related topics?",
         "likert", LIKERT, [4, 32, 73, 36, 7], "media"),
    Item("health_recall", 10,
         "How often do you recall encountering health-related information in entertainment media?",
         "categorical", ["Never", "Rarely", "Sometimes", "Often", "Always"],
         [3, 34, 70, 36, 8], "media"),
    # --- Section C: exposure to digital healthcare content ------------------
    Item("dh_encountered", 11,
         "In the past six months, have you encountered digital healthcare topics in entertainment media?",
         "categorical", ["Yes", "No", "Maybe"], [81, 23, 48], "exposure"),
    Item("dh_platform", 12, "If yes, where did you see these topics? (check all)", "multi",
         ["Television shows", "Streaming series", "Movies", "Social media posts",
          "Online documentaries"],
         [11, 26, 12, 108, 23], "exposure"),
    Item("dh_frequency", 13, "How frequently do you encounter digital healthcare content?",
         "likert", LIKERT, [7, 39, 90, 16, 0], "exposure"),
    Item("dh_prominence", 14, "How prominent is the digital healthcare content in the media you consume?",
         "likert", LIKERT, [4, 44, 81, 19, 1], "exposure"),
    Item("dh_quality", 15, "Overall quality of digital healthcare information presented",
         "likert", LIKERT, [6, 27, 74, 45, 0], "exposure"),
    # --- Section D: perceptions (agreement, 1 = strongly disagree) ----------
    Item("credible", 16, "I find digital healthcare content in entertainment media to be credible.",
         "likert", LIKERT, [2, 51, 80, 16, 3], "perceptions"),
    Item("informative", 17, "The digital healthcare content I see in entertainment media is informative.",
         "likert", LIKERT, [1, 14, 71, 65, 1], "perceptions"),
    Item("understanding", 18,
         "The portrayal of digital healthcare topics enhances my understanding of these services.",
         "likert", LIKERT, [1, 11, 61, 71, 8], "perceptions"),
    Item("engaging", 19,
         "The inclusion of digital healthcare content makes entertainment media more engaging for me.",
         "likert", LIKERT, [3, 13, 57, 69, 10], "perceptions"),
    Item("trust", 20,
         "I trust the sources of digital healthcare information presented in entertainment media.",
         "likert", LIKERT, [6, 70, 48, 28, 0], "perceptions"),
    Item("balanced", 21, "The digital healthcare content I encounter is balanced and free from bias.",
         "likert", LIKERT, [10, 61, 66, 14, 1], "perceptions"),
    # --- Section E: behavioural intentions and changes ----------------------
    Item("sought_info", 22,
         "Have you sought additional information about digital healthcare after encountering it?",
         "categorical", ["Yes", "No", "Maybe"], [45, 95, 12], "behaviour"),
    Item("used_service", 23, "Have you used a digital healthcare service after being exposed to it?",
         "categorical", ["Yes", "No", "Maybe"], [38, 106, 8], "behaviour"),
    Item("future_use", 24,
         "I am more likely to use digital healthcare services in the future because of this content.",
         "likert", LIKERT, [5, 15, 62, 59, 11], "behaviour"),
    Item("awareness", 25, "My awareness of digital healthcare services has increased as a result.",
         "likert", LIKERT, [4, 14, 47, 67, 20], "behaviour"),
    Item("discuss_provider", 26, "I am more willing to discuss digital healthcare options with my provider.",
         "likert", LIKERT, [5, 11, 46, 61, 29], "behaviour"),
]

# Q4 (occupation) was free text and is not part of the analysis dataset.

ASSUMPTIONS = {
    "age_group": "The thesis reports 18-24, 25-34 and 35-44 only; the remaining 31 "
                 "respondents were split 16 / 10 / 5 across 45-54, 55-64 and 65+.",
    "education": "Reported percentages (14.5 / 37.5 / 47.4) sum to 151; the extra "
                 "respondent was added to 'High school or less'.",
    "health_recall": "Percentages match n = 151, so one response is treated as missing.",
    "dh_prominence": "Reported counts sum to 149; three responses are treated as missing.",
}

# Constructs used in the thesis' inferential analysis (Section 4.6).
OUTCOME = "future_use"
HIGH_INTENT_THRESHOLD = 4  # thesis: 1 = high intent (score >= 4)
PREDICTORS = ["trust", "informative", "health_engagement"]

# Six agreement items forming a "perceived content quality" scale (Q16-Q21).
PERCEPTION_SCALE = ["credible", "informative", "understanding", "engaging", "trust", "balanced"]

# Values reported in the thesis, used to compare against our re-analysis.
REPORTED = {
    "logit": {"trust": (-0.183, 0.3872), "informative": (0.694, 0.0089),
              "health_engagement": (-0.072, 0.7240)},
    "anova": {"age_group": (0.277, 0.925), "education": (0.362, 0.781)},
    "pearson": {("trust", "informative"): (0.177, 0.029),
                ("trust", "future_use"): (0.040, 0.625),
                ("health_engagement", "future_use"): (-0.005, 0.950),
                ("informative", "future_use"): (0.303, 0.0005)},
}


def item(col: str) -> Item:
    """Return the codebook entry for a column name."""
    for it in ITEMS:
        if it.col == col:
            return it
    raise KeyError(col)


def multi_columns(col: str) -> list[str]:
    """Dummy column names for a check-all-that-apply item."""
    it = item(col)
    return [f"{col}__{_slug(level)}" for level in it.levels]


def _slug(text: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in text).strip("_")
