"""Skill counting: each skill counts once per posting, spelling variants merged."""

from __future__ import annotations

from collections import Counter

# Common variants handled without a model call. Keys are lowercase.
BUILT_IN_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "Google Cloud", "google cloud platform": "Google Cloud",
    "azure": "Azure", "microsoft azure": "Azure",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "ms power bi": "Power BI",
    "sql": "SQL", "python": "Python", "java": "Java", "tableau": "Tableau",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "golang": "Go", "c sharp": "C#", "c#": "C#",
}


def normalise(skill: str) -> str:
    return " ".join(skill.lower().replace("_", " ").split()).strip(" .,;:")


def canonical(skill: str, aliases: dict[str, str]) -> str:
    key = normalise(skill)
    return aliases.get(key) or BUILT_IN_ALIASES.get(key) or skill.strip()


def unique_variants(extractions: list[dict]) -> Counter:
    """Every distinct normalised spelling, with how many postings mention it."""
    counts: Counter = Counter()
    for extraction in extractions:
        counts.update({normalise(s) for s in extraction.get("skills") or [] if normalise(s)})
    return counts


def count_skills(extractions: list[dict], aliases: dict[str, str]) -> Counter:
    """Postings per canonical skill. A skill counts once per posting."""
    counts: Counter = Counter()
    for extraction in extractions:
        names = {canonical(s, aliases) for s in extraction.get("skills") or [] if normalise(s)}
        counts.update(names)
    return counts
