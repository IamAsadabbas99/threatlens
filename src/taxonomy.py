"""CICIDS2017 label taxonomy, risk scoring, and MITRE ATT&CK context.

The raw dataset contains mojibake in Web Attack labels (for example
``Web Attack \ufffd XSS``), inconsistent capitalisation, and classes so rare
that per-class evaluation is meaningless. This module is the single source
of truth for turning those labels into product vocabulary.
"""

from __future__ import annotations

from typing import Final

ATTACK_FAMILIES: Final[tuple[str, ...]] = (
    "BENIGN",
    "Bot",
    "Brute Force",
    "DDoS",
    "DoS",
    "Other",
    "PortScan",
    "Web Attack",
)

_DASHES_AND_REPLACEMENTS = {
    "\ufffd": "-",
    "\u2013": "-",
    "\u2014": "-",
}

_LABEL_TO_FAMILY: Final[dict[str, str]] = {
    "benign": "BENIGN",
    "bot": "Bot",
    "ddos": "DDoS",
    "dos hulk": "DoS",
    "dos goldeneye": "DoS",
    "dos slowloris": "DoS",
    "dos slowhttptest": "DoS",
    "ftp-patator": "Brute Force",
    "ssh-patator": "Brute Force",
    "portscan": "PortScan",
    "heartbleed": "Other",
    "infiltration": "Other",
}

MITRE_BASE_URL: Final[str] = "https://attack.mitre.org/techniques"

_MITRE_BY_FAMILY: Final[dict[str, dict[str, str]]] = {
    "Bot": {
        "tactic": "Command and Control",
        "technique_id": "T1071",
        "technique_name": "Application Layer Protocol",
        "url": f"{MITRE_BASE_URL}/T1071/",
    },
    "Brute Force": {
        "tactic": "Credential Access",
        "technique_id": "T1110",
        "technique_name": "Brute Force",
        "url": f"{MITRE_BASE_URL}/T1110/",
    },
    "DDoS": {
        "tactic": "Impact",
        "technique_id": "T1498",
        "technique_name": "Network Denial of Service",
        "url": f"{MITRE_BASE_URL}/T1498/",
    },
    "DoS": {
        "tactic": "Impact",
        "technique_id": "T1499",
        "technique_name": "Endpoint Denial of Service",
        "url": f"{MITRE_BASE_URL}/T1499/",
    },
    "PortScan": {
        "tactic": "Discovery",
        "technique_id": "T1046",
        "technique_name": "Network Service Discovery",
        "url": f"{MITRE_BASE_URL}/T1046/",
    },
    "Web Attack": {
        "tactic": "Initial Access",
        "technique_id": "T1190",
        "technique_name": "Exploit Public-Facing Application",
        "url": f"{MITRE_BASE_URL}/T1190/",
    },
}


def normalise_label(raw: str) -> str:
    """Return a clean, human-readable version of a raw CICIDS label."""

    if not isinstance(raw, str):
        raise TypeError("CICIDS label must be a string")
    label = raw.strip()
    for source, replacement in _DASHES_AND_REPLACEMENTS.items():
        label = label.replace(source, replacement)
    # Collapse repeated separators and whitespace while preserving a readable dash.
    label = " ".join(label.split())
    label = label.replace(" - ", "-").replace("- ", "-").replace(" -", "-")
    label = label.replace("-", " - ")
    return " ".join(label.split())


def attack_family(raw: str) -> str:
    """Map any raw CICIDS2017 label into one supported attack family."""

    label = normalise_label(raw)
    key = label.lower().replace(" - ", "-")
    if key == "benign":
        return "BENIGN"
    if key.startswith("web attack"):
        return "Web Attack"
    family = _LABEL_TO_FAMILY.get(key)
    if family is None:
        raise ValueError(
            f"Unknown CICIDS label {raw!r}. Expected one of the documented "
            "CICIDS2017 labels or a Web Attack variant."
        )
    return family


def risk_score(probability: float) -> float:
    """Convert malicious probability to a 0-100 analyst-facing risk score."""

    value = float(probability)
    if not 0.0 <= value <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    return round(value * 100.0, 1)


def severity_for(probability: float, threshold: float) -> str:
    """Return the severity band, with ``none`` for anything below threshold."""

    value = float(probability)
    cutoff = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if value < cutoff:
        return "none"
    if value >= 0.85:
        return "high"
    if value >= 0.60:
        return "medium"
    return "low"


def mitre_for(family: str) -> dict[str, str] | None:
    """Return one defensible primary ATT&CK technique, or ``None``.

    Rare/uncertain families intentionally return ``None``. Inventing an
    ATT&CK mapping would overclaim precision the model does not provide.
    """

    return _MITRE_BY_FAMILY.get(family)
