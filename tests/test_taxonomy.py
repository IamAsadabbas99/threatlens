"""Contract tests for label normalisation, risk, severity, and MITRE mapping."""

import pytest

from src.taxonomy import attack_family, mitre_for, normalise_label, risk_score, severity_for


def test_web_attack_mojibake_normalises_to_one_family():
    assert attack_family("Web Attack \ufffd XSS") == "Web Attack"
    assert attack_family("Web Attack - Brute Force") == "Web Attack"
    assert attack_family("Web Attack \u2013 Sql Injection") == "Web Attack"


def test_rare_labels_map_to_other():
    assert attack_family("Heartbleed") == "Other"
    assert attack_family("Infiltration") == "Other"


def test_all_known_labels_use_canonical_families():
    assert attack_family("BENIGN") == "BENIGN"
    assert attack_family("DoS Hulk") == "DoS"
    assert attack_family("DoS slowloris") == "DoS"
    assert attack_family("FTP-Patator") == "Brute Force"
    assert attack_family("SSH-Patator") == "Brute Force"
    assert attack_family("DDoS") == "DDoS"
    assert attack_family("PortScan") == "PortScan"
    assert attack_family("Bot") == "Bot"


def test_normalise_label_is_idempotent_and_strips_whitespace():
    label = "  Web Attack \ufffd Brute Force  "
    assert normalise_label(label) == "Web Attack - Brute Force"
    assert normalise_label(normalise_label(label)) == "Web Attack - Brute Force"


def test_unknown_label_raises_actionable_error():
    with pytest.raises(ValueError, match="Unknown CICIDS label"):
        attack_family("NotAnAttack")


def test_binary_and_severity_contract():
    assert severity_for(0.90, 0.10) == "high"
    assert severity_for(0.70, 0.10) == "medium"
    assert severity_for(0.30, 0.10) == "low"
    assert severity_for(0.05, 0.10) == "none"
    assert risk_score(0.9312) == 93.1
    assert risk_score(1.0) == 100.0
    assert risk_score(0.0) == 0.0


def test_mitre_mapping_is_structured_and_other_is_null():
    ddos = mitre_for("DDoS")
    assert ddos is not None
    assert ddos["tactic"] == "Impact"
    assert ddos["technique_id"] == "T1498"
    assert ddos["technique_name"] == "Network Denial of Service"
    assert ddos["url"].startswith("https://attack.mitre.org/")
    assert mitre_for("Other") is None
    assert mitre_for("BENIGN") is None
    assert mitre_for("Unclassified") is None
