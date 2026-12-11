"""Release image tags must use the authenticated GitHub owner namespace."""

from __future__ import annotations

import re
from pathlib import Path


def test_ghcr_namespace_matches_lowercase_readme_account():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    workflow = (root / ".github/workflows/publish-images.yml").read_text(encoding="utf-8")
    match = re.search(r"https://github\.com/([A-Za-z0-9-]+)/threatlens", readme)

    assert match is not None
    owner = match.group(1).lower()
    image_owners = set(re.findall(r"ghcr\.io/([^/]+)/", workflow))

    assert image_owners == {owner}
