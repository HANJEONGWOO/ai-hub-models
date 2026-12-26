# SPDX-License-Identifier: BSD-3-Clause
"""Shared precision colors and tabular inputs for KV allocation reports."""

from __future__ import annotations

import csv
from pathlib import Path

COLORS = {"high": "#315a91", "medium": "#dc9853", "low": "#c1c8d0"}
LABELS = {"high": "High · K8/V4", "medium": "Medium · K4/V4", "low": "Low · K4/V2"}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))
