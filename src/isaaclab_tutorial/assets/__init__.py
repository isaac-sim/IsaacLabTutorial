# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paths for tracked tutorial assets."""

from pathlib import Path

ASSET_ROOT = Path(__file__).parent
VIAL_USD = ASSET_ROOT / "workshop" / "vial.usda"
VIAL_LABELED_USD = ASSET_ROOT / "workshop" / "vial_labeled.usda"
RACK_USD = ASSET_ROOT / "workshop" / "rack.usda"
DESK_USD = ASSET_ROOT / "workshop" / "desk.usda"
RESET_DATASET = ASSET_ROOT / "reset_poses.pt"
# Independently pin the reviewed training and acceptance starts, including their metadata.
RESET_DATASET_SHA256 = "388771453ab7e4128ac1bb8410583bac62119324b7290110c22501edd43bbac5"


def validate_assets() -> list[str]:
    """Return missing local asset dependencies without requiring a USD runtime."""
    return [str(path) for path in (VIAL_USD, VIAL_LABELED_USD, RACK_USD, DESK_USD, RESET_DATASET) if not path.is_file()]
