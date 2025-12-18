# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Custom reward function that consumes GSPO joint log-prob metadata."""

from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = ["gspo_joint_log_prob_reward"]


def gspo_joint_log_prob_reward(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict[str, Any]] = None,
    **_: Any,
) -> Dict[str, float]:
    """Return the joint log-prob (and per-token version) as the reward value."""

    if extra_info is None:
        raise ValueError(
            "GSPO log-prob reward requires `extra_info` injected by the trainer (missing extra_info)."
        )

    joint_log_prob = extra_info.get("gspo_joint_log_prob")
    per_token_value = extra_info.get("gspo_joint_log_prob_per_token")
    response_length = extra_info.get("gspo_response_length")

    if joint_log_prob is None and per_token_value is None:
        raise ValueError("Missing GSPO joint log-prob information in extra_info.")

    if per_token_value is None:
        if response_length is None or response_length <= 0:
            raise ValueError("Missing GSPO response length information in extra_info.")
        per_token_value = float(joint_log_prob) / float(response_length)
    else:
        per_token_value = float(per_token_value)

    tracked_joint_log_prob = joint_log_prob
    if tracked_joint_log_prob is None and response_length is not None:
        tracked_joint_log_prob = per_token_value * float(response_length)

    result: Dict[str, float] = {
        "score": per_token_value,
        "gspo_joint_log_prob": float(tracked_joint_log_prob)
        if tracked_joint_log_prob is not None
        else per_token_value,
        "gspo_joint_log_prob_per_token": per_token_value,
    }

    if response_length is not None:
        result["gspo_response_length"] = float(response_length)

    return result
