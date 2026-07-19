import os
import sys

import numpy as np


sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
)

from env import RobotCollectorEnv
from evaluate import evaluate_agent


class ArrayActionModel:
    def predict(self, observation, deterministic=True):
        return np.array([6]), None


def test_evaluate_agent_converts_model_action_to_scalar_integer():
    env = RobotCollectorEnv(
        max_battery=2,
        num_targets=1,
        num_obstacles=0,
        require_recharge=False,
    )

    summary, records = evaluate_agent(
        "Array model",
        env,
        [10_000, 10_001],
        model=ArrayActionModel(),
        training_seed=42,
    )

    assert summary["episodes"] == 2
    assert summary["battery_failure_rate"] == 100.0
    assert len(records) == 2
    assert all(record["length"] == 2 for record in records)
