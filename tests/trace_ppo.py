import os
import sys


sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
)

from visualize import run_visualization


if __name__ == "__main__":
    run_visualization(
        "ppo",
        scenario="fixed",
        evaluation_seed=10_000,
        model_seed=42,
        delay=0.0,
        text_mode=True,
    )
