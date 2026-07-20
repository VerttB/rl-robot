import argparse
import csv
import os
import time

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from env import ENV_VERSION, RobotCollectorEnv


SEEDS = [42, 100, 2026, 777, 999]


def save_training_metadata(
    result_dir, scenario, algorithm, seed, timesteps, duration
):
    path = os.path.join(result_dir, "training_times.csv")
    fieldnames = [
        "scenario",
        "algorithm",
        "seed",
        "timesteps",
        "duration_seconds",
        "environment_version",
    ]
    rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    rows = [
        row
        for row in rows
        if not (
            row["algorithm"] == algorithm
            and int(row["seed"]) == seed
        )
    ]
    rows.append(
        {
            "scenario": scenario,
            "algorithm": algorithm,
            "seed": seed,
            "timesteps": timesteps,
            "duration_seconds": f"{duration:.6f}",
            "environment_version": ENV_VERSION,
        }
    )
    rows = [
        {field: row.get(field, "") for field in fieldnames} for row in rows
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_agents(
    scenario="random_all",
    total_timesteps=75_000,
    algorithms=("ppo", "dqn"),
    seeds=SEEDS,
):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    model_dir = os.path.join("models", scenario)
    result_dir = os.path.join("results", scenario)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    for algorithm in algorithms:
        print(f"=== Treinamento {algorithm.upper()} | {scenario} ===")
        for seed in seeds:
            set_random_seed(seed)
            raw_env = RobotCollectorEnv(scenario=scenario)
            raw_env.reset(seed=seed)
            monitor_path = os.path.join(
                result_dir, f"{algorithm}_seed_{seed}"
            )
            env = Monitor(raw_env, monitor_path)

            if algorithm == "ppo":
                model = PPO(
                    "MlpPolicy",
                    env,
                    verbose=0,
                    learning_rate=3e-4,
                    policy_kwargs={
                        "net_arch": {"pi": [128, 128], "vf": [128, 128]}
                    },
                    n_steps=1024,
                    batch_size=64,
                    gamma=0.99,
                    ent_coef=0.01,
                    seed=seed,
                )
            else:
                model = DQN(
                    "MlpPolicy",
                    env,
                    verbose=0,
                    learning_rate=1e-3,
                    policy_kwargs={"net_arch": [128, 128]},
                    buffer_size=30_000,
                    learning_starts=1_000,
                    batch_size=64,
                    gamma=0.99,
                    exploration_fraction=0.5,
                    exploration_final_eps=0.05,
                    target_update_interval=500,
                    train_freq=4,
                    seed=seed,
                )

            start = time.time()
            model.learn(total_timesteps=total_timesteps)
            duration = time.time() - start
            model.save(
                os.path.join(model_dir, f"{algorithm}_seed_{seed}")
            )
            save_training_metadata(
                result_dir,
                scenario,
                algorithm,
                seed,
                total_timesteps,
                duration,
            )
            env.close()
            print(f"Seed {seed}: {duration:.1f}s")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        choices=RobotCollectorEnv.SCENARIOS,
        default="random_all",
    )
    parser.add_argument("--timesteps", type=int, default=75_000)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["ppo", "dqn"],
        default=["ppo", "dqn"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_agents(
        args.scenario,
        args.timesteps,
        algorithms=args.algorithms,
        seeds=args.seeds,
    )
