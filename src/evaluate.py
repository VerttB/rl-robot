import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline import HeuristicAgent, NearestTargetAgent
from env import ENV_VERSION, RobotCollectorEnv


TRAIN_SEEDS = [42, 100, 2026, 777, 999]
EVALUATION_SEED_START = 10_000


def summarize_episodes(agent_name, records):
    frame = pd.DataFrame(records)
    total_steps = max(int(frame["length"].sum()), 1)
    evaluated_models = int(frame["training_seed"].nunique())
    return {
        "agent": agent_name,
        "evaluated_models": max(evaluated_models, 1),
        "episodes": len(frame),
        "mean_reward": frame["reward"].mean(),
        "std_reward": frame["reward"].std(ddof=0),
        "success_rate": 100.0 * frame["success"].mean(),
        "mean_length": frame["length"].mean(),
        "std_length": frame["length"].std(ddof=0),
        "mean_collisions": frame["collisions"].mean(),
        "collision_rate_per_step": (
            100.0 * frame["collisions"].sum() / total_steps
        ),
        "mean_recharges": frame["recharges"].mean(),
        "mean_final_battery": frame["final_battery"].mean(),
        "mean_objects_collected": frame["objects_collected"].mean(),
        "battery_failure_rate": 100.0 * frame["battery_depleted"].mean(),
        "truncation_rate": 100.0 * frame["truncated"].mean(),
    }


def evaluate_agent(
    agent_name,
    env,
    evaluation_seeds,
    model=None,
    heuristic_agent=None,
    training_seed=None,
):
    records = []

    for seed in evaluation_seeds:
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        terminated = False
        truncated = False
        episode_reward = 0.0
        steps = 0
        collisions = 0
        recharges = 0

        while not (terminated or truncated):
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
                action = int(np.asarray(action).item())
            elif heuristic_agent is not None:
                action = heuristic_agent.get_action()
            else:
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            collisions += int(info["collision"])
            recharges += int(info["recharged"])

        records.append(
            {
                "agent": agent_name,
                "training_seed": training_seed,
                "evaluation_seed": seed,
                "reward": episode_reward,
                "length": steps,
                "success": bool(info["is_success"]),
                "collisions": collisions,
                "recharges": recharges,
                "final_battery": max(env.battery, 0),
                "objects_collected": info["objects_collected"],
                "battery_depleted": bool(info["battery_depleted"]),
                "truncated": bool(truncated),
            }
        )

    return summarize_episodes(agent_name, records), records


def load_model(algorithm, path):
    model_class = PPO if algorithm == "ppo" else DQN
    return model_class.load(path)


def has_current_model_metadata(training_times, algorithm, seed):
    if training_times.empty or "environment_version" not in training_times:
        return False
    matching = training_times[
        (training_times["algorithm"] == algorithm)
        & (training_times["seed"].astype(int) == seed)
    ]
    return (
        not matching.empty
        and str(matching.iloc[-1]["environment_version"]) == ENV_VERSION
    )


def plot_learning_curves(scenario, total_timesteps=75_000):
    result_dir = os.path.join("results", scenario)
    model_dir = os.path.join("models", scenario)
    training_time_path = os.path.join(result_dir, "training_times.csv")
    training_times = (
        pd.read_csv(training_time_path)
        if os.path.exists(training_time_path)
        else pd.DataFrame()
    )
    expected_shape = RobotCollectorEnv(
        scenario=scenario
    ).observation_space.shape
    common_timesteps = np.linspace(0, total_timesteps, 100)
    colors = {"ppo": "blue", "dqn": "orange"}
    plt.figure(figsize=(10, 6))

    for algorithm in ("ppo", "dqn"):
        curves = []
        for seed in TRAIN_SEEDS:
            if not has_current_model_metadata(
                training_times, algorithm, seed
            ):
                continue
            model_path = os.path.join(
                model_dir, f"{algorithm}_seed_{seed}"
            )
            if not os.path.exists(model_path + ".zip"):
                continue
            model = load_model(algorithm, model_path)
            if model.observation_space.shape != expected_shape:
                continue
            path = os.path.join(
                result_dir, f"{algorithm}_seed_{seed}.monitor.csv"
            )
            if not os.path.exists(path):
                continue
            frame = pd.read_csv(path, skiprows=1)
            if frame.empty:
                continue
            frame["timesteps"] = frame["l"].cumsum()
            frame["smoothed_reward"] = frame["r"].rolling(
                window=min(20, len(frame)), min_periods=1
            ).mean()
            xp = frame["timesteps"].to_numpy()
            yp = frame["smoothed_reward"].to_numpy()
            valid = common_timesteps <= xp[-1]
            curve = np.full(common_timesteps.shape, np.nan)
            curve[valid] = np.interp(common_timesteps[valid], xp, yp)
            curves.append(curve)

        if curves:
            curves = np.asarray(curves)
            valid_columns = np.any(~np.isnan(curves), axis=0)
            x_values = common_timesteps[valid_columns]
            valid_curves = curves[:, valid_columns]
            mean = np.nanmean(valid_curves, axis=0)
            std = np.nanstd(valid_curves, axis=0)
            plt.plot(
                x_values,
                mean,
                color=colors[algorithm],
                label=algorithm.upper(),
            )
            plt.fill_between(
                x_values,
                mean - std,
                mean + std,
                color=colors[algorithm],
                alpha=0.15,
            )

    plt.title(f"Curvas de aprendizado — {scenario}")
    plt.xlabel("Passos de treinamento")
    plt.ylabel("Recompensa média suavizada")
    plt.grid(True, linestyle="--", alpha=0.6)
    handles, _ = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend()
    else:
        plt.text(
            0.5,
            0.5,
            "No compatible trained models yet",
            ha="center",
            va="center",
            transform=plt.gca().transAxes,
        )
    os.makedirs(result_dir, exist_ok=True)
    plt.savefig(
        os.path.join(result_dir, "learning_curves.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def evaluate_scenario(scenario, episodes=100, total_timesteps=75_000):
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    evaluation_seeds = list(
        range(EVALUATION_SEED_START, EVALUATION_SEED_START + episodes)
    )
    result_dir = os.path.join("results", scenario)
    model_dir = os.path.join("models", scenario)
    os.makedirs(result_dir, exist_ok=True)
    env = RobotCollectorEnv(scenario=scenario)
    results = []
    per_seed_results = []
    episode_records = []

    baseline_specs = [
        ("Random Baseline", None),
        ("Nearest Target Baseline", NearestTargetAgent(env)),
        ("Energy-aware Heuristic", HeuristicAgent(env)),
    ]
    for agent_name, baseline_agent in baseline_specs:
        summary, records = evaluate_agent(
            agent_name,
            env,
            evaluation_seeds,
            heuristic_agent=baseline_agent,
        )
        results.append(summary)
        per_seed_results.append(summary)
        episode_records.extend(records)

    training_time_path = os.path.join(result_dir, "training_times.csv")
    training_times = (
        pd.read_csv(training_time_path)
        if os.path.exists(training_time_path)
        else pd.DataFrame()
    )

    for algorithm in ("ppo", "dqn"):
        seed_summaries = []
        algorithm_records = []
        for seed in TRAIN_SEEDS:
            path = os.path.join(model_dir, f"{algorithm}_seed_{seed}")
            if not os.path.exists(path + ".zip"):
                continue
            if not has_current_model_metadata(
                training_times, algorithm, seed
            ):
                print(
                    f"Skipping model without environment version "
                    f"{ENV_VERSION}: {path}.zip. Retrain this model."
                )
                continue
            model = load_model(algorithm, path)
            if model.observation_space.shape != env.observation_space.shape:
                print(
                    f"Skipping incompatible model {path}.zip: expected "
                    f"observation {env.observation_space.shape}, found "
                    f"{model.observation_space.shape}. Retrain this model."
                )
                continue
            summary, records = evaluate_agent(
                algorithm.upper(),
                env,
                evaluation_seeds,
                model=model,
                training_seed=seed,
            )
            summary["training_seed"] = seed
            seed_summaries.append(summary)
            algorithm_records.extend(records)
        if seed_summaries:
            aggregate = summarize_episodes(
                f"{algorithm.upper()} - {len(seed_summaries)} seeds",
                algorithm_records,
            )
            if not training_times.empty:
                matching_times = training_times[
                    (training_times["algorithm"] == algorithm)
                    & (
                        training_times["environment_version"].astype(str)
                        == ENV_VERSION
                    )
                ]["duration_seconds"]
                aggregate["mean_training_seconds"] = matching_times.mean()
            results.append(aggregate)
            per_seed_results.extend(seed_summaries)
            episode_records.extend(algorithm_records)

    summary_frame = pd.DataFrame(results)
    summary_frame.to_csv(
        os.path.join(result_dir, "comparative_results.csv"), index=False
    )
    pd.DataFrame(per_seed_results).to_csv(
        os.path.join(result_dir, "per_seed_results.csv"), index=False
    )
    episode_frame = pd.DataFrame(episode_records)
    episode_frame.to_csv(
        os.path.join(result_dir, "episode_results.csv"), index=False
    )

    representative = []
    for _, group in episode_frame.groupby(
        ["agent", "training_seed"], dropna=False
    ):
        representative.append(group[group["success"]].head(3))
        representative.append(group[~group["success"]].head(3))
    pd.concat(representative, ignore_index=True).to_csv(
        os.path.join(result_dir, "representative_episodes.csv"),
        index=False,
    )

    print(summary_frame.to_string(index=False))
    plot_learning_curves(scenario, total_timesteps)
    env.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        choices=RobotCollectorEnv.SCENARIOS,
        default="random_all",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--timesteps", type=int, default=75_000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_scenario(args.scenario, args.episodes, args.timesteps)
