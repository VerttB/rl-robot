import argparse
import csv
import os
import time

from stable_baselines3 import DQN, PPO

from baseline import HeuristicAgent, NearestTargetAgent
from env import ENV_VERSION, RobotCollectorEnv


ACTION_NAMES = [
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "COLLECT",
    "RECHARGE",
    "WAIT",
]


def model_has_current_environment_version(
    scenario, agent_type, model_seed
):
    metadata_path = os.path.join(
        "results", scenario, "training_times.csv"
    )
    if not os.path.exists(metadata_path):
        return False
    with open(metadata_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return any(
        row.get("algorithm") == agent_type
        and int(row.get("seed", -1)) == model_seed
        and row.get("environment_version") == ENV_VERSION
        for row in rows
    )


def load_agent(agent_type, env, scenario, model_seed):
    if agent_type == "heuristic":
        return HeuristicAgent(env)
    if agent_type == "nearest":
        return NearestTargetAgent(env)
    if agent_type == "random":
        return None

    model_path = os.path.join(
        "models", scenario, f"{agent_type}_seed_{model_seed}"
    )
    if not os.path.exists(model_path + ".zip"):
        raise FileNotFoundError(
            f"Model not found: {model_path}.zip. Train it with "
            f"'python src/train.py --scenario {scenario}'."
        )
    if not model_has_current_environment_version(
        scenario, agent_type, model_seed
    ):
        raise ValueError(
            f"Model {model_path}.zip was trained with an older environment. "
            "Retrain it with the current code."
        )
    model_class = PPO if agent_type == "ppo" else DQN
    model = model_class.load(model_path)
    if model.observation_space.shape != env.observation_space.shape:
        raise ValueError(
            f"Incompatible model observation {model.observation_space.shape}; "
            f"the current environment uses {env.observation_space.shape}. "
            "Retrain the model with the current code."
        )
    return model


def run_visualization(
    agent_type,
    scenario="random_all",
    evaluation_seed=2026,
    model_seed=2026,
    delay=0.25,
    text_mode=False,
):
    render_mode = "ansi" if text_mode else "human"
    env = RobotCollectorEnv(scenario=scenario, render_mode=render_mode)
    env.action_space.seed(evaluation_seed)
    obs, _ = env.reset(seed=evaluation_seed)
    agent = load_agent(agent_type, env, scenario, model_seed)
    terminated = False
    truncated = False
    total_reward = 0.0
    recharge_count = 0

    try:
        while not (terminated or truncated):
            if text_mode:
                print(env.render())
            else:
                env.render()

            if agent_type in {"ppo", "dqn"}:
                action, _ = agent.predict(obs, deterministic=True)
                action = int(action)
            elif agent is not None:
                action = agent.get_action()
            else:
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            recharge_count += int(info["recharged"])
            print(
                f"Step {env.steps_taken:03d} | {ACTION_NAMES[action]:8s} | "
                f"reward={reward:7.2f} | battery={env.battery:02d} | "
                f"targets={info['active_targets']}"
            )
            if delay > 0:
                time.sleep(delay)

        if text_mode:
            print(env.render())
        else:
            env.render()
            time.sleep(max(delay, 1.0))
        outcome = (
            "SUCCESS"
            if info["is_success"]
            else "BATTERY FAILURE"
            if info["battery_depleted"]
            else "TIME LIMIT"
        )
        print(
            f"{outcome} | total_reward={total_reward:.2f} | "
            f"steps={env.steps_taken} | recharges={recharge_count}"
        )
    finally:
        env.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visual demonstration of the Robot Collector environment."
    )
    parser.add_argument(
        "--agent",
        choices=["random", "nearest", "heuristic", "ppo", "dqn"],
        default="heuristic",
    )
    parser.add_argument(
        "--scenario",
        choices=RobotCollectorEnv.SCENARIOS,
        default="random_all",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model-seed", type=int, default=2026)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument(
        "--text",
        action="store_true",
        help="Use terminal rendering instead of the PyGame window.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_visualization(
        args.agent,
        scenario=args.scenario,
        evaluation_seed=args.seed,
        model_seed=args.model_seed,
        delay=args.delay,
        text_mode=args.text,
    )
