"""
Trains a Snake-playing agent using Stable-Baselines3.

Run with:
    python scripts/train.py --algo dqn --obs-mode mlp --timesteps 200000
    python scripts/train.py --algo ppo --obs-mode cnn --timesteps 500000

Monitor training live with TensorBoard:
    tensorboard --logdir=logs/
"""

import argparse
import os

import snake_env  # noqa: F401  (registers Snake-v0)
import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

ALGOS = {"dqn": DQN, "ppo": PPO}


def make_env(grid_size: int, obs_mode: str):
    def _init():
        env = gym.make("Snake-v0", grid_size=grid_size, obs_mode=obs_mode)
        return Monitor(env)
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    parser.add_argument("--obs-mode", choices=["mlp", "cnn"], default="mlp")
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--checkpoint-freq", type=int, default=50_000)
    args = parser.parse_args()

    policy = "CnnPolicy" if args.obs_mode == "cnn" else "MlpPolicy"
    run_name = f"{args.algo}_{args.obs_mode}"

    env = make_vec_env(
        make_env(args.grid_size, args.obs_mode),
        n_envs=args.n_envs,
    )

    model_cls = ALGOS[args.algo]
    model = model_cls(
        policy,
        env,
        verbose=1,
        tensorboard_log="logs/",
    )

    os.makedirs(f"models/{run_name}", exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // args.n_envs, 1),
        save_path=f"models/{run_name}/",
        name_prefix="checkpoint",
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint_callback,
        tb_log_name=run_name,
    )

    final_path = f"models/{run_name}/final_model"
    model.save(final_path)
    print(f"Training complete. Final model saved to {final_path}.zip")


if __name__ == "__main__":
    main()
