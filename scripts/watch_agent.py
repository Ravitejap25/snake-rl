"""
Loads a trained model and renders it playing Snake so you can watch its
behavior. Also reports average score across episodes.

Run with:
    python scripts/watch_agent.py --model models/dqn_mlp/final_model.zip --obs-mode mlp
"""

import argparse
import time

import snake_env  # noqa: F401
import gymnasium as gym
from stable_baselines3 import DQN, PPO

ALGOS = {"dqn": DQN, "ppo": PPO}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to a saved .zip model")
    parser.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    parser.add_argument("--obs-mode", choices=["mlp", "cnn"], default="mlp")
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    env = gym.make("Snake-v0", grid_size=args.grid_size, obs_mode=args.obs_mode, render_mode="human")
    model = ALGOS[args.algo].load(args.model)

    scores = []
    for episode in range(args.episodes):
        obs, info = env.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            time.sleep(0.03)
        scores.append(info["score"])
        print(f"Episode {episode + 1}: score = {info['score']}")

    print(f"\nAverage score over {args.episodes} episodes: {sum(scores) / len(scores):.2f}")
    env.close()


if __name__ == "__main__":
    main()
