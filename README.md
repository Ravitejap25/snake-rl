# Snake RL

[![CI](https://github.com/Ravitejap25/snake-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/Ravitejap25/snake-rl/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-orange)](https://stable-baselines3.readthedocs.io/)
[![Gymnasium](https://img.shields.io/badge/env-Gymnasium-blue)](https://gymnasium.farama.org/)

A deep reinforcement learning agent that learns to play Snake from scratch — no hand-coded strategy, just reward signal. Inspired by [linyiLYi/snake-ai](https://github.com/linyiLYi/snake-ai), built independently with a Gymnasium-standard environment, two observation modes (compact vector for an MLP policy, grid image for a CNN policy), and DQN/PPO training via Stable-Baselines3.

## Why this project

Most of my other projects are LLM/agentic AI systems. This one is classical deep RL — training a policy purely from trial-and-error reward signal, no language model involved — to round out that side of the skill set with a genuine, runnable implementation rather than a toy.

## Design: game logic is separate from Gym and rendering

The core game rules (`snake_env/snake_game.py`) have **zero dependency on pygame or gymnasium** — they're pure Python/NumPy. Gym integration (`gym_env.py`) and rendering (`renderer.py`) are thin wrappers on top. This isn't just tidiness: it means the actual rules of the game — collision detection, food spawning, the tail-vacate edge case — are unit-testable in plain CI with no display and no heavy ML dependencies. All 11 game-logic tests run in a few seconds with nothing but NumPy installed.

```mermaid
flowchart LR
    A[snake_game.py<br/>pure Python/NumPy] --> B[gym_env.py<br/>Gymnasium wrapper]
    A --> C[renderer.py<br/>pygame]
    B --> D[Stable-Baselines3<br/>DQN / PPO]
    B --> C
```

## Two observation modes, matching two agent variants

| Mode | Observation | Policy |
|---|---|---|
| `mlp` | 11-feature vector: danger straight/left/right, current direction (one-hot), food direction relative to head | `MlpPolicy` |
| `cnn` | `(grid_size, grid_size, 3)` uint8 image: snake body / head / food as separate channels | `CnnPolicy` |

## Reward shaping

- **+10** for eating food, **-10** for dying (wall or self collision)
- **+1 / -1** for moving closer to / farther from food each step — this distance-based shaping is what makes early training tractable; without it, food is a needle-in-a-haystack sparse reward that random exploration rarely finds on anything but a tiny grid
- Episodes end automatically if the snake goes too long without eating (prevents an agent from looping forever without progress)
- Moving into the current tail cell is legal (it vacates that step) — a real Snake rule, verified explicitly in the test suite

## Getting Started

```bash
git clone https://github.com/Ravitejap25/snake-rl.git
cd snake-rl
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Play it yourself first (sanity check)
```bash
python scripts/play_human.py
```
Arrow keys to move.

### Train an agent
```bash
python scripts/train.py --algo dqn --obs-mode mlp --timesteps 200000
```
```bash
python scripts/train.py --algo ppo --obs-mode cnn --timesteps 500000
```
CNN training is significantly slower per step but can learn more spatially general strategies. Checkpoints save periodically to `models/<run_name>/`.

### Watch training progress live
```bash
tensorboard --logdir=logs/
```
Open `http://localhost:6006`.

### Watch a trained agent play
```bash
python scripts/watch_agent.py --model models/dqn_mlp/final_model.zip --obs-mode mlp
```

### Run tests
```bash
pytest tests/test_snake_game.py -v   # fast, numpy only
pytest tests/test_gym_env.py -v      # needs gymnasium installed
```

## How this differs from the reference project

[linyiLYi/snake-ai](https://github.com/linyiLYi/snake-ai) is the inspiration and uses a similar Pygame + Gym + Stable-Baselines3 stack. This implementation is independently written, with a different emphasis: strict separation between game rules and I/O (rendering/Gym), a Gymnasium (not legacy Gym) API, and a from-scratch reward shaping design rather than a port of the original.

## Tech Stack

Gymnasium · Stable-Baselines3 · PyTorch · Pygame · TensorBoard

## License

MIT
