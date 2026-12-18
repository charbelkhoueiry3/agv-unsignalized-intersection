# ============================================================
# 1. IMPORTS
# ============================================================
import argparse
import gymnasium as gym
import highway_env  # noqa: F401  (registers the intersection envs)
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

# ============================================================
# 2. SETTINGS FROM THE COMMAND LINE (change these per run)
# ============================================================
p = argparse.ArgumentParser()
p.add_argument("--gamma", type=float, default=0.95)   # how far ahead the agent cares
p.add_argument("--lr", type=float, default=5e-4)      # learning rate (step size)
p.add_argument("--target", type=int, default=250)     # how often the target network updates
p.add_argument("--seed", type=int, default=0)         # random starting point of the run
p.add_argument("--steps", type=int, default=100_000)  # total training steps
p.add_argument("--device", default="cpu")             # "cpu" or "cuda" (GPU)
p.add_argument("--threads", type=int, default=2)      # CPU threads this run may use
args = p.parse_args()

# ============================================================
# 3. COMPUTER LOAD LIMIT
# ============================================================
torch.set_num_threads(args.threads)  # stops parallel runs from fighting over the CPU

# ============================================================
# 4. RUN NAME (used for saved model and TensorBoard logs)
# ============================================================
ENV_ID = "intersection-v2"
RUN = f"g{args.gamma}_lr{args.lr}_t{args.target}_s{args.seed}"

# ============================================================
# 5. CREATE THE ENVIRONMENT
# ============================================================
env = Monitor(gym.make(ENV_ID))  # Monitor records episode reward and length for the logs
print("Action space:", env.action_space)            # check how many actions exist
print("Observation space:", env.observation_space)  # check the sensor matrix shape

# ============================================================
# 6. CREATE THE DQN MODEL (hyperparameters live here)
# ============================================================
model = DQN(
    "MlpPolicy", env,
    policy_kwargs=dict(net_arch=[256, 256]),  # network size: 2 hidden layers x 256 neurons
    learning_rate=args.lr,                    # weight update step size
    buffer_size=100_000,                      # replay memory: last 100k experiences
    learning_starts=1000,                     # collect this many steps before learning
    batch_size=64,                            # experiences sampled per update
    gamma=args.gamma,                         # discount factor (future vs immediate reward)
    train_freq=1,                             # update the network every step
    gradient_steps=1,                         # one weight update each time
    target_update_interval=args.target,       # copy weights to target network this often
    exploration_fraction=0.3,                 # random actions during the first 30% of training
    exploration_final_eps=0.05,               # keep 5% random actions after that
    verbose=1,
    tensorboard_log="logs/",
    seed=args.seed,
    device=args.device,
)

# ============================================================
# 7. TRAIN
# ============================================================
model.learn(total_timesteps=args.steps, tb_log_name=f"{ENV_ID}_{RUN}")

# ============================================================
# 8. SAVE THE MODEL
# ============================================================
model.save(f"dqn_{ENV_ID}_{RUN}")

# ============================================================
# 9. EVALUATE (100 episodes, no rendering, no random exploration)
# ============================================================
eval_env = gym.make(ENV_ID)
n_episodes, crashes, timeouts, total_reward = 100, 0, 0, 0.0

for ep in range(n_episodes):
    obs, info = eval_env.reset(seed=1000 + ep)  # same 100 scenarios for every run
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)  # always pick best action
        obs, reward, terminated, truncated, info = eval_env.step(action)
        total_reward += reward
        done = terminated or truncated
    crashes += int(bool(info.get("crashed", False)))                       # ended in a crash
    timeouts += int(truncated and not info.get("crashed", False))          # survived to time limit

# ============================================================
# 10. PRINT RESULTS (copy this line into your results table)
# ============================================================
print(f"RESULT {RUN} | crash rate {crashes / n_episodes:.2%} | "
      f"survived {timeouts / n_episodes:.2%} | mean reward {total_reward / n_episodes:.2f}")
eval_env.close()