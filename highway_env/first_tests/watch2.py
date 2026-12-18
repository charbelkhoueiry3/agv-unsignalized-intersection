# ============================================================
# 1. IMPORTS
# ============================================================
import argparse
import gymnasium as gym
import highway_env  # noqa: F401  (registers the intersection envs)
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import DQN

# ============================================================
# 2. SETTINGS FROM THE COMMAND LINE
# ============================================================
p = argparse.ArgumentParser()
p.add_argument("--model", default="dqn_intersection-v2_g0.95_lr0.0005_t250_s0")  # saved model name (no .zip)
p.add_argument("--episodes", type=int, default=5)       # how many episodes to run
p.add_argument("--record", action="store_true")         # save mp4 videos instead of opening a window
p.add_argument("--seed", type=int, default=1000)        # first scenario seed (same seed = same traffic)
args = p.parse_args()

ENV_ID = "intersection-v2"   # must match the version used for training

# ============================================================
# 3. CREATE THE ENVIRONMENT (window, or video recording)
# ============================================================
if args.record:
    env = gym.make(ENV_ID, render_mode="rgb_array")
    env = RecordVideo(env, video_folder="videos", episode_trigger=lambda e: True,
                      name_prefix=args.model)
    env.unwrapped.set_record_video_wrapper(env)   # records every simulation frame (smooth video)
else:
    env = gym.make(ENV_ID, render_mode="human")

# ============================================================
# 4. LOAD THE TRAINED MODEL
# ============================================================
model = DQN.load(args.model)

# ============================================================
# 5. RUN EPISODES WITH THE TRAINED AGENT
# ============================================================
for ep in range(args.episodes):
    obs, info = env.reset(seed=args.seed + ep)
    done, total_reward = False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)   # always pick the best action
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if not args.record:
            env.render()
        done = terminated or truncated
    crashed = bool(info.get("crashed", False))
    print(f"Episode {ep + 1}: reward {total_reward:.2f} | "
          f"{'CRASHED' if crashed else 'no crash'}")

env.close()
