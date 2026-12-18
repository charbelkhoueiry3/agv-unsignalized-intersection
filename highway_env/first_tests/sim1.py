import gymnasium as gym
import highway_env
from stable_baselines3 import DQN

# 1. Create the Environment
env = gym.make("intersection-v0", render_mode="rgb_array")
# i will use v2 next time instead of v0

# 2. Initialize the RL Algorithm
model = DQN('MlpPolicy', env,
            policy_kwargs=dict(net_arch=[256, 256]),
            learning_rate=5e-4,
            buffer_size=15000,
            learning_starts=200,
            batch_size=32,
            gamma=0.8,
            train_freq=1,
            gradient_steps=1,
            target_update_interval=50,
            verbose=1,
            tensorboard_log="logs/")

# 3. Train the Agent
print("Starting training...")
model.learn(total_timesteps=20000)
print("Training finished!")

# 4. Save the model
model.save("dqn_intersection")

# 5. Test and Render the trained agent visually
env = gym.make("intersection-v0", render_mode="human")
obs, info = env.reset()

for i in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    env.render()
    
    if terminated or truncated:
        obs, info = env.reset()

env.close()