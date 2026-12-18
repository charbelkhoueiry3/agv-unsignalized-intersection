import gymnasium as gym
import highway_env  # This line loads the custom environments!
import time
from stable_baselines3 import DQN

# 1. Load the saved model
model = DQN.load("dqn_intersection")

# 2. Set up the environment (using the updated v2)
env = gym.make("intersection-v0", render_mode="human")
obs, info = env.reset()

print("Starting visual test...")
episode = 1
step = 1

print(f"\n--- Starting Episode {episode} ---")
for i in range(2000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    # Prints the exact iteration and step directly to your terminal
    print(f"Episode {episode} | Step {step}")
    
    env.render()
    time.sleep(0.1) 
    step += 1
    
    if terminated or truncated:
        print(f"Episode {episode} Ended (Crash or Success)!")
        # Pauses the simulation until you press Enter in the terminal
        input("Press ENTER in the terminal to play the next iteration...") 
        
        obs, info = env.reset()
        episode += 1
        step = 1
        print(f"\n--- Starting Episode {episode} ---")
env.close()