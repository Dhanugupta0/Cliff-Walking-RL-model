import numpy as np
import gymnasium as gym
import pickle

cliffEnv = gym.make("CliffWalking-v1")

q_table = np.zeros((cliffEnv.observation_space.n, cliffEnv.action_space.n))

# Parameters
EPSILON = 0.1
ALPHA = 0.1
GAMMA = 0.9
NUM_EPISODES = 500

def policy(state, explore=0.0):
    action = int(np.argmax(q_table[state]))
    if np.random.random() <= explore:
        action = int(np.random.randint(low=0, high=cliffEnv.action_space.n))
    return action

for episode in range(NUM_EPISODES):
    total_reward = 0
    episode_len = 0

    state, info = cliffEnv.reset()   # <-- new Gymnasium API
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = policy(state, EPSILON)
        next_state, reward, terminated, truncated, info = cliffEnv.step(action)
        next_action = policy(next_state)

        # SARSA update (keeping functionality same)
        q_table[state][action] += ALPHA * (
            reward + GAMMA * q_table[next_state][next_action] - q_table[state][action]
        )

        state = next_state
        total_reward += reward
        episode_len += 1

    print(f"Episode {episode}: reward = {total_reward}, length = {episode_len}")

cliffEnv.close()

with open("q_table.pkl", "wb") as f:
    pickle.dump(q_table, f)

print("Training done, Q-table saved")
