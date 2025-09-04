import gymnasium as gym
import numpy as np
import pickle
cliffEnv = gym.make("CliffWalking-v1")

q_table = np.zeros((cliffEnv.observation_space.n, cliffEnv.action_space.n))

def policy(state, explore=0.0):
    if np.random.random() <= explore:
        return np.random.randint(cliffEnv.action_space.n)
    else:
        return int(np.argmax(q_table[state]))

# Parameters
EPSILON = 0.1
ALPHA = 0.1
GAMMA = 0.9
NUM_EPISODES = 500

for episode in range(NUM_EPISODES):
    total_reward = 0
    episode_len = 0

    state, info = cliffEnv.reset()
    action = policy(state, EPSILON)

    terminated = False
    truncated = False

    while not (terminated or truncated):
        next_state, reward, terminated, truncated, info = cliffEnv.step(action)
        next_action = policy(next_state, EPSILON)

        # SARSA update
        q_table[state, action] += ALPHA * (
            reward + GAMMA * q_table[next_state, next_action] - q_table[state, action]
        )

        state, action = next_state, next_action
        total_reward += reward
        episode_len += 1

    print(f"Episode {episode}: reward = {total_reward}, length = {episode_len}")

cliffEnv.close()

with open("sarsa_q_table.pkl","wb") as f:
    pickle.dump(q_table,f)

print("training done, Q_table saved")