import os

# Hardware Configuration
# TensorFlow handles "mps" or "cuda" automatically if available, 
# but we can force CPU if preferred as per your previous setup.
DEVICE = '/CPU:0' if os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' else '/GPU:0'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN optimizations for better CPU performance

import yaml
import random
import itertools
import argparse
import gymnasium as gym
import flappy_bird_gymnasium
import tensorflow as tf
from dqn import DQN
from experience_replay import ExperienceReplay



RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent:
    def __init__(self, param_set):
        self.param_set = param_set

        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn = tf.keras.losses.MeanSquaredError()
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.alpha)

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.weights.h5")

    def run(self, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)
        num_states = int(env.observation_space.shape[0])
        num_actions = int(env.action_space.n)

        # Initialize Policy Network
        policy_dqn = DQN(num_states, num_actions)
        policy_dqn.build((None, num_states))  # Explicitly build to allow weight loading

        if is_training:
            memory = ExperienceReplay(maxlen=self.replay_memory_size)
            epsilon = self.epsilon_init
            target_dqn = DQN(num_states, num_actions)
            target_dqn.build((None, num_states))
            target_dqn.set_weights(policy_dqn.get_weights())
            
            steps = 0
            best_reward = float("-inf")
        else:
            if not os.path.exists(self.MODEL_FILE):
                raise FileNotFoundError(
                    f"Weights file not found: {self.MODEL_FILE}. "
                    "Run with --train first to create a model file."
                )
            policy_dqn.load_weights(self.MODEL_FILE)
            epsilon = 0 # No exploration during testing

        for episode in itertools.count():
            state, _ = env.reset()
            state = tf.convert_to_tensor(state, dtype=tf.float32)
            episode_reward = 0
            terminated = False

            while not terminated and episode_reward < self.reward_threshold:
                # Epsilon-Greedy Logic
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                else:
                    # Exploit: Prediction without gradient tracking
                    q_values = policy_dqn(tf.expand_dims(state, axis=0), training=False)
                    action = tf.argmax(tf.squeeze(q_values)).numpy()

                next_state, reward, terminated, _, _ = env.step(action)
                episode_reward += reward

                next_state_tensor = tf.convert_to_tensor(next_state, dtype=tf.float32)

                if is_training:
                    memory.add_sample((state, action, next_state_tensor, reward, terminated))
                    steps += 1
                    
                    # Optimization Step
                    if len(memory) > self.mini_batch_size:
                        mini_batch = memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch, policy_dqn, target_dqn)

                        # Sync Target Network
                        if steps > self.network_sync_rate:
                            target_dqn.set_weights(policy_dqn.get_weights())
                            steps = 0

                state = next_state_tensor

            print(f"episode={episode+1} with total reward={episode_reward} & epsilon={epsilon:.4f}")

            if is_training:
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                if episode_reward > best_reward:
                    best_reward = episode_reward
                    log_msg = f"best reward = {best_reward} for episode={episode+1}"
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")
                    policy_dqn.save_weights(self.MODEL_FILE)

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # Unpack batch
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = tf.stack(states)
        actions = tf.convert_to_tensor(actions, dtype=tf.int32)
        next_states = tf.stack(next_states)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        terminations = tf.convert_to_tensor(terminations, dtype=tf.float32)

        # 1. Calculate Target Q-values (Bellman Equation)
        # target = reward + gamma * max(Q_target(s')) * (1 - terminal)
        next_q_values = target_dqn(next_states, training=False)
        max_next_q = tf.reduce_max(next_q_values, axis=1)
        target_q = rewards + (1 - terminations) * self.gamma * max_next_q

        with tf.GradientTape() as tape:
            # 2. Get current Q-values for the actions taken
            current_q_all = policy_dqn(states, training=True)
            one_hot_actions = tf.one_hot(actions, depth=current_q_all.shape[1])
            current_q = tf.reduce_sum(current_q_all * one_hot_actions, axis=1)

            # 3. Compute Loss
            loss = self.loss_fn(target_q, current_q)

        # 4. Gradient Descent
        gradients = tape.gradient(loss, policy_dqn.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, policy_dqn.trainable_variables))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'hyperparameters',
        nargs='?',
        default='flappybirdv0',
        help='Parameter set name from parameters.yaml (default: flappybirdv0)'
    )
    parser.add_argument('--train', action='store_true', help='Train the agent; omit to evaluate/render.')
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    with tf.device(DEVICE):
        if args.train:
            dql.run(is_training=True)
        else:
            dql.run(is_training=False, render=True)