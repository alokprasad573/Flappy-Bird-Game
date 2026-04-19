import tensorflow as tf


class DQN(tf.keras.Model):
    def __init__(self, state_dim=12, action_dim=2, hidden_dim=256):
        super(DQN, self).__init__()
        self.dense1 = tf.keras.layers.Dense(hidden_dim, activation='relu')
        # Use linear activation (None) for the output layer to allow negative Q-values
        self.out = tf.keras.layers.Dense(action_dim, activation=None)
        
    def call(self, state):
        x = self.dense1(state)
        return self.out(x)