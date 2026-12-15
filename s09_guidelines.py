import tensorflow as tf

# 1) learning-rate schedule: start with a larger alpha, decay it over time
sched = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=1e-3, decay_steps=1000, decay_rate=0.5)
for step in (0, 500, 1000, 2000):
    print(f"step {step:>5}: alpha = {float(sched(step)):.6f}")

# 2) typical default hyper-parameters, written out explicitly
adam = tf.keras.optimizers.Adam(learning_rate=sched, beta_1=0.9, beta_2=0.999, epsilon=1e-7)
sgd  = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)

# 3) gradient clipping is an optimizer argument too
clipped = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
print(type(adam).__name__, type(sgd).__name__, type(clipped).__name__)
