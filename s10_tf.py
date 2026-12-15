import numpy as np
import tensorflow as tf

tf.keras.utils.set_random_seed(0)

# ---- synthetic 3-class data (instead of a download) ----
rng = np.random.default_rng(0)
n, d, k = 3000, 20, 3
centers = rng.normal(0, 2.0, (k, d))
labels = rng.integers(0, k, n)
X = (centers[labels] + rng.normal(0, 1.5, (n, d))).astype("float32")
Y = tf.keras.utils.to_categorical(labels, k)

def make_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input((d,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(k, activation="softmax"),
    ])

# ---- 1) the optimizer is chosen in compile() ----
optimizers = {
    "Adam":     lambda: tf.keras.optimizers.Adam(learning_rate=0.001),
    "SGD+mom":  lambda: tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "RMSprop":  lambda: tf.keras.optimizers.RMSprop(learning_rate=0.001),
    "SGD":      lambda: tf.keras.optimizers.SGD(learning_rate=0.01),
}
for name, make_opt in optimizers.items():
    tf.keras.utils.set_random_seed(0)
    model = make_model()
    model.compile(optimizer=make_opt(), loss="categorical_crossentropy", metrics=["accuracy"])
    h = model.fit(X, Y, epochs=5, batch_size=32, validation_split=0.2, verbose=0)
    print(f"{name:<8} train_loss={h.history['loss'][-1]:.4f} "
          f"val_acc={h.history['val_accuracy'][-1]:.3f}")

# ---- 2) the same thing with a manual training loop ----
model = make_model()
opt = tf.keras.optimizers.Adam(learning_rate=0.001)
loss_fn = tf.keras.losses.CategoricalCrossentropy()
ds = tf.data.Dataset.from_tensor_slices((X, Y)).shuffle(n, seed=0).batch(32)
for epoch in range(3):
    for xb, yb in ds:
        with tf.GradientTape() as tape:
            loss = loss_fn(yb, model(xb, training=True))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
    print(f"manual loop epoch {epoch}: last batch loss = {float(loss):.4f}")

# ---- 3) our NumPy Adam vs Keras Adam on the same valley problem ----
from s02_gd import grad
from s07_adam import Adam
w_np = np.array([-4.0, 1.2]); mine = Adam(lr=0.05, eps=1e-8)
w_tf = tf.Variable(w_np.astype("float32"))
kopt = tf.keras.optimizers.Adam(learning_rate=0.05, epsilon=1e-8)
for _ in range(50):
    w_np = mine.step(w_np, grad(w_np))
    g = tf.constant(grad(w_tf.numpy()).astype("float32"))
    kopt.apply_gradients([(g, w_tf)])
print("NumPy Adam :", np.round(w_np, 5))
print("Keras Adam :", np.round(w_tf.numpy(), 5))
