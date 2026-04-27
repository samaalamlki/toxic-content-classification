import tensorflow as tf


class Model:
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def build(self):
        model = tf.keras.Sequential()

        model.add(tf.keras.layers.Embedding(
            input_dim=self.vocab_size,
            output_dim=self.embed_dim,
            mask_zero=True
        ))

        model.add(tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(self.hidden_size, return_sequences=True)
        ))
        model.add(tf.keras.layers.Dropout(0.3))

        model.add(tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(self.hidden_size // 2)
        ))
        model.add(tf.keras.layers.Dropout(0.3))

        model.add(tf.keras.layers.Dense(128, activation="relu"))
        model.add(tf.keras.layers.Dropout(0.3))

        model.add(tf.keras.layers.Dense(64, activation="relu"))
        model.add(tf.keras.layers.Dropout(0.2))

        model.add(tf.keras.layers.Dense(self.num_classes, activation="softmax"))

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        return model