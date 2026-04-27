import tensorflow as tf


class Trainer:
    def __init__(self, epochs=20):
        self.epochs = epochs

    def train(self, model, train_data, test_data, class_weights=None):
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True
        )

        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )

        history = model.fit(
            train_data,
            validation_data=test_data,
            epochs=self.epochs,
            class_weight=class_weights,
            callbacks=[early_stop, reduce_lr]
        )

        model.save("toxic_lstm_model.keras")

        return history