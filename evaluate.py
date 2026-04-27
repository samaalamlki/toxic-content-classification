import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


class Evaluator:
    def evaluate(self, model, test_data, encoder):
        y_true = []
        y_pred = []

        for x_batch, y_batch in test_data:
            predictions = model.predict(x_batch, verbose=0)
            predictions = np.argmax(predictions, axis=1)

            y_true.extend(y_batch.numpy())
            y_pred.extend(predictions)

        print("Accuracy:", accuracy_score(y_true, y_pred))

        print("\nClassification Report:")
        print(classification_report(
            y_true,
            y_pred,
            target_names=encoder.classes_
        ))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_true, y_pred))