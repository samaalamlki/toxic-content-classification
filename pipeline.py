import numpy as np


class Pipeline:
    def __init__(self, model, vectorizer, encoder, cleaner):
        self.model = model
        self.vectorizer = vectorizer
        self.encoder = encoder
        self.cleaner = cleaner

    def predict(self, text):
        clean_text = self.cleaner.clean_text(text)

        text_vector = self.vectorizer([clean_text])

        prediction = self.model.predict(text_vector, verbose=0)

        class_index = np.argmax(prediction, axis=1)[0]
        class_name = self.encoder.inverse_transform([class_index])[0]

        print("Input:", text)
        print("Clean text:", clean_text)
        print("Prediction:", class_name)

        return class_name