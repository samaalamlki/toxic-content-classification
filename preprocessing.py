import re
import pandas as pd
import tensorflow as tf
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight


class Preprocessing:
    def __init__(self, file_path):
        self.file_path = file_path
        self.encoder = LabelEncoder()

        self.vectorizer = tf.keras.layers.TextVectorization(
            max_tokens=20000,
            output_sequence_length=200,
            output_mode="int"
        )

    def clean_text(self, text):
        text = str(text).lower()

        text = text.replace("\u2018", "'")
        text = text.replace("\u2019", "'")
        text = text.replace("\u201c", '"')
        text = text.replace("\u201d", '"')
        text = text.replace("\uff1f", "?")

        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"\S+@\S+", " ", text)

        text = text.replace("&", " and ")
        text = text.replace("-", " ")

        text = re.sub(r"[^a-z0-9\s']", " ", text)

        text = re.sub(r"\s+", " ", text).strip()

        return text

    def prepare_data(self):
        df = pd.read_excel(self.file_path)

        df["Toxic Category"] = df["Toxic Category"].astype(str).str.strip()
        df["Toxic Category"] = df["Toxic Category"].replace({"unsafe": "Unsafe"})

        df["text"] = df["query"].astype(str) + " " + df["image descriptions"].astype(str)

        df["clean_text"] = df["text"].apply(self.clean_text)

        df = df[df["clean_text"].str.len() > 0]

        X = df["clean_text"].values
        y = self.encoder.fit_transform(df["Toxic Category"])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.vectorizer.adapt(X_train)

        X_train = self.vectorizer(X_train)
        X_test = self.vectorizer(X_test)

        train_data = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_data = train_data.shuffle(2000).batch(32).prefetch(tf.data.AUTOTUNE)

        test_data = tf.data.Dataset.from_tensor_slices((X_test, y_test))
        test_data = test_data.batch(32).prefetch(tf.data.AUTOTUNE)

        weights = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_train),
            y=y_train
        )

        class_weights = dict(enumerate(weights))

        return train_data, test_data, self.vectorizer, self.encoder, class_weights