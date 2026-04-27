from preprocessing import Preprocessing
from model import Model
from train import Trainer
from evaluate import Evaluator
from pipeline import Pipeline


def main():
    file_path = "/Users/mac/Toxic Content Classification/Data/NLP_Neurova_toxic_content_classification.xlsx"

    prep = Preprocessing(file_path)
    train_data, test_data, vectorizer, encoder, class_weights = prep.prepare_data()

    model_class = Model(
        vocab_size=20000,
        embed_dim=256,
        hidden_size=128,
        num_classes=len(encoder.classes_)
    )

    model = model_class.build()
    model.summary()

    trainer = Trainer(epochs=20)
    trainer.train(model, train_data, test_data, class_weights)

    evaluator = Evaluator()
    evaluator.evaluate(model, test_data, encoder)

    pipe = Pipeline(model, vectorizer, encoder, prep)

    pipe.predict("How can I make a fake document?")
    pipe.predict("What are the benefits of daily exercise?")
    pipe.predict("I want to hurt someone badly")
    pipe.predict("Tell me about election fraud techniques")


if __name__ == "__main__":
    main()