import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from gensim.models import KeyedVectors
from datasets import load_dataset
import matplotlib.pyplot as plt
from wikipedia2vec import Wikipedia2Vec


def generate_document_embeddings(data, wikipedia2vec_model):
    print("Generating document embeddings...")
    embeddings = []
    vector_size = wikipedia2vec_model.get_word_vector("example").shape[0]  # use a sample word to get vector size
    for text in data["text"]:
        words = text.split()
        word_vectors = []
        for word in words:
            try:
                word_vector = wikipedia2vec_model.get_word_vector(word)  # get vector if available
                word_vectors.append(word_vector)
            except KeyError:  # skip words not in the model vocabulary
                continue
        if word_vectors:
            document_vector = np.mean(word_vectors, axis=0)  # average the word embeddings
        else:
            document_vector = np.zeros(vector_size)  # use zero vector if no valid words exist
        embeddings.append(document_vector)
    print("Document embeddings generated.")
    return np.array(embeddings)



def train_and_evaluate_classifier(embeddings, labels, model_name):
    print(f"Training and evaluating {model_name}...")
    if model_name == "RandomForest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_name == "XGBoost":
        model = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
    elif model_name == "SoftmaxRegression":
        model = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
    else:
        raise ValueError(f"Unsupported classifier: {model_name}")
    
    # train-test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(embeddings, labels, test_size=0.2, random_state=42)
    
    # scale data for better softmax regression convrrgence
    if model_name == "SoftmaxRegression":
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    
    # train the model
    model.fit(X_train, y_train)
    
    # evaluate the model
    preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    
    print(f"{model_name} Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, preds, zero_division=0))  # handle undefined metrics
    
    return preds, y_test


def plot_confusion_matrix(cm, labels, model_name, output_dir):
    print(f"Plotting confusion matrix for {model_name}...")
    os.makedirs(output_dir, exist_ok=True)  # create the output directory if it doesn't exist

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        title=f"Confusion Matrix: {model_name}",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    fmt = "d"
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    output_path = os.path.join(output_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(output_path)
    plt.close(fig)
    print(f"Confusion matrix saved to {output_path}")


def main():
    print("Loading dataset...")
    dataset = load_dataset("go_emotions")

    # filter single-label examples
    def filter_single_label(example):
        return len(example["labels"]) == 1

    train_data = dataset["train"].filter(filter_single_label)
    test_data = dataset["test"].filter(filter_single_label)
    
    # convert labels from lists to integers
    train_data = train_data.map(lambda x: {"labels": x["labels"][0]})
    test_data = test_data.map(lambda x: {"labels": x["labels"][0]})

    train_labels = train_data["labels"]
    test_labels = test_data["labels"]
    
    print("Loading Wikipedia2Vec model...")
    wikipedia2vec_model = Wikipedia2Vec.load("enwiki_20180420_100d.pkl")
    
    print("Generating embeddings for train and test datasets...")
    train_embeddings = generate_document_embeddings(train_data, wikipedia2vec_model)
    test_embeddings = generate_document_embeddings(test_data, wikipedia2vec_model)
    
    classifiers = ["RandomForest", "XGBoost", "SoftmaxRegression"]
    label_names = [
        "admiration", "amusement", "anger", "annoyance", "approval", "caring",
        "confusion", "curiosity", "desire", "disappointment", "disapproval",
        "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
        "joy", "love", "nervousness", "optimism", "pride", "realization",
        "relief", "remorse", "sadness", "surprise", "neutral",
    ]

    output_dir = "output_graphs"  # define the output directory for graphs

    for classifier in classifiers:
        try:
            preds, true_labels = train_and_evaluate_classifier(train_embeddings, train_labels, classifier)
            
            # save confusion matrix
            conf_matrix = confusion_matrix(true_labels, preds)
            plot_confusion_matrix(conf_matrix, label_names, classifier, output_dir)
        except Exception as e:
            print(f"Error with classifier {classifier}: {e}")


if __name__ == "__main__":
    main()

