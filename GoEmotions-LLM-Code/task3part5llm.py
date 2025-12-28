#!/usr/bin/env python3

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    AutoConfig,
)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import numpy as np
import matplotlib.pyplot as plt

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Using device: {DEVICE}")


def load_data():
    dataset = load_dataset("go_emotions")

    def filter_single_label(example):
        return len(example["labels"]) == 1

    train_data = dataset["train"].filter(filter_single_label)
    val_data = dataset["validation"].filter(filter_single_label)
    test_data = dataset["test"].filter(filter_single_label)

    # lists to integer conversion
    train_data = train_data.map(lambda x: {"labels": x["labels"][0]})
    val_data = val_data.map(lambda x: {"labels": x["labels"][0]})
    test_data = test_data.map(lambda x: {"labels": x["labels"][0]})

    return train_data, val_data, test_data


def tokenize_function(tokenizer, examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1": f1}


def save_metrics(model_name, labels, preds, label_names):
    os.makedirs(f"metrics_{model_name.split('/')[-1]}", exist_ok=True)

    conf_matrix = confusion_matrix(labels, preds)
    np.savetxt(
        f"metrics_{model_name.split('/')[-1]}/confusion_matrix.csv",
        conf_matrix,
        delimiter=",",
        fmt="%d",
    )

    report = classification_report(labels, preds, target_names=label_names, digits=4)
    with open(f"metrics_{model_name.split('/')[-1]}/classification_report.txt", "w") as f:
        f.write(report)


def plot_confusion_matrix(cm, labels, model_name):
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

    plt.savefig(f"metrics_{model_name.split('/')[-1]}/confusion_matrix.png")
    plt.close(fig)


def evaluate_model(model_name, train_data, val_data, test_data, label_names):
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token: 
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            print("Added [PAD] token.")

    #load model config
    configuration = AutoConfig.from_pretrained(model_name)
    configuration.pad_token_id = configuration.eos_token_id # pad token and eos token
    configuration.num_labels = len(label_names)  

    # sequence classification for gpt2
    if "gpt2" in model_name:
        from transformers import GPT2ForSequenceClassification
        model = GPT2ForSequenceClassification.from_pretrained(
            model_name, config=configuration
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, config=configuration
        )

    # change model if special tokens were used
    model.resize_token_embeddings(len(tokenizer))

    model.to(DEVICE)

    # tokenize  dataset
    train_data = train_data.map(lambda x: tokenize_function(tokenizer, x), batched=True)
    val_data = val_data.map(lambda x: tokenize_function(tokenizer, x), batched=True)
    test_data = test_data.map(lambda x: tokenize_function(tokenizer, x), batched=True)

    train_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    test_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    final_output_dir = f"./final_results_{model_name.split('/')[-1]}"
    os.makedirs(final_output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=final_output_dir,
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        compute_metrics=compute_metrics,
    )

    print(f"Training model: {model_name}")
    trainer.train()

    # test dataset
    print(f"Evaluating model: {model_name}")
    eval_results = trainer.evaluate(test_data)
    print(f"Results for {model_name}: {eval_results}")

    # predictions and extended metrics
    preds = trainer.predict(test_data).predictions.argmax(-1)
    labels = test_data["labels"]

    save_metrics(model_name, labels, preds, label_names)

    conf_matrix = confusion_matrix(labels, preds)
    plot_confusion_matrix(conf_matrix, label_names, model_name)

def main():
    print("Loading dataset...")
    train_data, val_data, test_data = load_data()

    label_names = [
        "admiration", "amusement", "anger", "annoyance", "approval", "caring",
        "confusion", "curiosity", "desire", "disappointment", "disapproval",
        "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
        "joy", "love", "nervousness", "optimism", "pride", "realization",
        "relief", "remorse", "sadness", "surprise", "neutral",
    ]

    models = [
        "distilgpt2",
        "bert-base-uncased",
        "distilbert-base-uncased",
        "roberta-base",
    ]

    for model_name in models:
        try:
            evaluate_model(model_name, train_data, val_data, test_data, label_names)
        except Exception as e:
            print(f"Error with model {model_name}: {e}")


if __name__ == "__main__":
    main()
