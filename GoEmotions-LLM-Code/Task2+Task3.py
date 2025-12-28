from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
import transformers
import pandas as pd
import numpy as np
from transformers import BertTokenizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, TensorDataset


ds = load_dataset("google-research-datasets/go_emotions", "simplified")
train_data = ds["train"].to_pandas()
valid_data = ds["validation"].to_pandas()
test_data = ds["test"].to_pandas()

def filter_single_label(df):
    return df[df["labels"].apply(lambda x: len(x) == 1)]

train_data = filter_single_label(train_data)
valid_data = filter_single_label(valid_data)
test_data = filter_single_label(test_data)

train_data["label"] = train_data["labels"].apply(lambda x: x[0])
valid_data["label"] = valid_data["labels"].apply(lambda x: x[0])
test_data["label"] = test_data["labels"].apply(lambda x: x[0])

print(train_data)

vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train_data["text"])
X_valid = vectorizer.transform(valid_data["text"])
X_test = vectorizer.transform(test_data["text"])

y_train = train_data["label"]
y_valid = valid_data["label"]
y_test = test_data["label"]

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize_texts(texts):
    return tokenizer(texts.tolist(), padding=True, truncation=True, max_length=128, return_tensors="pt")

train_encodings = tokenize_texts(train_data["text"])
valid_encodings = tokenize_texts(valid_data["text"])
test_encodings = tokenize_texts(test_data["text"])

## TASK 2 ##

## rf ##


rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=40)  
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Random Forest Accuracy: {accuracy:.4f}")

## naive bayes ##

class NaiveBayes:
    def __init__(self):
        self.class_priors = None
        self.conditional_probs = None
        self.classes = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)

        #calculate prior
        self.class_priors = {c: np.sum(y == c) / n_samples for c in self.classes}

        #calculate probabilities
        self.conditional_probs = {
            c: (X[y == c].sum(axis=0) + 1) / (np.sum(y == c) + n_features)  #laplace smoothing
            for c in self.classes
        }

    def predict(self, X):
        y_pred = []
        for x in X:
            posteriors = {}
            for c in self.classes:
                prior = np.log(self.class_priors[c])
                likelihood = np.sum(np.log(self.conditional_probs[c]) * x)
                posteriors[c] = prior + likelihood
            y_pred.append(max(posteriors, key=posteriors.get))
        return np.array(y_pred)

    def evaluate_acc(self, y_true, y_pred):
        return np.mean(y_true == y_pred)


nb_model = NaiveBayes()
nb_model.fit(X_train.toarray(), y_train)  
y_pred = nb_model.predict(X_test.toarray())
accuracy = nb_model.evaluate_acc(y_test, y_pred)
print(f"Naive Bayes Accuracy: {accuracy:.4f}")


sklearn_nb = MultinomialNB()

sklearn_nb.fit(X_train, y_train)
y_pred = sklearn_nb.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Sanity Check SK-learn NB Accuracy: {accuracy:.4f}")

## pretrained LLM ##

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=28, output_attentions=True
)

train_encodings = tokenizer(
    list(train_data["text"]), truncation=True, padding=True, max_length=128, return_tensors="pt"
)
test_encodings = tokenizer(
    list(test_data["text"]), truncation=True, padding=True, max_length=128, return_tensors="pt"
)

class GoEmotionsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

train_dataset = GoEmotionsDataset(train_encodings, train_data["label"].tolist())
test_dataset = GoEmotionsDataset(test_encodings, test_data["label"].tolist())

# **Pre-trained model (no fine tuning)
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

input_ids = test_encodings["input_ids"].to(device)
attention_mask = test_encodings["attention_mask"].to(device)

with torch.no_grad():
    outputs = model(input_ids, attention_mask=attention_mask)
    logits = outputs.logits

predictions = torch.argmax(logits, axis=1).cpu().numpy()
true_labels = test_data["label"].tolist()

accuracy = accuracy_score(true_labels, predictions)
print(f"Pre-Trained Model Accuracy (No Fine-Tuning): {accuracy:.4f}")


# **Fine-Tune the Model**
print("Fine-Tuning Model (Classification layer only)")



for name, param in model.named_parameters():
    if "classifier" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

        
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    num_train_epochs=5,
    weight_decay=0.01,
    save_total_limit=2,
    load_best_model_at_end=True,
    logging_dir="./logs",
    disable_tqdm=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

trainer.train()

print("Evaluating Classification-layer Fine-Tuned Model")

test_data = test_data.reset_index(drop=True)

input_ids_tensor = test_encodings["input_ids"]
attention_mask_tensor = test_encodings["attention_mask"]
labels_tensor = torch.tensor(test_data["label"].values)  

test_dataset = TensorDataset(input_ids_tensor, attention_mask_tensor, labels_tensor)

test_loader = DataLoader(test_dataset, batch_size=8)

model.eval()
all_predictions = []
all_true_labels = []

for batch in test_loader:
    input_ids, attention_mask, labels = batch
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        attentions = outputs.attentions
        batch_predictions = torch.argmax(logits, axis=1).cpu().numpy()

    all_predictions.extend(batch_predictions)
    all_true_labels.extend(labels.cpu().numpy())

#classification report
predictions = np.array(all_predictions)
true_labels = np.array(all_true_labels)
fine_tuned_accuracy = accuracy_score(true_labels, predictions)
classification_rep = classification_report(true_labels, predictions)
print(f"Classification Layer Fine-Tuned Model Accuracy: {fine_tuned_accuracy:.4f}")
print("Classification Report for Fine-Tuned Model:")
print(classification_rep)

#attention matrix heatmap
correct_indices = np.where(predictions == true_labels)[0]
incorrect_indices = np.where(predictions != true_labels)[0]
layer = -1 
head = 0    
attention_matrices = attentions[layer][:, head, :, :]

correct_example_attention = attention_matrices[correct_indices[0]].cpu().numpy()
incorrect_example_attention = attention_matrices[incorrect_indices[0]].cpu().numpy()

correct_tokens = tokenizer.convert_ids_to_tokens(input_ids[correct_indices[0]])
incorrect_tokens = tokenizer.convert_ids_to_tokens(input_ids[incorrect_indices[0]])

def plot_attention(attention_matrix, tokens, title="Attention"):
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        attention_matrix, xticklabels=tokens, yticklabels=tokens, cmap="viridis"
    )
    plt.title(title)
    plt.show()

plot_attention(correct_example_attention, correct_tokens, title="Correct Example Attention (Fine-Tuned Model)")
plot_attention(incorrect_example_attention, incorrect_tokens, title="Incorrect Example Attention (Fine-Tuned Model)")

#saving as an image so usable in mimi
def save_attention_heatmap(attention_matrix, tokens, title, filename):
    plt.figure(figsize=(10, 8))
    sns.heatmap(attention_matrix, xticklabels=tokens, yticklabels=tokens, cmap="viridis")
    plt.title(title)
    plt.savefig(filename)
    plt.close()

save_attention_heatmap(correct_example_attention, correct_tokens, "Correct Example Attention", "correct_attention.png")
save_attention_heatmap(incorrect_example_attention, incorrect_tokens, "Incorrect Example Attention", "incorrect_attention.png")

