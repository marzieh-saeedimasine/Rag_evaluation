import torch
import torch.nn as nn
import pandas as pd
import re
import argparse
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from transformers import AutoModel, AutoConfig, AutoTokenizer, get_scheduler, PreTrainedModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datasets import Dataset
from tqdm import tqdm

# Configuration
MODEL_NAME = "bert-large-uncased" # "bert-base-uncased", "roberta-large"
BATCH_SIZE = 8
NUM_EPOCHS = 10
LEARNING_RATE = 5e-6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load and preprocess dataset
class DataLoaderClass:
    def __init__(self, file_path, tokenizer, task_type):
        self.file_path = file_path
        self.tokenizer = tokenizer
        self.task_type = task_type
        self.df = pd.read_csv(file_path)
        self._preprocess()
        self._add_labels()
        self._split_dataset()

    @staticmethod
    def format_text(question, document, answer, task_type):
        if task_type == "context_relevancy":
            instruction = ("You are an expert judge for evaluating question answering systems. "
                           "Given the following question, document, and answer, you must analyze the provided answer "
                           "and document before determining whether the answer is relevant for the provided question. \n\n")
        elif task_type == "answer_faithfulness":
            instruction = ("You are an expert judge for evaluating question answering systems. "
                           "Analyze the answer and determine if it is faithful to the document.\n\n")
        elif task_type == "answer_relevancy":
            instruction = ("You are an expert judge for evaluating question answering systems. "
                           "Analyze the answer and determine if it is relevant to the given question and document. \n\n")
        else:
            raise ValueError("Invalid task type!")

        cleaned_doc = re.sub(r'\s+', ' ', document.replace("\r", " ").replace("\t", " ").strip())[:512]
        return f"{instruction}### Question:\n{question}\n### Document:\n{cleaned_doc}\n### Answer:\n{answer}\n### Response:\n"

    def _preprocess(self):
        self.df["formatted_text"] = self.df.apply(
            lambda row: self.format_text(row["query"], row["context"], row["answer"], self.task_type),
            axis=1
        )
    def _add_labels(self):
        # Add label column based on task_type
        if self.task_type in ["context_relevancy"]:
            self.df["label"] = self.df["Context_Relevance_Label"].apply(lambda x: 1 if x == "[[Yes]]" else 0)
        elif self.task_type == "answer_faithfulness":
            self.df["label"] = self.df["Answer_Faithfulness_Label"].apply(lambda x: 1 if x == "[[Yes]]" else 0)
        elif self.task_type in ["answer_relevancy"]:
            self.df["label"] = self.df["Answer_Relevance_Label"].apply(lambda x: 1 if x == "[[Yes]]" else 0)
        else:
            raise ValueError("Invalid task type!")

    def _split_dataset(self):
        # Split dataset
        train_df, val_df = train_test_split(
            self.df[["formatted_text", "label"]],
            test_size=0.3,
            random_state=42,
            stratify=self.df["label"]
        )
        self.train_dataset = Dataset.from_pandas(train_df)
        self.val_dataset = Dataset.from_pandas(val_df)

    def _tokenize_function(self, examples):
        return self.tokenizer(examples["formatted_text"], padding="max_length", truncation=True, max_length=512)

    def _convert_to_tensors(self, tokenized_dataset):
        return TensorDataset(
            torch.tensor(tokenized_dataset["input_ids"]),
            torch.tensor(tokenized_dataset["attention_mask"]),
            torch.tensor(tokenized_dataset["label"])
        )

    def get_dataloaders(self):
        tokenized_train = self.train_dataset.map(self._tokenize_function, batched=True)
        tokenized_val = self.val_dataset.map(self._tokenize_function, batched=True)

        train_data = self._convert_to_tensors(tokenized_train)
        val_data = self._convert_to_tensors(tokenized_val)

        train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

        return train_loader, val_loader

# Custom evaluation model for answer relevance/faithfulness/context relevancy
class EvalClassifier(PreTrainedModel):
    def __init__(self, config, task_type, backbone=None):
        super().__init__(config)
        if backbone is not None:
            self.model = backbone  # Use the provided backbone
        else:
            self.model = AutoModel.from_pretrained(config._name_or_path)  # Initialize a model without loading weights

        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 2)  # Binary classification: relevant/faithful or not
        )
        self.loss_fn = nn.CrossEntropyLoss()
        self.task_type = task_type

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]
        logits = self.classifier(pooled_output)

        #loss = self.loss_fn(logits, labels) if labels is not None else None
        loss = self.loss_fn(logits, labels) if labels is not None else torch.tensor(0.0).to(logits.device)
        return {"loss": loss, "logits": logits}

# Trainer Class with EarlyStopping integrated
class Trainer:
    def __init__(self, model_name, tokenizer, train_loader, val_loader, task_type, patience=3, delta=0):
        self.device = DEVICE
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer  # Add tokenizer as an attribute
        self.task_type = task_type  # Save task type

        # Load model
        config = AutoConfig.from_pretrained(model_name)
        self.model = EvalClassifier(config, task_type).to(self.device)

        # Optimizer & scheduler
        self.optimizer = AdamW(self.model.parameters(), lr=LEARNING_RATE)
        self.lr_scheduler = get_scheduler(
            "linear", optimizer=self.optimizer, num_warmup_steps=0, num_training_steps=len(train_loader) * NUM_EPOCHS
        )

        # Early stopping parameters
        self.patience = patience
        self.delta = delta
        self.best_loss = None
        self.counter = 0
        self.early_stop = False

    def early_stopping(self, valid_loss):
        """Check if early stopping is triggered."""
        if self.best_loss is None or valid_loss < self.best_loss - self.delta:
            self.best_loss = valid_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def train(self):
        self.model.train()
        for epoch in range(NUM_EPOCHS):
            total_loss = 0
            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")

            for batch in progress_bar:
                input_ids, attention_mask, labels = [x.to(self.device) for x in batch]

                self.optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs["loss"]

                loss.backward()
                self.optimizer.step()
                self.lr_scheduler.step()
                total_loss += loss.item()
                progress_bar.set_postfix(loss=total_loss / (progress_bar.n + 1))

            print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

            # Validation
            self.model.eval()
            valid_loss, predictions, true_labels = 0, [], []
            with torch.no_grad():
                for batch in self.val_loader:
                    input_ids, attention_mask, labels = [x.to(self.device) for x in batch]
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    valid_loss += outputs["loss"].item()
                    preds = torch.argmax(outputs["logits"], dim=-1)

                    predictions.extend(preds.cpu().numpy())
                    true_labels.extend(labels.cpu().numpy())

            avg_valid_loss = valid_loss / len(self.val_loader)
            accuracy = accuracy_score(true_labels, predictions)
            print(f"Validation Loss: {avg_valid_loss:.4f}, Accuracy: {accuracy:.4f}")

            # Check early stopping condition
            self.early_stopping(avg_valid_loss)

            if self.early_stop:
                print("Early stopping triggered!")
                break

        # Save model and tokenizer
        self.model.save_pretrained(f"fine_tuned_{self.task_type}")
        self.tokenizer.save_pretrained(f"fine_tuned_{self.task_type}")
        print("Model training complete and saved!")

# Main function
def main():
    parser = argparse.ArgumentParser(description="Fine-tune a model for different tasks")
    parser.add_argument("--file_path", type=str, required=True, help="Path to the CSV dataset")
    parser.add_argument("--task_type", type=str, choices=["context_relevancy","answer_faithfulness", "answer_relevancy"], required=True, 
                        help="The task to fine-tune the model for")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    data_loader = DataLoaderClass(file_path=args.file_path, tokenizer=tokenizer, task_type=args.task_type)
    train_loader, val_loader = data_loader.get_dataloaders()

    # Pass the tokenizer and task type into the Trainer
    trainer = Trainer(model_name=MODEL_NAME, tokenizer=tokenizer, train_loader=train_loader, val_loader=val_loader, task_type=args.task_type)
    trainer.train()

if __name__ == "__main__":
    main()
