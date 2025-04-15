import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import re
import argparse
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from transformers import AutoModel, AutoConfig, AutoTokenizer, get_scheduler, PreTrainedModel, AutoModelForSequenceClassification, DebertaForSequenceClassification
from transformers import LongformerTokenizer, LongformerForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datasets import Dataset
from tqdm import tqdm
import yaml
import random
from data_loader import DataLoaderClass
import torch.nn.functional as F
import logging


# Load configuration from YAML file
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config

# Load configuration
config = load_config("config.yaml")

# Use values from config
MODEL_NAME = config["model_name"]
BATCH_SIZE = config["batch_size"]
NUM_EPOCHS = config["epochs"]
LEARNING_RATE = float(config["learning_rate"])
MAX_LENGTH = config["max_length"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
set_seed(42)  # Same seed value for reproducibility

# Custom evaluation model
class EvalClassifier(PreTrainedModel):
    def __init__(self, config, task_type):
        super().__init__(config)

        # Load model architecture based on config (no weights)
        #self.model = LongformerForSequenceClassification.from_pretrained(config._name_or_path)
        self.model = AutoModel.from_pretrained(config._name_or_path) 
        

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 2)  # Assuming binary classification
        )

        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]
        logits = self.classifier(pooled_output)
       # logits = outputs.logits

        #loss = self.loss_fn(logits, labels) if labels is not None else None
        loss = self.loss_fn(logits, labels) if labels is not None else torch.tensor(0.0).to(logits.device)
        return {"loss": loss, "logits": logits}


# Logging config
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO,  # You can change to DEBUG for more details
    handlers=[
        logging.FileHandler("training.log"),  # Log to file
        logging.StreamHandler()               # Also log to console
    ]
)

# Trainer Class with EarlyStopping integrated
class Trainer:
    def __init__(self, model_name, tokenizer, train_loader, val_loader_1, val_loader_2, task_type, patience=3, delta=0):
        self.device = DEVICE
        self.train_loader = train_loader
        self.val_loader_1 = val_loader_1
        self.val_loader_2 = val_loader_2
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
        # Define the filename
        results_file = f"result-{self.task_type}.csv"
        with open(results_file, "w") as f:
            f.write("Epoch,Total_Loss,Loss_Syn,Acc_Syn,Loss_External,Acc_External\n")  # CSV header
    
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

            logging.info(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

            # Validation_Synthetic
            self.model.eval()
            avg_loss_syn, predictions_syn, true_labels = 0, [], []
            with torch.no_grad():
                for batch in self.val_loader_1:
                    input_ids, attention_mask, labels = [x.to(self.device) for x in batch]
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    avg_loss_syn += outputs["loss"].item()
                    preds = torch.argmax(outputs["logits"], dim=-1)

                    predictions_syn.extend(preds.cpu().numpy())
                    true_labels.extend(labels.cpu().numpy())

            avg_loss_syn = avg_loss_syn / len(self.val_loader_1)
            accuracy_syn = accuracy_score(true_labels, predictions_syn)
            logging.info(f"Validation (Synthetic) Loss: {avg_loss_syn:.4f}, Accuracy: {accuracy_syn:.4f}")


            # Define the filename for External validation probabilities
            agreement_file = f"agreement-{self.task_type}-{epoch}.csv"
            self.model.eval()
            external_loss, predictions_external,probability_external, true_labels_external = 0, [], [], []
            with torch.no_grad():
                for batch in self.val_loader_2:
                    input_ids, attention_mask, labels = [x.to(self.device) for x in batch]
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    external_loss += outputs["loss"].item()
                    logits = outputs['logits']
                    preds = torch.argmax(logits, dim=-1)
                    probability = F.softmax(logits, dim=1)
                    predictions_external.extend(preds.cpu().numpy())
                    probability_external.extend(probability[:, 1].tolist())
                    true_labels_external.extend(labels.cpu().numpy())

            with open(agreement_file, "w") as f:
                f.write(f"{probability}\n")  # CSV header
            avg_loss_external = external_loss / len(self.val_loader_2)
            accuracy_external = accuracy_score(true_labels_external, predictions_external)
            logging.info(f"Validation (External) Loss: {avg_loss_external:.4f}, Accuracy: {accuracy_external:.4f}")

            # Append results to file
            with open(results_file, "a") as f:
                f.write(f"{epoch+1},{total_loss:.4f},{avg_loss_syn:.4f},{accuracy_syn:.4f},{avg_loss_external:.4f},{accuracy_external:.4f}\n")
            



            # Check early stopping condition
            self.early_stopping(avg_loss_syn + avg_loss_external)
          #  if self.early_stop:
          #      print("Early stopping triggered!")
          #     break

        # Save model and tokenizer
        self.model.save_pretrained(f"fine_tuned_{self.task_type}")
        self.tokenizer.save_pretrained(f"fine_tuned_{self.task_type}")
        logging.info("Model training complete and saved!")

# Main function
def main(synthetic_data_file_path, external_data_file_path, task_type):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False, trust_remote_code=True)

    data_loader = DataLoaderClass(
        synthetic_data_file_path=synthetic_data_file_path,
        external_data_file_path=external_data_file_path,
        tokenizer=tokenizer,
        task_type=task_type,
        config=config
    )

    train_loader, val_loader_syn, val_loader_external = data_loader.get_dataloaders()

    trainer = Trainer(
        model_name=MODEL_NAME,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader_1=val_loader_syn,
        val_loader_2=val_loader_external,
        task_type=task_type
    )

    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a model for different tasks")
    parser.add_argument("--synthetic_data_file_path", type=str, required=True, help="Path to the CSV dataset")
    parser.add_argument("--external_data_file_path", type=str, required=True, help="Path to the CSV dataset")
    parser.add_argument("--task_type", type=str, choices=["context_relevancy", "answer_faithfulness", "answer_relevancy", "factual_correctness"], required=True,
                        help="The task to fine-tune the model for")
    args = parser.parse_args()

    main(
        synthetic_data_file_path=args.synthetic_data_file_path,
        external_data_file_path=args.external_data_file_path,
        task_type=args.task_type
    )
