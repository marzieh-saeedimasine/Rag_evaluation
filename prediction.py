import torch
import pandas as pd
import numpy as np
import argparse
import logging
import os
import re
import csv
import random
from collections import Counter
from transformers import AutoTokenizer, AutoConfig
from datasets import load_dataset
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from data_loader import DataLoaderClass
from safetensors.torch import load_file as safe_load
from train import EvalClassifier, load_config
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Load config
config = load_config("config.yaml")
MODEL_NAME = config["model_name"]
MAX_LENGTH = config["max_length"]
BATCH_SIZE = config["batch_size"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# Logger
def setup_logger():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    return logging.getLogger()

# Format text
def load_and_preprocess_data(data_path, task_type):
    df = pd.read_csv(data_path)               
    stop_words = set(stopwords.words("english"))

    def format_text(row):
        cleaned_doc = re.sub(r'\s+', ' ', row['context'].replace("\r", " ").replace("\t", " ").strip())
        words = word_tokenize(cleaned_doc)
        filtered_words = [word for word in words if word.lower() not in stop_words]
        cleaned_doc = " ".join(filtered_words)
        instruction = DataLoaderClass.get_instruction(task_type)
        formatted_text = (
            f"### Instruction:\n{instruction}\n"
            f"### Question:\n{row['query']}\n"
            f"### Document:\n{cleaned_doc}\n"
            f"### Answer:\n{row['answer']}\n"
        )
        if row.get("response"):
            formatted_text += f"### Response:\n{row['response']}\n"
        return formatted_text

    df["formatted_text"] = df.apply(format_text, axis=1)
    return df

# Model/tokenizer
def load_model_and_tokenizer(model_path, task_type):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    config = AutoConfig.from_pretrained(model_path)
    model = EvalClassifier(config=config, task_type=task_type)
    state_dict = safe_load(os.path.join(model_path, "model.safetensors"))
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    return model, tokenizer

# Dataset for batching
class InferenceDataset(Dataset):
    def __init__(self, texts, tokenizer):
        self.tokenizer = tokenizer
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0)
        }

# Batched prediction
def predict_batch(dataloader, model):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Running batched inference"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            outputs = model(input_ids, attention_mask=attention_mask)
            probs = F.softmax(outputs["logits"], dim=1)
            yes_probs = probs[:, 1].tolist()
            all_probs.extend(yes_probs)
    return all_probs

# Main
def main(data_path: str, model_path: str, task_type: str):
    logger = setup_logger()
    logger.info("Loading and preprocessing data...")
    df = load_and_preprocess_data(data_path, task_type)

    logger.info("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(model_path, task_type)

    dataset = InferenceDataset(df["formatted_text"].tolist(), tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    logger.info("Generating predictions in batches...")
    predictions = predict_batch(dataloader, model)

    output_file = f"{task_type}-prediction.csv"
    logger.info(f"Saving predictions to {output_file}...")
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["yes_probability"])
        for prob in predictions:
            writer.writerow([prob])

    logger.info("Prediction completed.")

# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run prediction on WikiEval using a fine-tuned model")
    parser.add_argument("--test_data_path", type=str, required=True, help="Path to test CSV")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument("--task_type", type=str, choices=["context_relevancy", "answer_relevancy", "answer_faithfulness", "factual_correctness"], required=True)
    args = parser.parse_args()

    main(
        data_path=args.test_data_path,
        model_path=args.model_path,
        task_type=args.task_type
    )
