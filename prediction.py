import torch
import argparse
import logging
from collections import Counter
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoConfig, AutoModel
from datasets import load_dataset
import torch.nn.functional as F
from tqdm import tqdm
from train import EvalClassifier
from train import DataLoaderClass
from safetensors.torch import load_file as safe_load
import os
import csv


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set random seed for reproducibility
def set_random_seed(seed=32):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Logger setup for better debugging and info display
def setup_logger():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    return logging.getLogger()


def load_and_process_data():
    """
    Loads and preprocesses the WikiEval dataset.
    """
    dataset = load_dataset("explodinggradients/WikiEval")
    data = dataset["train"]
    df = data.to_pandas()
    df["context_v1_new"] = df["context_v1"].apply(lambda x: x[0])
    df["context_v2_new"] = df["context_v2"].apply(lambda x: x[0])
    return df

def load_model_and_tokenizer(model_path, task_type):
    tokenizer = AutoTokenizer.from_pretrained("bert-large-uncased")
    config = AutoConfig.from_pretrained(model_path)
    model = EvalClassifier(config=config, task_type=task_type)

    # Load safetensors weights
    safetensor_path = os.path.join(model_path, "model.safetensors")
    state_dict = safe_load(safetensor_path)
    model.load_state_dict(state_dict)
    model.to(device)

    return model, tokenizer

def predict_label(question, context, answer, task_type, model, tokenizer):
    input_text = DataLoaderClass.format_text(question, context, answer, task_type=task_type)
    encoding = tokenizer(input_text, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
    input_ids, attention_mask = encoding["input_ids"].to(device), encoding["attention_mask"].to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs['logits']
        probabilities = F.softmax(logits, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
    return probabilities[:, 1].item(), ("[[Yes]]" if prediction == 1 else "[[No]]")
   



def main():
    parser = argparse.ArgumentParser(description="Prediction for different tasks")
    parser.add_argument("--file_path", type=str, required=True, help="Path to fine-tuned model")
    parser.add_argument("--task_type", type=str, choices=["context_relevancy", "answer_relevancy", "answer_faithfulness"], required=True, help="Task type")
    parser.add_argument("--log_level", type=str, default="INFO", help="Set the logging level (default: INFO)")
    args = parser.parse_args()

    # Setup logger
    logger = setup_logger()
    logger.setLevel(args.log_level.upper())

    # Set random seed for reproducibility
    set_random_seed()

    # Load model and tokenizer
    logger.info(f"Loading model from {args.file_path}...")

    model, tokenizer = load_model_and_tokenizer(args.file_path, args.task_type)

    # Load and preprocess data
    logger.info("Loading and preprocessing data...")
    df = load_and_process_data()

    # Generate predictions directly in the main function
    logger.info("Generating predictions...")
    predictions = []
    with open(f"{args.task_type}-prediction-2.csv", mode='a', newline='') as file:
        writer = csv.writer(file)
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating Predictions"):
            yes_probability, prediction = predict_label(row["question"], row["context_v1_new"], row["poor_answer"], args.task_type, model, tokenizer)

            # Write the highest probability value to the CSV file
            writer.writerow([yes_probability])  # Writing the probability value
            predictions.append(prediction)

        # Count and display predictions
        prediction_counts = Counter(predictions)
        logger.info(f"Prediction counts: {dict(prediction_counts)}")

if __name__ == "__main__":
    main()
