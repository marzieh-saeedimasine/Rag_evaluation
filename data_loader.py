import pandas as pd
import numpy as np
import re
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from datasets import load_dataset
from datasets import Dataset
import random
import yaml
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# Load configuration from YAML file
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config

# load configuration
config = load_config("config.yaml")
BATCH_SIZE = config["batch_size"]
MAX_LENGTH = config["max_length"]

#Set seed for reproducibility across libraries
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

set_seed(42) 

# Load and preprocess dataset
class DataLoaderClass:
    def __init__(self, synthetic_data_file_path, external_data_file_path, tokenizer, task_type, config):
        self.synthetic_data = synthetic_data_file_path
        self.external_data = external_data_file_path  # Updated variable name
        self.tokenizer = tokenizer
        self.task_type = task_type
        self.config = config
        self.df_synthetic = pd.read_csv(synthetic_data_file_path)
        self.df_external = pd.read_csv(external_data_file_path)  # Updated variable name
        self.stop_words = set(stopwords.words("english"))
        self._preprocess()
        self._add_labels()
        self._split_dataset()

    @staticmethod
    def get_instruction(task_type):
        if task_type == "context_relevancy":
            instruction = ("""
            Given the following question and document, you must analyze the provided document and determine whether it is sufficient for answering the question. 
            In your evaluation, you should consider the content of the document and how it relates to the provided question. 
            Output your final verdict by strictly following this format: "[[Yes]]" if the document is sufficient and "[[No]]" if the document provided is not sufficient. 
            Do not provide any additional explanation for your decision.""")  
        
        elif task_type == "answer_faithfulness":
             instruction = ("""
            Given the following question, document, and answer, you must analyze the provided answer and determine whether it is faithful to the contents of the document. 
            The answer must not offer new information beyond the context provided in the document. 
            The answer also must not contradict information provided in the document. 
            Output your final verdict by strictly following this format: "[[Yes]]" if the answer is faithful to the document and "[[No]]" if the answer is not faithful to the document. 
            Do not provide any additional explanation for your decision.""")

        elif task_type == "answer_relevancy":
            instruction = ("""
            Given the following question, document, and answer, you must analyze the provided answer and document before determining whether the answer is relevant for the provided question. 
            In your evaluation, you should consider whether the answer addresses all aspects of the question and provides only correct information from the document for answering the question. 
            Output your final verdict by strictly following this format: "[[Yes]]" if the answer is relevant for the given question and "[[No]]" if the answer is not relevant for the given question. 
            Do not provide any additional explanation for your decision.""")

        elif task_type == "factual_correctness":
            instruction = ("""
                Given the following question, answer and response and evaluate the factual correctness of the chatbot response in relation to the ground truth answer.
                Carefully analyze the chatbot response and the ground truth answer by considering the following:
                Does the response correctly address the question?
                Does the response align with the ground truth answer?
                Output your final verdict by strictly following this format: "[[Yes]]" if the response is factually correct based on the ground truth answer. "[[No]]" if the response is incorrect or does not align with the ground truth answer.
                Do not provide any additional explanation for your decision.""")
        else:
            raise ValueError("Invalid task type!")
        return instruction

    def _preprocess(self):
            """Preprocess and format the text data."""
            def format_text(row):
                cleaned_doc = re.sub(r'\s+', ' ', row['context'].replace("\r", " ").replace("\t", " ").strip())
                words = word_tokenize(cleaned_doc)
                filtered_words = [word for word in words if word.lower() not in self.stop_words]
                cleaned_doc = " ".join(filtered_words)
                instruction=self.get_instruction(self.task_type)
                formatted_text = (f"### Instruction:\n{instruction}\n ### Question:\n{row['query']}\n ### Document:\n{cleaned_doc}\n ### Answer:\n{row['answer']}\n")
                if row.get("response"):
                    formatted_text += f"### Response:\n{row['response']}\n"
                
                return formatted_text

            self.df_synthetic["formatted_text"] = self.df_synthetic.apply(format_text, axis=1)
            self.df_external["formatted_text"] = self.df_external.apply(format_text, axis=1)

    def _tokenize_function(self, examples):
        return self.tokenizer(examples["formatted_text"], padding="longest", truncation=False)

    def _add_labels(self):
        # Check if the task_type is valid and build the label column name dynamically
        if self.task_type in ["context_relevancy", "answer_faithfulness", "answer_relevancy", "factual_correctness"]:
            # Dynamically create the label column name based on task_type
            label_column = f"{self.task_type}_Label"

            # Apply the transformation (1 if [[Yes]], else 0) to the label column
            self.df_synthetic["label"] = self.df_synthetic[label_column].apply(lambda x: 1 if x == "[[Yes]]" else 0)
            self.df_external["label"] = self.df_external[label_column].apply(lambda x: 1 if x == "[[Yes]]" else 0)

        else:
            raise ValueError("Invalid task type!")

    def _split_dataset(self):
        """Split the dataset into training and validation sets."""
        synthetic_subset = self.df_synthetic[["formatted_text", "label"]]
        external_subset = self.df_external[["formatted_text", "label"]]

        # Split synthetic dataset
        train_synthetic, val_synthetic = self._train_val_split(synthetic_subset)

        # External validation set
        val_external = external_subset

        self.train_dataset = Dataset.from_pandas(train_synthetic)
        self.val_dataset_syn = Dataset.from_pandas(val_synthetic)
        self.val_dataset_external = Dataset.from_pandas(val_external)

    def _train_val_split(self, df, train_ratio=0.7):
        """Split the dataframe into training and validation sets."""
        yes_df = df[df["label"] == 1]
        no_df = df[df["label"] == 0]
        
        train_yes = yes_df[:int(train_ratio * len(yes_df))]
        train_no = no_df[:int(train_ratio * len(no_df))]
        train_df = pd.concat([train_yes, train_no])

        val_yes = yes_df[int(train_ratio * len(yes_df)):]
        val_no = no_df[int(train_ratio * len(no_df)):]
        val_df = pd.concat([val_yes, val_no])

        return train_df, val_df

    def _tokenize_function(self, examples):
        """Tokenize the formatted text."""
        return self.tokenizer(examples["formatted_text"], padding="longest", truncation=False)

    def _convert_to_tensors(self, tokenized_dataset):
        """Convert tokenized data to tensor format."""
        return TensorDataset(
            torch.tensor(tokenized_dataset["input_ids"]),
            torch.tensor(tokenized_dataset["attention_mask"]),
            torch.tensor(tokenized_dataset["label"])
        )

    def _process_dataset(self, dataset, shuffle=True):
        """Process dataset to create DataLoader."""
        tokenized_data = dataset.map(self._tokenize_function, batched=True)
        tensor_data = self._convert_to_tensors(tokenized_data)
        return DataLoader(tensor_data, batch_size=BATCH_SIZE, shuffle=shuffle)

    def get_dataloaders(self):
        """Return DataLoader instances for training and validation."""
        train_loader = self._process_dataset(self.train_dataset, shuffle=True)
        val_loader_syn = self._process_dataset(self.val_dataset_syn, shuffle=False)
        val_loader_external = self._process_dataset(self.val_dataset_external, shuffle=False)
        return train_loader, val_loader_syn, val_loader_external