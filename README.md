# Fine-Tuning LLM Models for Question Answering Tasks

This repository provides an implementation to fine-tune LLM models (e.g., RoBERTa) for various question answering tasks, including **context relevancy**, **answer relevancy**, and **answer faithfulness**.

## Usage

To fine-tune the model for a specific task, run the following command:

```bash
python train.py --file_path <path_to_your_dataset.csv> --task_type <task_name>
```

Where:
- `<path_to_your_dataset.csv>` is the path to your CSV dataset.
- `<task_name>` is the task you want to fine-tune the model for. Choose from one of the following:
  - `context_relevancy`
  - `answer_relevancy`
  - `answer_faithfulness`

### Example:

```bash
python train.py --file_path dataset.csv --task_type context_relevancy
```