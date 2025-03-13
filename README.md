# Rag Evaluation Metrics

This repository provides an implementation of ARES for various Rag Evaluation metrics including **context relevancy**, **answer relevancy**, and **answer faithfulness**.

## Fine-Tuning LLM Models

To fine-tune the model for a specific task, run the following command:

```bash
python train.py --file_path <path_to_your_dataset.csv> --task_type <task_name>
```

## Prediction of test dataset with fine-tuned models
```bash
python prediction.py --file_path <path_to_fine_tuned_model> --task_type <task_name>
```



Where:
- `<path_to_your_dataset.csv>` is the path to your CSV dataset.
- `<task_name>` is the task you want to fine-tune the model for. Choose from one of the following:
  - `context_relevancy`
  - `answer_relevancy`
  - `answer_faithfulness`
- `<path_to_fine_tuned_model>` is the path to the fine-tuned model.

### Example:

```bash
python train.py --file_path dataset.csv --task_type context_relevancy
python prediction.py --file_path --file_path fine_tuned_context_relevancy --task_type context_relevancy
```

