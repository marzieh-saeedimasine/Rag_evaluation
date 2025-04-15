# Rag Evaluation Metrics
This repository provides an implementation of ARES for different evaluation metrics including **context relevancy**, **answer relevancy**, **answer faithfulness** and **factual correctness**.


## Generate synthetic data
To create synthetic data for chunked documents, run the following command: 

```bash
python synthetic_dataset_pipeline.py <path_to_your_dataset.csv> --output_dir outputs
```


## Fine-Tuning LLM Model

To fine-tune the model for a specific task, run the following command:

```bash
python train.py --model_path <path_to_synth_dataset.csv> --task_type <task_name>
```

## Prediction with fine-tuned LLM judge

```bash
python prediction.py --model_path <path_to_fine_tuned_model> --task_type <task_name>
```



Where:
- `<task_name>` is the task you want to fine-tune the model for. Choose from one of the following:
  - `context_relevancy`
  - `answer_relevancy`
  - `answer_faithfulness`
  - `factual_correctness`


