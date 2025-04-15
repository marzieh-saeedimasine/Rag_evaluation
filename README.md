# Rag Evaluation Metrics
This repository provides an implementation of ARES for different evaluation metrics including **context relevancy**, **answer relevancy**, **answer faithfulness** and **factual correctness** .


## Generate synthetic data
To create synthetic data for a chuned document, run the following command: 

```bash
python synthetic_dataset_pipeline.py <path_to_your_dataset.csv> --output_dir outputs
```


## Fine-Tuning LLM Models

To fine-tune the model for a specific task, run the following command:

```bash
python train.py --model_path <path_to_synth_dataset.csv> --task_type <task_name>
```

## Prediction of test dataset with fine-tuned models

```bash
python prediction.py --model_path <path_to_fine_tuned_model> --task_type <task_name>
```



Where:
- `<task_name>` is the task you want to fine-tune the model for. Choose from one of the following:
  - `context_relevancy`
  - `answer_relevancy`
  - `answer_faithfulness`
  - `factual_correctness`


