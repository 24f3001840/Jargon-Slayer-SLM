# Jargon Slayer SLM – Textile WhatsApp Message Understanding

## 1. Project Overview

Jargon Slayer SLM is a domain-specific language model fine-tuning project that converts noisy Hinglish WhatsApp messages from textile distributors into structured JSON.

Textile distributors often communicate using informal language, abbreviations, spelling variations, and mixed Hindi-English expressions. Understanding these messages manually can be time-consuming.

This project explores how a small language model can extract important information from such messages using LoRA fine-tuning.

### Example

**Input:**
```text
bhai 500m poly cotton blue chahiye kal tak
```

**Expected Output:**
```json
{
  "item": "poly cotton",
  "quantity": 500,
  "unit": "m",
  "color": "blue",
  "intent": "order"
}
```

### Compute and Base Model

- **Base model:** Qwen2.5-1.5B-Instruct
- **Model ID:** 'Qwen/Qwen2.5-1.5B-Instruct'
- **Licence:** Apache-2.0
- **Platform:** Google Colab
- **Hardware used:** NVIDIA Tesla T4 GPU and CPU (used across different notebook sessions and stages)
- **Fine-tuning method:** LoRA using PEFT

## 2. Information Extracted

The model extracts five fields:

| Field | Description |
|---|---|
| item | Textile material or product |
| quantity | Requested quantity |
| unit | Normalized unit (m, roll, kg) |
| color | Requested color |
| intent | price_check, stock_check, order, or unknown |

Missing information is represented using JSON `null`.

The model is instructed to return only valid JSON.

## 3. Dataset Preparation

A synthetic dataset of **200 Hinglish textile-related WhatsApp messages** was created using 20 template families, with 10 messages per family.

### Data preparation steps

1. Generated 200 synthetic WhatsApp messages.
2. Cleaned the dataset by checking missing values, duplicates, and empty messages.
3. Split the dataset into training and testing sets using template-family-based splitting.
4. Manually labelled 30 training examples.
5. Prepared 150 additional synthetic/rule-labelled training examples.
6. Combined the 30 manual and 150 synthetic labels to create 180 training examples.
7. Manually labelled 20 held-out test examples for evaluation.

### Dataset split

| Dataset | Examples |
|---|---:|
| Training | 180 |
| Testing | 20 |
| Total | 200 |

The split was performed by template family to reduce the risk of similar message patterns appearing in both training and testing data.

The 20 test examples were kept separate from model training.

## 4. Model and Fine-Tuning

### Base Model

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Framework: Hugging Face Transformers
- Fine-tuning method: LoRA (Low-Rank Adaptation)
- Platform: Google Colab

### Why LoRA?

LoRA is a parameter-efficient fine-tuning technique. Instead of updating all the parameters of a large language model, it trains a smaller set of additional parameters.

This reduces the number of trainable parameters and makes fine-tuning more resource-efficient.

### LoRA Configuration

| Parameter | Value |
|---|---|
| Rank (r) | 8 |
| LoRA alpha | 16 |
| Dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Bias | none |

Trainable parameters: approximately 2.18 million out of 1.55 billion total parameters (0.141%).

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 3 |
| Batch size | 1 |
| Gradient accumulation steps | 4 |
| Learning rate | 2e-4 |
| Training steps | 135 |
| Training loss | 0.5847 |

The trained LoRA adapter and tokenizer were saved separately.

## 5. Evaluation

The base model and fine-tuned model were evaluated using the same 20 held-out test messages and the same output instructions.

### Exact-match evaluation

A prediction is counted as correct when all five required fields match the expected normalized values.

| Model | Exact-match accuracy |
|---|---:|
| Base Qwen2.5-1.5B-Instruct | 0% |
| Fine-tuned Qwen2.5-1.5B-Instruct + LoRA | 100% |

### Base model field-level accuracy

| Field | Accuracy |
|---|---:|
| Item | 55% |
| Quantity | 55% |
| Unit | 90% |
| Color | 100% |
| Intent | 100% |

Although the base model correctly predicted several individual fields, it did not produce a completely correct record for any of the 20 test examples.

The fine-tuned model achieved correct predictions across all five required fields for the 20 evaluated examples.

### Important Evaluation Limitation

The test set contains only 20 examples from two held-out template families, and all 20 examples have the `order` intent.

Therefore, the results demonstrate performance on this particular held-out test set. They do not establish generalization across all message patterns or all four intent categories.

A larger and more diverse test dataset is needed for a stronger evaluation.

## 6. Sample Prediction

**Input:**
```text
bhai 500m poly cotton blue chahiye kal tak
```

**Fine-tuned model output:**
```json
{
  "item": "poly cotton",
  "quantity": 500,
  "unit": "m",
  "color": "blue",
  "intent": "order"
}
```

## 7. Project Structure

The repository contains the notebook, dataset files, evaluation outputs, and trained adapter.

```text
Jargon-Slayer-SLM/
│
├── Untitled9.ipynb
│
├── all_messages.csv
├── train_messages.csv
├── test_messages.csv
├── manual_30_labels_csv.csv
├── synthetic_150_draft_labels.csv
├── final_train_labels.csv
├── train_sft.jsonl
├── manual_20_test_labels_csv_1.csv
│
├── qwen_lora_adapter.zip
│
├── final_evaluation_results.csv
├── base_model_predictions.csv
├── finetuned_model_predictions.csv
│
└── README.md
```

*Update this structure if your actual GitHub filenames or folders differ.*

## 8. Running the Project

### Requirements

- Python
- Google Colab or a compatible Python environment
- PyTorch
- Hugging Face Transformers
- PEFT
- Datasets
- Pandas

### Steps

1. Open the notebook in Google Colab.
2. Install the required libraries.
3. Upload or load the dataset files.
4. Run the preprocessing and dataset preparation cells.
5. Load the Qwen2.5-1.5B-Instruct model.
6. Load the trained LoRA adapter for fine-tuned inference.
7. Run predictions and evaluate the results.

The trained adapter is provided separately so that the fine-tuned model can be loaded without repeating the training process.

## 9. Challenges and Experimentation

During experimentation, the following issues were encountered:

- GPU allocation was temporarily unavailable in Google Colab.
- A runtime reset caused previously defined variables, including the tokenizer, to become unavailable.
- The tokenizer and model components had to be reloaded before continuing.
- Prediction generation and output formatting were checked to ensure the model returned the required JSON structure.

These experiments helped improve understanding of model loading, GPU availability, runtime management, fine-tuning, and inference.

## 10. Future Improvements

- Expand the dataset with more real-world Hinglish textile messages.
- Include more examples from every intent category in the test set.
- Evaluate performance on unseen vocabulary and more diverse message patterns.
- Improve output reliability through stricter JSON validation.
- Experiment with different LoRA configurations and training settings.
- Explore more robust evaluation using a larger held-out dataset.

## 11. Tools and Technologies

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- Hugging Face PEFT
- Qwen2.5-1.5B-Instruct
- LoRA
- Pandas

## 12. Acknowledgements

AI assistance was used during parts of the project for concept clarification, code debugging, and experimentation guidance. Dataset preparation, model configuration, execution, evaluation, and project decisions were reviewed during development.

One important experimental decision was to split the dataset by template family rather than randomly splitting individual messages. This was done to reduce template leakage between training and testing.

---

**Project:** Jargon Slayer SLM  
**Task:** Hinglish Textile WhatsApp Message Understanding  
**Fine-Tuning:** LoRA  
**Base Model:** Qwen2.5-1.5B-Instruct
