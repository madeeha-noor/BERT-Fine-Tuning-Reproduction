# BERT Fine-Tuning and Reproduction

CS-320 Artificial Neural Networks & Deep Learning Semester Project (Fall 2026), NUST. Group G03. Paper P09: BERT.

This project reproduces BERT fine-tuning on SST-2, evaluates BERT on the AG News dataset, conducts ablation experiments, and implements core BERT components from scratch to compare their outputs with Hugging Face.

## Team

- Areeba Zahra (Team Lead)
- Madeeha Noor
- Qudsia Batool

## Paper

Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.

Paper: https://arxiv.org/abs/1810.04805

## What This Project Does

1. **BERT Reproduction:** Fine-tunes BERT-base-uncased on the SST-2 sentiment classification dataset.
2. **New Dataset:** Applies BERT to AG News for four-class news classification.
3. **Ablation Study:** Examines learning rate, batch size, epochs, maximum sequence length, pooling strategy and frozen encoder layers.
4. **From-Scratch Implementation:** Implements BERT embeddings and self-attention and compares them with Hugging Face.
5. **Demo:** Provides a Gradio interface for text classification and attention visualisation.

## Live Demo (Presentation)
- Gradio Live Link: [Open Gradio Demo](https://b0a1f9b2a4974f07ee.gradio.live/) (active during Colab session)

- Demo Results & Internals (`figures/m5_demo_results/`):
  - [Sci/Tech Prediction](figures/m5_demo_results/m5_prediction_scitech.png.png) — Classifies the sample text (`23` tokens) as **Sci/Tech** with **99.3%** confidence (`Business` 0.6%, `World` 0.1%, `Sports` <0.1%), alongside AG News fine-tuning details (`94.46%` accuracy / `0.9446` macro-F1 vs. `92.05%` TF-IDF + logistic regression baseline).
  - [Token Importance (Gradient × Input)](figures/m5_demo_results/m5_prediction_scitech%20Where%20does%20the%20model%20look%20with%20same%20layer%20and%20head%20points.png.png) — Shows `Gradient x input` word highlights and relative importance scores (with `Layer 8`, `Head 8` selected), ranking **processors** (`1.0`), **researchers**, **chip**, **source**, and **doubles** highest for the `Sci/Tech` prediction.
  - [Attention Heatmap (Layer 11, Head 11)](figures/m5_demo_results/m5_prediction_scitech_%20Attention%20heatmap.png.png) — Visualises query-to-key attention weights at **Layer 11, Head 11**, highlighting strong token links (such as `doubles`, `and`, and `processors`) and noting why comparing multiple attribution views is more reliable than relying on one alone.
    
## Datasets and Licensing

- **SST-2:** Obtained through the GLUE benchmark (`nyu-mll/glue`). The GLUE dataset card directs users to the original licences of its component datasets. The specific SST-2 licence should therefore be checked against its original source.
- **AG News:** Obtained through `fancyzhx/ag_news`. The original dataset description specifies research and non-commercial use. A standard SPDX licence identifier is not provided, so the original terms should be checked before redistribution.

Dataset sources:
- https://huggingface.co/datasets/nyu-mll/glue
- https://huggingface.co/datasets/fancyzhx/ag_news

## Results

### SST-2 Reproduction

| Evaluation | Accuracy |
|---|---:|
| Original BERT paper (GLUE test) | 93.50% |
| Our BERT model (validation) | 93.12% |
| Difference | 0.38 percentage points |

Our validation result is close to the paper's reported accuracy. However, the paper uses the official test set, whereas our evaluation uses the validation set.

### AG News Classification

| Model | Test Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 92.05% | 0.9203 |
| BERT-base-uncased | 94.46% | 0.9446 |

### AG News Ablation Results

| Experiment | Validation Accuracy |
|---|---:|
| Baseline | 94.83% |
| A1 - Learning Rate | 94.74% |
| A2 - Batch Size | 94.72% |
| A3 - Epochs | 94.65% |
| A4 - Maximum Length | 94.83% |
| A5 - Mean Pooling | 94.73% |
| A6 - Frozen Layers | 94.67% |

All ablation results are obtained from the AG News validation set.

## Repository Structure

- `proposal/` - Project proposal.
- `notebooks/` - Dataset preparation, BERT reproduction, ablations, error analysis and demo notebooks.
- `figures/` - Architecture diagrams and experiment results.
- `CONTRIBUTIONS.md` - Team contributions.
- `requirements.txt` - Python dependencies.

## Run the Project

Open the AG News experiment notebook in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madeeha-noor/BERT-Fine-Tuning-Reproduction/blob/main/notebooks/05_M4_NewDataset_Ablations.ipynb)

Use a T4 GPU runtime where available.

Install the dependencies using:

```bash
pip install -r requirements.txt
```

Model checkpoints and experiment outputs are saved to Google Drive and are not included in the repository.

## AI Assistance

AI tools were used for project planning and initial file templates. The team implemented the models, conducted experiments and analysed the results.
