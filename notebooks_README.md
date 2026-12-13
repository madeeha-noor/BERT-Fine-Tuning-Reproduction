# Notebooks

Run them in order in Google Colab (Runtime, Change runtime type, T4 GPU). Notebooks 03 to 06 save checkpoints and results to Google Drive.

| Notebook | What it does | Milestone |
|---|---|---|
| `01_dataset_loading` | Loads SST-2 and the second dataset, shows sizes and examples | M0 |
| `02_DataLoader_Embeddings` | Our own `Dataset`, `DataLoader`, tokenisation shapes and embeddings | M1-2 |
| `03_BERT_Overfit_and_Baseline` | PyTorch checklist: first loss near ln(C), overfit one batch, gradient check, baseline | M1-2 |
| `04_SST2_Reproduction_M3` | **The M3 result.** One baseline run from the paper's grid (lr 2e-5, batch 32, 3 epochs, seed 42): 93.12% on the SST-2 validation set against the paper's 93.5%. Also the overfitting study (label smoothing, dropout, weight decay). Checkpoints stay on the Colab disk and are not kept | M3 |
| `04_BERT_Reproduction_M3` | **The full-grid version.** The paper's whole grid (batch 16 and 32, learning rate 5e-5, 3e-5 and 2e-5, 3 epochs), then an epoch sweep (2, 3, 4) and extra seeds on the best configuration, and an error-analysis starter. A long run (1 to 1.5 hours on a T4) that writes `best_model.pt` to Drive (`BERT_M3`). The copy in this repository was saved without outputs, so no numbers are shown here | M3 (optional) |
| `05_M4_NewDataset_Ablations` | AG News fine-tuning, TF-IDF baseline, six one-factor ablations, confusion matrix | M4 |
| `06_M5_Gradio_Demo` | The web demo: prediction, three explanation views, attention heatmap, results tab | M5 |
| `07_M4_Error_Analysis` | Misclassified AG News examples and what they have in common | M4 |
| `08_Own_Encoder_Layer_and_Head_vs_HF` | Beyond the lecture: our own encoder layer and classification head, matched to Hugging Face to within 1e-5 | M5 |

## Which M3 notebook to cite

Cite `04_SST2_Reproduction_M3` (it has saved outputs and the numbers in the report). `04_BERT_Reproduction_M3` is the longer grid that the paper describes; it is kept for completeness and should be run once and saved with outputs, or described as "not run" in the report.

## Model weights

The demo needs the fine-tuned weights, which are too large for GitHub:

- AG News model: `BERT_M4/best_Baseline.pt` on the team's Google Drive
- SST-2 model (optional): `BERT_M3/best_model.pt`, written by `04_BERT_Reproduction_M3`

To run the demo on a fresh runtime without Drive, upload the `.pt` files as assets of a GitHub Release and give the links to `bert_demo.py` (`URLS` or the environment variables `BERT_URL_AGNEWS` and `BERT_URL_SST2`). The demo downloads them once.

## Other folders

- `demo/bert_demo.py`: the same code as notebook 06, usable as a module
- `archive/`: old files kept for reference (`bert_project.ipynb`, the Week 6 data-loading notebook, superseded by `01_dataset_loading`)
- `figures/`: architecture diagram, parameter count and demo screenshots
