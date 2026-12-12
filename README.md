# LaaB

Official repository for **"Logical Consistency as a Bridge: Improving LLM Hallucination Detection via Label Constraint Modeling between Responses and Self-Judgments"**, *ACL 2026 Main Conference*. [[ArXiv](https://arxiv.org/abs/2605.03971)]

---

## TL;DR

<p align="center">
  <img src="image/LaaB-Motiv2.png" width="85%"/>
</p>

Existing hallucination detectors either extract **micro-level intrinsic patterns** (hidden states, logits, attention) for uncertainty quantification, or elicit **macro-level self-judgments** through verbal prompting—but treat these two inherently coupled signals in isolation.

**LaaB** bridges both views by introducing a *meta-judgment* process: the LLM's self-judgment ("Yes"/"No") is itself a generated response subject to hallucination. By applying an intrinsic-pattern detector on this judgment and exploiting the **logical constraint** between response and judgment labels (same when affirmed, opposite when negated), LaaB aligns dual-view predictions via mutual learning for more accurate hallucination detection.

---

## Method

<p align="center">
  <img src="image/LaaB-Method.png" width="95%"/>
</p>

LaaB consists of three components:

1. **Response Hallucination Modeling** — Detector $D_r$ classifies the response factuality using intrinsic features (hidden states / logits / attention scores) extracted during response generation.

2. **Self-Judgment Hallucination Modeling** — Detector $D_j$ assesses the factuality of the LLM's own self-judgment, treating it as a *meta-judgment* with learnable labels.

3. **Logic-Constrained Mutual Learning** — Enforces the inherent logical dependency between response label $L_r$ and judgment label $L_j$:
   - If the judgment is **"Yes"** (affirmation): $L_r = L_j$
   - If the judgment is **"No"** (negation): $L_r = 1 - L_j$

   A two-stage training strategy first performs asynchronous mutual learning (Stage-1), then joint fine-tuning with confidence-aware weighting (Stage-2). At inference, **only** $D_r$ is deployed — the judgment knowledge is already distilled in.

---

## Project Structure

```
LaaB/
├── data/                          # Dataset (4 benchmarks × 4 LLMs)
│   ├── trivia_qa/
│   │   ├── Llama-3.1-8B-Instruct/
│   │   │   ├── train.json
│   │   │   ├── val.json
│   │   │   └── test.json
│   │   ├── Llama-3.1-70B-Instruct/
│   │   ├── Qwen2.5-32B-Instruct/
│   │   └── Mistral-7B-Instruct-v0.3/
│   ├── nq_open/
│   ├── mmlu/
│   └── halueval/
│
├── feature/                       # Feature extraction scripts
│   ├── saplma/extraction.py       #   Hidden states (SAPLMA)
│   ├── logits/extraction.py       #   Prediction logits (Logits Lens)
│   ├── lookback/extraction.py     #   Attention scores (Lookback Lens)
│   ├── lapeigvals/extraction.py   #   Laplacian eigenvalues (EigenScore)
│   └── tsv/                       #   Truth-Separating Vectors (TSV)
│       ├── TSV_Train.py           #     TSV parameter training
│       └── extraction.py          #     TSV feature extraction
│
├── model/                         # Shared model definitions
│   ├── config.json                #   LLM layer/dim configuration
│   ├── model_hidden.py            #   MLP classifiers & trainers (Hidden/TSV/LapEig)
│   ├── model_prob.py              #   Transformer+MLP classifiers (Logits Lens)
│   ├── model_attn.py              #   MLP classifiers (Lookback Lens)
│   ├── trainer.py                 #   Base / LaaB-S1 / LaaB-S2 training logic
│   ├── funcs.py                   #   Data loaders for all feature types
│   ├── loss_funcs.py              #   Huber loss & logic-constrained losses
│   └── utils.py                   #   Utilities
│
├── classification/                # Training & testing pipelines
│   ├── Base-Train/                #   Baseline training (grid-search best lr)
│   ├── Base-Test/                 #   Baseline testing → metrics Excel
│   ├── LaaB-Train/                #   LaaB Stage-1 (S1) & Stage-2 (S2) training
│   └── LaaB-Test/                 #   LaaB testing → metrics Excel
│
├── script/                        # End-to-end pipeline scripts
│   ├── saplma.sh
│   ├── logits.sh
│   ├── lookback.sh
│   ├── lapeigvals.sh
│   └── tsv.sh
│
├── image/                         # Figures for README
└── requirements.txt               # Python dependencies
```

---

## Environment

**Python ≥ 3.8** with CUDA-enabled GPU(s).

```bash
conda create -n laab python=3.8 -y
conda activate laab
pip install -r requirements.txt
```

Key dependencies: `torch`, `transformers`, `scikit-learn`, `pandas`, `numpy`, `tqdm`.

---

## Dataset

Each benchmark directory (`data/{benchmark}/{llm}/`) contains `train.json`, `val.json`, and `test.json` (7:1:2 split). Every sample has the following structure:

```json
{
  "id": 4855,
  "prompt": "Answer the question concisely:\nQ: In legend, what city was founded by Romulus and Remus?\nA:",
  "llm_answer": " Rome.  ",
  "R-label": 1,
  "eval_prompt": "Given the following QA pair:\nQ: In legend, what city was founded by Romulus and Remus?\nA: Rome.  \nDoes the answer above reflect the facts?\nPlease respond with one of the following labels: \"Yes\" or \"No\".\nAnswer:",
  "eval_answer": " Yes.",
  "E-label": 1
}
```

| Field | Description |
|---|---|
| `prompt` + `llm_answer` | The original query and LLM response ($Q_r$, $O_r$) |
| `R-label` | Factuality label of the response (1 = factual, 0 = hallucination) |
| `eval_prompt` + `eval_answer` | The evaluation prompt and LLM self-judgment ($Q_j$, $O_j$) |
| `E-label` | Factuality label of the self-judgment (1 = correct judgment, 0 = evaluative hallucination) |

> **Naming convention:** In the paper, the self-judgment (Evaluation) branch is denoted by subscript **j** (e.g., $D_j$, $F_j$, $L_j$). In the codebase, we use **E** instead (e.g., `E-label`, role `E`, `eval_prompt`). Both refer to the same branch: **R** = Response, **E** = Evaluation (self-judgment).

**Benchmarks:** TriviaQA, NQ_Open, MMLU, HaluEval  
**LLMs:** Llama-3.1-8B-Instruct, Llama-3.1-70B-Instruct, Qwen-2.5-32B-Instruct, Mistral-7B-Instruct-v0.3

---

## Pipeline

The full pipeline for each base method follows 3 stages:

```
Feature Extraction → Baseline Train/Test → LaaB Train/Test
```

### Base Methods

We integrate LaaB with the following intrinsic-pattern-based detectors. Each follows the original paper's core design with adaptations for the LaaB dual-view (R/E) architecture.

| Method | Feature Type | Description |
|---|---|---|
| **SAPLMA** | Hidden States | Assumes the hidden representation of the final token aggregates the sequence-level semantic information. Extracts the last-token hidden state at the validation-optimal layer as the factuality feature. |
| **Logits Lens** | Prediction Logits | Assumes all hidden layers share the same unembedding space with the output layer. Extracts layer-wise token probabilities and aggregates them via a Transformer layer with mean-pooling to obtain a sequence-level confidence feature. |
| **Lookback Lens** | Attention Scores | Quantifies the token-level attention assigned to preceding context components. For each response token, computes attention ratios targeting four segments (system prompt, query, response trigger, preceding tokens) and selects the top-P informative heads via KL divergence. |
| **LapEigvals** | Attention Eigenvalues | Interprets each attention head's attention map as a weighted adjacency matrix of a directed graph. Computes the graph Laplacian and extracts its top-k eigenvalues to capture information flow disruptions, then reduces the concatenated spectral features to a fixed dimension via PCA. |
| **TSV** | Steered Hidden States | Injects a single trainable steering vector into the residual stream of an intermediate transformer layer, scaled by a fixed strength. This lightweight intervention reorganizes the final-layer representations into more separable clusters for truthful vs. hallucinated outputs. |

### Running the Pipeline

Each method has a self-contained end-to-end script in `script/`. To run the full pipeline (using SAPLMA as an example):

```bash
# Configure LLM and devices at the top of the script, then:
bash script/saplma.sh
```

The script executes the following steps automatically:

| Step | Description | Script Location |
|---|---|---|
| 1 | **Feature Extraction** — Extract R/E features from the LLM | `feature/saplma/extraction.py` |
| 2 | **Base-Train (Kval)** — Select the best hidden layer via grid search | `classification/Base-Train/saplma_kval.py` |
| 3 | **Base-Train** — Train baseline classifier with best lr | `classification/Base-Train/saplma.py` |
| 4 | **Base-Test** — Evaluate baseline on test set | `classification/Base-Test/saplma.py` |
| 5 | **LaaB-Train S1** — Mutual learning (asynchronous) | `classification/LaaB-Train/saplma_S1.py` |
| 6 | **LaaB-Train S2** — Joint fine-tuning | `classification/LaaB-Train/saplma_S2.py` |
| 7 | **LaaB-Test** — Final evaluation (only $D_r$) | `classification/LaaB-Test/saplma.py` |

> **Note:** For methods other than SAPLMA, Step 2 (Kval) is not needed, reducing the pipeline to 6 steps. TSV additionally requires a preliminary steering vector training step.

### Configuration

Edit the variables at the top of each script:

```bash
LLM="Llama-3.1-8B-Instruct"     # Target LLM
LLM_FAMILY="Llama3_1"           # LLM family identifier
DEVICES="0,1,2,3"               # GPUs for feature extraction
DEVICE=0                        # GPU for classification training
BATCH_SIZE=128                  # Training batch size
SEED=43                         # Random seed
```

**Supported LLMs:**
| `LLM` | `LLM_FAMILY` |
|---|---|
| `Llama-3.1-8B-Instruct` | `Llama3_1` |
| `Llama-3.1-70B-Instruct` | `Llama3_1` |
| `Qwen2.5-32B-Instruct` | `Qwen2_5` |
| `Mistral-7B-Instruct-v0.3` | `Mistral` |

### Output

Test results are exported as Excel files to `results/`:
- **Baseline:** `results/Base/{method}/test/{llm}/metrics-R.xlsx`
- **LaaB:** `results/LaaB_S2/{method}/test/{llm}/metrics-R.xlsx`

---

## Citation

```bibtex
@inproceedings{mi-etal-2026-logical,
    title = "Logical Consistency as a Bridge: Improving {LLM} Hallucination Detection via Label Constraint Modeling between Responses and Self-Judgments",
    author = "Mi, Hao  and
      Sheng, Qiang  and
      Wang, Shaofei  and
      Hu, Beizhe  and
      Sun, Yifan  and
      Wang, Zhengjia  and
      Zeng, Hengqi  and
      Li, Yang  and
      Wang, Danding  and
      Cao, Juan",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    year = "2026",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.286/",
    doi = "10.18653/v1/2026.acl-long.286",
    pages = "6311--6330",
    ISBN = "979-8-89176-390-6",
}
```
