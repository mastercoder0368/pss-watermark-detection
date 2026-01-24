# PSS: Pattern Stability Score for Robust Watermark Detection

Official implementation of **"Stability-Aware Feature Design for Robust Watermark Detection in Machine-Generated Text"**

<p align="center">
  <img src="figures/Pipeline.png" alt="PSS Pipeline" width="90%">
</p>

## 📋 Overview

The **Pattern Stability Score (PSS)** method introduces a novel approach to watermark detection that remains effective even when texts undergo multiple rounds of paraphrasing. By combining local rolling-window statistics with stability measurements across paraphrase depths, our method achieves superior robustness compared to both traditional detection approaches and state-of-the-art deep learning methods.

### Key Results

| Method                  | D1        | D3        | D5        | D8        |
| ----------------------- | --------- | --------- | --------- | --------- |
| Global z-score          | 70.2%     | 64.5%     | 62.5%     | 61.0%     |
| DeepTextMark            | 61.2%     | 48.3%     | 43.2%     | 39.8%     |
| Binoculars              | 58.4%     | 45.2%     | 41.1%     | 38.2%     |
| RADAR                   | 54.6%     | 43.5%     | 39.8%     | 37.3%     |
| **PSS + Static (Ours)** | **92.1%** | **89.2%** | **87.8%** | **86.3%** |

### Key Features

- **Robust Detection**: Maintains >86% accuracy even after 8 paraphrasing iterations
- **Cross-Domain Generalization**: Single universal classifier works across different LLMs, paraphrasers, and text domains
- **Computationally Efficient**: Detection in 0.8-3.2 seconds with only 200MB memory
- **Multiple Datasets**: Evaluated on PG-19, CNN/DailyMail, and WikiText
- **Multiple Models**: Supports Llama-2-7B, Llama-3-8B, Qwen2-7B for watermarking; Mistral-7B, Qwen2-7B, Gemma-7B for paraphrasing

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended)
- 64GB RAM (minimum 32GB)
- 100GB free disk space

### Setup

```bash
# Clone repository
git clone https://github.com/xxx/PSS-Watermark-Detection.git
cd PSS-Watermark-Detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For GPU support with CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For paraphrasing support (GPU-accelerated)
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python
```

## 🚀 Quick Start

### 1. Dataset Preparation

Download and prepare datasets (PG-19, CNN/DailyMail, or WikiText):

```bash
# PG-19 dataset
python scripts/run_dataset_creation.py \
    --dataset pg19 \
    --num-samples 1000 \
    --output-dir data/pg19

# CNN/DailyMail dataset
python scripts/run_dataset_creation.py \
    --dataset cnn_dailymail \
    --num-samples 1000 \
    --output-dir data/cnn_dailymail

# WikiText dataset
python scripts/run_dataset_creation.py \
    --dataset wikitext \
    --num-samples 1000 \
    --output-dir data/wikitext
```

### 2. Generate Watermarked Text

Apply watermarks using different LLMs:

```bash
python scripts/run_watermarking.py \
    --input-csv data/pg19/human_text.csv \
    --output-dir data/pg19/watermarked \
    --model llama-3-8b \
    --gamma 0.25 \
    --delta 1.5
```

### 3. Run Paraphrasing

Paraphrase texts up to 8 iterations:

```bash
python scripts/run_paraphrasing.py \
    --input-csv data/pg19/watermarked/ai_watermarked.csv \
    --output-dir data/pg19/paraphrased \
    --paraphraser mistral-7b \
    --iterations 8
```

### 4. Run Detection & PSS Analysis

```bash
python scripts/run_detection.py \
    --input-dir data/pg19/paraphrased \
    --output-dir results/pg19/detection

python scripts/run_pss_analysis.py \
    --detection-dir results/pg19/detection \
    --output-dir results/pg19/pss
```

### 5. Run Complete Pipeline

Execute all experiments with a single command:

```bash
python scripts/run_all_experiments.py --config configs/experiment_config.yaml
```

## 📊 Experiments

### Supported Configurations

| Component              | Options                                             |
| ---------------------- | --------------------------------------------------- |
| **Datasets**           | PG-19, CNN/DailyMail, WikiText                      |
| **Watermark LLMs**     | Llama-2-7B, Llama-3-8B, Qwen2-7B                    |
| **Paraphrasers**       | Mistral-7B-Instruct, Qwen2-7B-Instruct, Gemma-7B-IT |
| **Watermark Settings** | γ=0.25 (standard), γ=0.50 (stronger)                |
| **Paraphrase Depths**  | D0 (original) through D8 (8 iterations)             |

### Running Specific Experiments

#### Cross-Domain Evaluation

```bash
python scripts/run_cross_domain.py \
    --train-dataset pg19 \
    --test-dataset cnn_dailymail \
    --output-dir results/cross_domain
```

#### Baseline Comparisons

```bash
python scripts/run_baselines.py \
    --methods deeptextmark binoculars radar \
    --dataset pg19 \
    --output-dir results/baselines
```

#### Classification with Universal Classifier

```bash
python scripts/run_classification.py \
    --train-config "llama3+mistral+pg19" \
    --test-all \
    --output-dir results/universal
```

## 📁 Repository Structure

```
PSS-Watermark-Detection/
├── configs/                    # Configuration files
│   ├── experiment_config.yaml  # Main experiment settings
│   ├── model_config.yaml       # LLM and paraphraser settings
│   └── watermark_config.yaml   # Watermark parameters
├── data/                       # Dataset storage (gitignored)
├── figures/                    # Paper figures
│   └── Pipeline.png
├── results/                    # Experiment outputs (gitignored)
├── scripts/                    # Execution scripts
│   ├── run_dataset_creation.py
│   ├── run_watermarking.py
│   ├── run_paraphrasing.py
│   ├── run_detection.py
│   ├── run_pss_analysis.py
│   ├── run_classification.py
│   ├── run_cross_domain.py
│   ├── run_baselines.py
│   └── run_all_experiments.py
├── slurm/                      # HPC cluster job scripts
├── src/                        # Source code
│   ├── data/                   # Dataset loaders
│   ├── watermarking/           # Watermark generation
│   ├── paraphrasing/           # Text paraphrasing
│   ├── detection/              # Watermark detection
│   ├── pss/                    # PSS implementation
│   ├── baselines/              # DL baseline methods
│   ├── evaluation/             # Metrics and evaluation
│   └── utils/                  # Helper functions
├── LICENSE
├── README.md
├── requirements.txt
└── setup.py
```

## 🔬 Methodology

### PSS Detection Pipeline

1. **Watermark Generation**: Apply greenlist watermarking with vocabulary partitioning (γ, δ parameters)
2. **Iterative Paraphrasing**: Generate D1-D8 paraphrased versions using instruction-tuned LLMs
3. **Binary Sequence Extraction**: Convert text to green/red token sequences using watermark detector
4. **Rolling Window Features**: Extract 20-dimensional feature vector per window:
   - Z-score statistics (mean, var, min, max, skew, kurtosis) — 8 features
   - Run-length statistics — 6 features
   - Run-frequency statistics — 6 features
5. **Pattern Stability Score**: Compute cross-depth stability: `PSS_i = std(z_i^(1), ..., z_i^(K))`
6. **Classification**: XGBoost classifier on PSS + static features

### Why PSS Works

Paraphrasing _redistributes_ watermark evidence rather than eliminating it. While global statistics are deflated by fragmenting green runs, doing so _consistently across windows and depths_ is difficult without semantic drift. PSS captures this stability signal.

## 📈 Results Summary

### Within-Domain Performance (PG-19, 1500 tokens)

| Method           | D1       | D4       | D8       | Avg      |
| ---------------- | -------- | -------- | -------- | -------- |
| Global z-score   | 70.2     | 63.2     | 61.0     | 64.8     |
| Local z-score    | 66.1     | 57.5     | 57.8     | 60.5     |
| Static features  | 72.8     | 68.1     | 65.2     | 68.7     |
| **PSS + Static** | **92.1** | **88.4** | **86.3** | **88.9** |

### Cross-Domain Generalization

| Train → Test      | PSS + Static | DeepTextMark | Binoculars |
| ----------------- | ------------ | ------------ | ---------- |
| PG-19 → CNN/DM    | **77-83%**   | 24-42%       | 23-40%     |
| CNN/DM → WikiText | **84-88%**   | 28-47%       | 27-45%     |
| WikiText → CNN/DM | **77-83%**   | 21-38%       | 20-36%     |

### TPR at Fixed FPR (Critical for Deployment)

| FPR Threshold | PSS + Static | Global z-score | Improvement |
| ------------- | ------------ | -------------- | ----------- |
| 1%            | 84% TPR      | 42% TPR        | **2x**      |
| 5%            | 92% TPR      | 58% TPR        | **1.6x**    |

## ⚙️ Configuration

Modify `configs/experiment_config.yaml` to customize experiments:

```yaml
# Dataset settings
datasets:
  - name: pg19
    num_samples: 1000
    token_length: 1500

# Watermark settings
watermark:
  gamma: 0.25 # Greenlist ratio (0.25 or 0.50)
  delta: 1.5 # Logit bias

# Model settings
models:
  watermark_llm: llama-3-8b
  paraphraser: mistral-7b-instruct

# PSS settings
pss:
  window_size: 50
  stride: 10
  max_depth: 8
```

## 🖥️ Hardware Requirements

| Task                 | GPU Memory | RAM  | Time (1000 samples) |
| -------------------- | ---------- | ---- | ------------------- |
| Watermark Generation | 16GB       | 32GB | ~2 hours            |
| Paraphrasing (D1-D8) | 16GB       | 32GB | ~2 days             |
| Detection            | 8GB        | 16GB | ~1 hour             |
| PSS Analysis         | -          | 8GB  | ~10 minutes         |

## 📖 Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{,
}
```

## 🙏 Acknowledgments

- [PG-19 dataset](https://github.com/deepmind/pg19) from DeepMind
- [CNN/DailyMail dataset](https://huggingface.co/datasets/cnn_dailymail) from Hugging Face
- [WikiText dataset](https://huggingface.co/datasets/wikitext) from Salesforce
- Watermarking implementation based on [Kirchenbauer et al. (2023)](https://arxiv.org/abs/2301.10226)
- [Mistral-7B](https://mistral.ai/) from Mistral AI
- [Llama-3](https://llama.meta.com/) from Meta AI
- [Qwen2](https://github.com/QwenLM/Qwen2) from Alibaba
- [Gemma](https://ai.google.dev/gemma) from Google

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions or issues, please open a GitHub issue.
