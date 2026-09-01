# Temporal Tree of Thought (T³)

Official implementation for **Temporal Tree of Thought: Reasoning-Guided Visual Cue Search for Long-Video Understanding** accepted by EMNLP 2026.

![Figure 1](introduction.png)

**Figure 1.** Illustration of progressive evidence search in long-video understanding. Rather than inspecting frames independently or uniformly, the model first locates the relevant temporal segment, then zooms into local evidence such as objects, actions, and visual details before answering the question.

## Main Results

All results below use Qwen2.5-VL-7B as the base model with the same frame budget.

| Method | VideoMME | LongVideoBench | LVBench |
|---|---:|---:|---:|
| Qwen2.5-VL-7B | 64.9 | 56.0 | 42.0 |
| **T³-Q (ours)** | **65.4** | **60.6** | **46.4** |
| Improvement | **+0.5** | **+4.6** | **+4.4** |

## Repository Structure

```text
.
├── README.md
├── test_videomme.py
├── test_lvb.py
├── introduction.png
├── data_process/
│   ├── videomme_feature_2fps/
│   ├── lvb_feature_2fps/
│   └── lvbench_feature_2fps/
├── results/
```

## Environment

We use **Qwen/Qwen2.5-VL-7B-Instruct** as the MLLM backbone and **CLIP ViT-B/32** as the visual retrieval encoder.

You can prepare the environment following the Qwen2.5-VL setup:

```bash
conda create -n t3 python=3.10 -y
conda activate t3

# Install a PyTorch build matching your CUDA version first.
pip install torch torchvision

# Qwen2.5-VL
pip install git+https://github.com/huggingface/transformers accelerate
pip install "qwen-vl-utils[decord]==0.0.8"

# FlashAttention used by the released scripts
pip install flash-attn --no-build-isolation

# CLIP and other dependencies
pip install git+https://github.com/openai/CLIP.git
pip install numpy pillow tqdm
```

## Data Preparation

### 1. Prepare benchmark data

Please download the original datasets and annotations from their official sources, and organize them according to your local setup.

### 2. Download preprocessed features

The preprocessed `data_process` files are available at:

**Google Drive:**  
https://drive.google.com/drive/folders/15REGpvZN-a_gCFZGpTGJA_t8hoFFdET0?usp=drive_link

After downloading, place them under:

```text
data_process/
├── videomme_feature_2fps/
├── lvb_feature_2fps/
└── lvbench_feature_2fps/
```

These files contain precomputed frame-level CLIP features used to build the temporal tree.

## Inference

### VideoMME

```bash
python test_videomme.py \
  --video_folder ./datasets/VideoMME/data/ \
  --question_file ./datasets/VideoMME/videomme.json \
  --leaves_folder ./data_process/videomme_feature_2fps/ \
  --root_k 64 \
  --refine_k 4 \
  --select_ratio 0.75 \
  --break_hi 0.90 \
  --num_iter 3 \
  --max_frames_per_round 128 \
  --output_file ./results/videomme_qwen_round_64.json
```

### LongVideoBench

```bash
python test_lvb.py \
  --video_folder ./datasets/LongVideoBench/videos/ \
  --question_file ./datasets/LongVideoBench/lvb_val.json \
  --leaves_folder ./data_process/lvb_feature_2fps/ \
  --root_k 64 \
  --refine_k 4 \
  --select_ratio 0.75 \
  --break_hi 0.90 \
  --num_iter 3 \
  --max_frames_per_round 128 \
  --output_file ./results/lvb_qwen_round_64.json
```


## Models

| Component | Checkpoint |
|---|---|
| MLLM | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Visual retrieval encoder | `CLIP ViT-B/32` |

## Citation

If you find this work useful, please cite:

```bibtex
@misc{huang2026temporaltreethoughtreasoningguided,
      title={Temporal Tree of Thought: Reasoning-Guided Visual Cue Search for Long-Video Understanding}, 
      author={Ziling Huang and Shin'ichi Satoh},
      year={2026},
      url={https://arxiv.org/abs/2608.27871}, 
}
```
