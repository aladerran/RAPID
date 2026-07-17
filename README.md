# RAPID

<p align="center">
  <img src="assets/teaser_v2.png" alt="RAPID teaser" width="720"/>
</p>

RAPID provides a non-intrusive sparse-attention extension for Diffusers. It performs one-shot early-stage attention-block importance estimation, constructs and caches a high-fidelity sparse mask, and reuses it throughout later denoising steps to avoid recomputation and improve inference efficiency.

## 🔧Installation

Clone the repository and initialize submodules:

```bash
git clone --recursive https://github.com/aladerran/RAPID.git
cd RAPID
```

We recommend using CUDA 12.1 + Python 3.12:

```bash
# 1. Create and activate conda environment
conda create -n rapid python==3.12 -y
conda activate rapid

# 2. Initialize submodules (if you cloned without --recursive)
git submodule update --init --recursive

# 3. Install PyTorch (2.5.1, CUDA 12.1 wheels)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 4. Install pip dependencies
pip install -r requirements.txt

# 5. Install Block Sparse Attention
cd third_party/Block-Sparse-Attention
pip install packaging
pip install ninja
python setup.py install
```

## 🚀Inference Examples

We currently support Wan2.1 text-to-video inference. Example usage for the Wan2.1-T2V series:

```bash
python wan2_1_t2v_inference.py --model_path Wan-AI/Wan2.1-T2V-14B-Diffusers --use_rapid
```

RAPID is also `torch.compile` friendly. Add the `--compile` flag to get maximum speedup.


## 🔗 BibTeX
If you find RAPID useful for your research, applications, or interests, please cite our work:

```bibtex
@inproceedings{lin2026rapid,
  title={RAPID: Reusing Attention Sparsity with Inter-step Adaptation for Efficient Video Diffusion},
  author={Lin, Shangran and Lu, Lu and Chen, Jian and Liu, Qiang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```