# AIN431 — Explainable Deepfake Detection (UCF + Grad-CAM + LIME)

Course project: post-hoc explainability for the **UCF** detector ([Yan et al., ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Yan_UCF_Uncovering_Common_Features_for_Generalizable_Deepfake_Detection_ICCV_2023_paper.html)) on static face datasets, using **Grad-CAM** (gradient-based) and **LIME** (perturbation-based), with faithfulness metrics and an optional Streamlit demo.

**Author:** Caner Ayvaz — Hacettepe University, Artificial Intelligence Engineering

---

## Repository layout

```
ain431_project/
├── app.py              # Streamlit UI
├── inference.py        # UCF model loading & prediction
├── xai.py              # Grad-CAM + LIME
├── xai_metrics.py      # Deletion/insertion AUC, agreement metrics
├── analysis.py         # Batch evaluation → results.csv
├── dataset_loader.py   # Balanced random sampling (100+100)
├── requirements.txt
├── scripts/
│   └── make_report_figures.py
└── DeepfakeBench/      # NOT in git — clone separately (see below)
```

---

## 1. Prerequisites

- Python 3.10+ (tested on 3.10–3.12)
- NVIDIA GPU recommended (CUDA); CPU works but is much slower for LIME
- ~2 GB disk for DeepfakeBench + weights (datasets are separate)

---

## 2. Clone this repo & DeepfakeBench

```bash
git clone https://github.com/canerayvazz/ain431_project.git
cd ain431_project

git clone https://github.com/SCLBD/DeepfakeBench.git
```

`DeepfakeBench/` must sit **next to** the project Python files (same folder as `inference.py`).

---

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU (example — adjust CUDA version if needed):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## 4. Download model weights

From [DeepfakeBench releases v1.0.1](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1), download and place:

| File | Path |
|------|------|
| `ucf_best.pth` | `DeepfakeBench/training/pretrained/ucf_best.pth` |
| `xception-b5690688.pth` (from `pretrained.zip`) | `DeepfakeBench/training/pretrained/xception-b5690688.pth` |

Verify:

```bash
python inference.py
```

---

## 5. Prepare datasets

We evaluate on **subsets** (100 real + 100 fake per dataset, `seed=42`), not full corpora.

### Dataset 1 — StyleGAN ([Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces))

```
data/dataset1/
├── real/
└── fake/
```

### Dataset 2 — Stable Diffusion ([HuggingFace DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace))

Download `wiki.zip` (real) and `text2img.zip` (fake), then:

```
data/dataset2/
├── real/
└── fake/
```

---

## 6. Run batch analysis

```bash
python analysis.py --dataset data/dataset1 --output results/dataset1
python analysis.py --dataset data/dataset2 --output results/dataset2
```

Outputs per dataset:

- `results/dataset*/results.csv` — predictions + XAI faithfulness metrics
- `results/dataset*/xai_summary.json` — aggregated summary
- `results/dataset*/artifacts/` — Grad-CAM / LIME overlays

Optional flags:

```bash
python analysis.py --dataset data/dataset1 --output results/dataset1 --lime-samples 150
python analysis.py --dataset data/dataset1 --output results/dataset1 --skip-lime
```

---

## 7. Streamlit demo (optional)

Create `.env` in the project root (not committed):

```env
GEMINI_API_KEY=your_key_here
# LLM_PROVIDER=gemini
```

```bash
streamlit run app.py
```

Open `http://localhost:8501` — single-image analysis with Grad-CAM, LIME, metrics, and optional Gemini audit.

---

## 8. External resources

| Resource | URL |
|----------|-----|
| DeepfakeBench | https://github.com/SCLBD/DeepfakeBench |
| UCF + weights | https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1 |
| Dataset 1 | https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces |
| Dataset 2 | https://huggingface.co/datasets/OpenRL/DeepFakeFace |

---

## License & attribution

UCF detector and DeepfakeBench are from [SCLBD/DeepfakeBench](https://github.com/SCLBD/DeepfakeBench). This repository contains only our XAI pipeline on top of the pretrained UCF model; we do not redistribute weights or datasets.
