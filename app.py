"""
Streamlit UI: UCF + Grad-CAM + LIME + faithfulness metrics + LLM audit.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

# ---------------------------------------------------------------------------
# Denetim API: "gemini" veya "groq"
# ---------------------------------------------------------------------------
LLM_PROVIDER = "gemini"

load_dotenv()

_THEME = {
    "panel": "#ffffff",
    "border": "#e2e8f0",
    "text": "#1e293b",
    "muted": "#64748b",
    "accent": "#2563eb",
    "gradcam": "#7c3aed",
    "lime": "#0891b2",
    "real": "#16a34a",
    "fake": "#dc2626",
}


def _inject_styles() -> None:
    t = _THEME
    st.markdown(
        f"""
<style>
.block-container {{ padding-top: 1.25rem; max-width: 1180px; }}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none; }}

.pred-box {{
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin: 0.75rem 0 1rem 0;
    border: 1px solid {t['border']};
    background: #f8fafc;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
}}
.pred-box.real {{ border-color: #bbf7d0; background: #f0fdf4; }}
.pred-box.fake {{ border-color: #fecaca; background: #fef2f2; }}
.pred-box .label {{ font-size: 1.35rem; font-weight: 700; }}
.pred-box .label.real {{ color: {t['real']}; }}
.pred-box .label.fake {{ color: {t['fake']}; }}
.pred-box .conf {{ font-size: 1.5rem; font-weight: 700; color: {t['text']}; }}

.method-card {{
    border: 1px solid {t['border']};
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.35rem;
    background: #fff;
    text-align: center;
}}
.method-card .name {{ font-weight: 700; font-size: 0.95rem; }}
.method-card .cat {{ font-size: 0.78rem; color: {t['muted']}; }}
.method-card.gradcam {{ border-top: 3px solid {t['gradcam']}; }}
.method-card.lime {{ border-top: 3px solid {t['lime']}; }}

.audit-box {{
    background: #f8fafc;
    border: 1px solid {t['border']};
    border-left: 4px solid {t['accent']};
    border-radius: 8px;
    padding: 1rem 1.15rem;
    margin: 0.75rem 0;
    line-height: 1.6;
    color: {t['text']};
}}
.audit-box strong {{ color: {t['accent']}; }}

.metric-hint {{
    font-size: 0.82rem;
    color: {t['muted']};
    margin-top: -0.35rem;
}}
</style>
""",
        unsafe_allow_html=True,
    )


def _render_prediction(label: str, confidence: float) -> None:
    cls = "real" if label == "real" else "fake"
    tr = "Gerçek" if label == "real" else "Sahte"
    pct = confidence * 100.0
    st.markdown(
        f'<div class="pred-box {cls}">'
        f'<div><div class="label {cls}">{tr}</div>'
        f'<span style="color:{_THEME["muted"]};font-size:0.9rem;">Model tahmini</span></div>'
        f'<div class="conf">{pct:.1f}%</div></div>',
        unsafe_allow_html=True,
    )


def _render_method_badge(name: str, category: str, variant: str) -> None:
    st.markdown(
        f'<div class="method-card {variant}">'
        f'<div class="name">{name}</div>'
        f'<div class="cat">{category}</div></div>',
        unsafe_allow_html=True,
    )


def _render_audit(text: str, provider: str) -> None:
    safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(
        f'<div class="audit-box"><strong>{provider.capitalize()} denetimi</strong><br><br>{safe}</div>',
        unsafe_allow_html=True,
    )


def _style_figure(fig: plt.Figure) -> None:
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.set_facecolor("white")
        ax.tick_params(colors=_THEME["muted"])
        ax.xaxis.label.set_color(_THEME["muted"])
        ax.yaxis.label.set_color(_THEME["muted"])
        ax.title.set_color(_THEME["text"])
        for spine in ax.spines.values():
            spine.set_color(_THEME["border"])


st.set_page_config(
    page_title="Deepfake XAI",
    layout="wide",
)


def _active_llm_provider() -> str:
    name = os.getenv("LLM_PROVIDER", LLM_PROVIDER).strip().lower()
    if name not in ("gemini", "groq"):
        raise ValueError(f"Geçersiz LLM_PROVIDER: {name!r}. 'gemini' veya 'groq' kullanın.")
    return name


from analysis import _accuracy_breakdown
from inference import UCFInference, _project_root
from xai import (
    create_predict_fn,
    generate_heatmap,
    generate_lime_explanation,
    get_target_layer,
    lime_overlay_for_display,
    load_rgb01,
    save_heatmap_outputs,
)
from xai_metrics import compare_saliency_maps, evaluate_explanation


def _default_paths() -> Tuple[Path, Path]:
    root = _project_root()
    return (
        root / "DeepfakeBench" / "training" / "pretrained" / "ucf_best.pth",
        root / "DeepfakeBench" / "training" / "config" / "detector" / "ucf.yaml",
    )


@st.cache_resource
def _load_ucf() -> UCFInference:
    weights, cfg = _default_paths()
    return UCFInference(weights_path=weights, config_path=cfg)


def _pil_to_jpeg_data_url(img: Image.Image) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _audit_prompt(prediction: str, confidence: float, metrics: dict[str, float]) -> str:
    pct = confidence * 100.0
    return f"""Sen bir yapay zeka denetçisisin. Sana üç görsel verildi:
1. Orijinal yüz görseli
2. Grad-CAM overlay (gradient tabanlı, model-specific açıklama)
3. LIME overlay (perturbation tabanlı, model-agnostic açıklama)

Model tahmini: {prediction}, güven: {pct:.1f}%

Sayısal faithfulness metrikleri (bu görsel için):
- Grad-CAM deletion AUC: {metrics.get('gradcam_deletion_auc', 0):.3f} (düşük = önemli bölgeler silinince güven hızlı düşüyor)
- LIME deletion AUC: {metrics.get('lime_deletion_auc', 0):.3f}
- Grad-CAM insertion AUC: {metrics.get('gradcam_insertion_auc', 0):.3f} (yüksek = önemli bölgeler eklenince güven hızlı artıyor)
- LIME insertion AUC: {metrics.get('lime_insertion_auc', 0):.3f}
- İki yöntem uyumu (Spearman): {metrics.get('agreement_spearman', 0):.3f}

Lütfen şunları analiz et:
1. İki XAI yöntemi tutarlı mı? Yüz/deepfake izlerine mi bakıyorlar?
2. Alakasız bölgelere (arka plan, saç, kenar) odaklanma var mı?
3. Metrikler açıklamaların modele ne kadar sadık olduğunu destekliyor mu?
4. Bu tahmine güvenilir mi?

Teknik olmayan bir kullanıcının anlayacağı şekilde, max 180 kelime ile açıkla."""


def _audit_images(
    original_image_path: str | Path,
    gradcam_overlay_path: str | Path,
    lime_overlay_path: str | Path,
) -> Tuple[Image.Image, Image.Image, Image.Image]:
    img1 = Image.open(Path(original_image_path)).convert("RGB")
    for path in (gradcam_overlay_path, lime_overlay_path):
        ov_bgr = cv2.imread(str(path))
        if ov_bgr is None:
            raise FileNotFoundError(f"Overlay okunamadı: {path}")
    img2 = Image.fromarray(cv2.cvtColor(cv2.imread(str(gradcam_overlay_path)), cv2.COLOR_BGR2RGB))
    img3 = Image.fromarray(cv2.cvtColor(cv2.imread(str(lime_overlay_path)), cv2.COLOR_BGR2RGB))
    return img1, img2, img3


def _get_llm_audit_gemini(
    original_image_path: str | Path,
    gradcam_overlay_path: str | Path,
    lime_overlay_path: str | Path,
    prediction: str,
    confidence: float,
    metrics: dict[str, float],
) -> str:
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY tanımlı değil (.env dosyasına ekleyin).")

    model_id = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_id)

    prompt = _audit_prompt(prediction, confidence, metrics)
    img1, img2, img3 = _audit_images(original_image_path, gradcam_overlay_path, lime_overlay_path)

    response = model.generate_content([prompt, img1, img2, img3])
    try:
        t = response.text
        if t:
            return t.strip()
    except ValueError:
        pass
    if response.candidates:
        parts = response.candidates[0].content.parts
        return "".join(getattr(p, "text", "") for p in parts).strip()
    raise RuntimeError("Gemini yanıtı boş veya engellendi (safety).")


def _get_llm_audit_groq(
    original_image_path: str | Path,
    gradcam_overlay_path: str | Path,
    lime_overlay_path: str | Path,
    prediction: str,
    confidence: float,
    metrics: dict[str, float],
) -> str:
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY tanımlı değil (.env dosyasına ekleyin).")

    model_id = os.getenv(
        "GROQ_MODEL",
        "meta-llama/llama-4-scout-17b-16e-instruct",
    )
    client = Groq(api_key=api_key)

    prompt = _audit_prompt(prediction, confidence, metrics)
    img1, img2, img3 = _audit_images(original_image_path, gradcam_overlay_path, lime_overlay_path)

    completion = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _pil_to_jpeg_data_url(img1)}},
                    {"type": "image_url", "image_url": {"url": _pil_to_jpeg_data_url(img2)}},
                    {"type": "image_url", "image_url": {"url": _pil_to_jpeg_data_url(img3)}},
                ],
            }
        ],
        max_completion_tokens=512,
        temperature=0.6,
    )

    text = (completion.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Groq yanıtı boş.")
    return text


def get_llm_audit(
    original_image_path: str | Path,
    gradcam_overlay_path: str | Path,
    lime_overlay_path: str | Path,
    prediction: str,
    confidence: float,
    metrics: dict[str, float],
) -> str:
    provider = _active_llm_provider()
    if provider == "gemini":
        return _get_llm_audit_gemini(
            original_image_path,
            gradcam_overlay_path,
            lime_overlay_path,
            prediction,
            confidence,
            metrics,
        )
    return _get_llm_audit_groq(
        original_image_path,
        gradcam_overlay_path,
        lime_overlay_path,
        prediction,
        confidence,
        metrics,
    )


def _render_faithfulness_cards(metrics: dict[str, float]) -> None:
    st.markdown("**XAI faithfulness metrikleri** (bu görsel)")
    st.caption(
        "Deletion AUC ↓ daha iyi · Insertion AUC ↑ daha iyi · Spearman ↑ iki yöntem daha uyumlu"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Grad-CAM Del. AUC", f"{metrics['gradcam_deletion_auc']:.3f}")
    c2.metric("LIME Del. AUC", f"{metrics['lime_deletion_auc']:.3f}")
    c3.metric("Grad-CAM Ins. AUC", f"{metrics['gradcam_insertion_auc']:.3f}")
    c4.metric("LIME Ins. AUC", f"{metrics['lime_insertion_auc']:.3f}")
    c5.metric("Uyum (Spearman)", f"{metrics['agreement_spearman']:.3f}")

    c6, c7, c8 = st.columns(3)
    c6.metric("Grad-CAM Avg. Drop", f"{metrics['gradcam_average_drop']:.3f}")
    c7.metric("LIME Avg. Drop", f"{metrics['lime_average_drop']:.3f}")
    c8.metric("IoU@10% (üst pikseller)", f"{metrics['agreement_iou_top10']:.3f}")


def _tab_single_image() -> None:
    st.subheader("Tekil görsel analizi")
    up = st.file_uploader("Yüz görseli (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if up is None:
        st.info("Analiz için bir yüz fotoğrafı yükleyin.")
        return

    try:
        inf = _load_ucf()
    except Exception as e:
        st.error(f"Hata: {e}")
        return

    suffix = Path(up.name).suffix.lower() or ".png"
    if suffix not in {".jpg", ".jpeg", ".png"}:
        st.error("Desteklenmeyen dosya türü.")
        return

    tmp_dir = Path(tempfile.mkdtemp(prefix="streamlit_ucf_"))
    src_path = tmp_dir / f"upload{suffix}"
    src_path.write_bytes(up.getbuffer())

    pred: Optional[dict[str, Any]] = None
    with st.spinner("Model tahmini yapılıyor…"):
        try:
            pred = inf.predict(src_path)
        except Exception as e:
            st.error(f"Hata: {e}")
            return

    _render_prediction(pred["label"], float(pred["confidence"]))

    layer = get_target_layer(inf.model)
    mean = tuple(float(x) for x in inf.config["mean"])
    std = tuple(float(x) for x in inf.config["std"])
    target_cat = 1 if pred["label"] == "fake" else 0
    rgb01 = load_rgb01(src_path, inf._resolution)
    predict_fn = create_predict_fn(
        inf.model,
        inf.device,
        mean=mean,
        std=std,
        resolution=inf._resolution,
    )

    with st.spinner("Grad-CAM üretiliyor…"):
        try:
            tensor = inf.preprocess(src_path).to(inf.device)
            grad_hm, grad_ov = generate_heatmap(
                inf.model,
                tensor,
                layer,
                target_category=target_cat,
                denorm_mean=mean,
                denorm_std=std,
            )
            _, _, grad_over_path = save_heatmap_outputs(
                src_path, grad_hm, grad_ov, tmp_dir, prefix="gradcam"
            )
        except Exception as e:
            st.error(f"Grad-CAM hatası: {e}")
            return

    with st.spinner("LIME üretiliyor (birkaç dakika sürebilir)…"):
        try:
            lime_hm, lime_ov = generate_lime_explanation(
                predict_fn,
                rgb01,
                target_category=target_cat,
                num_samples=600,
            )
            _, _, lime_over_path = save_heatmap_outputs(
                src_path, lime_hm, lime_ov, tmp_dir, prefix="lime"
            )
        except Exception as e:
            st.error(f"LIME hatası: {e}")
            return

    with st.spinner("Faithfulness metrikleri hesaplanıyor…"):
        grad_m = evaluate_explanation(predict_fn, rgb01, grad_hm, target_cat, steps=8)
        lime_m = evaluate_explanation(predict_fn, rgb01, lime_hm, target_cat, steps=8)
        agree = compare_saliency_maps(grad_hm, lime_hm)
        metrics = {
            "gradcam_deletion_auc": grad_m["deletion_auc"],
            "gradcam_insertion_auc": grad_m["insertion_auc"],
            "gradcam_average_drop": grad_m["average_drop"],
            "lime_deletion_auc": lime_m["deletion_auc"],
            "lime_insertion_auc": lime_m["insertion_auc"],
            "lime_average_drop": lime_m["average_drop"],
            "agreement_spearman": agree["spearman"],
            "agreement_iou_top10": agree["iou_top10"],
        }

    st.markdown("**Görsel karşılaştırma — iki XAI kategorisi**")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(Image.open(src_path), caption="Orijinal", width="stretch")
    with c2:
        _render_method_badge("Grad-CAM", "Gradient · model-specific", "gradcam")
        st.image(grad_ov, caption="Grad-CAM overlay", width="stretch")
    with c3:
        _render_method_badge("LIME", "Perturbation · model-agnostic", "lime")
        st.image(lime_ov, caption="LIME overlay", width="stretch")

    _render_faithfulness_cards(metrics)

    provider = _active_llm_provider()
    with st.spinner(f"{provider.capitalize()} denetim raporu hazırlanıyor…"):
        try:
            audit_text = get_llm_audit(
                src_path,
                grad_over_path,
                lime_over_path,
                pred["label"],
                float(pred["confidence"]),
                metrics,
            )
        except Exception as e:
            st.error(f"LLM hatası: {e}")
            audit_text = ""

    if audit_text:
        _render_audit(audit_text, provider)

    with st.expander("Ham heatmap'ler"):
        ec1, ec2 = st.columns(2)
        with ec1:
            st.image(np.uint8(255 * grad_hm), caption="Grad-CAM heatmap", width="stretch")
        with ec2:
            st.image(np.uint8(255 * lime_hm), caption="LIME heatmap", width="stretch")


_DATASET_CHOICES = {
    "Dataset 1 — StyleGAN": "dataset1",
    "Dataset 2 — Stable Diffusion": "dataset2",
}


def _overlay_col(df: pd.DataFrame, method: str) -> str:
    col = f"{method}_overlay_path"
    if col in df.columns:
        return col
    if method == "gradcam" and "overlay_path" in df.columns:
        return "overlay_path"
    return col


def _has_xai_metrics(df: pd.DataFrame) -> bool:
    return "gradcam_deletion_auc" in df.columns and "lime_deletion_auc" in df.columns


def _render_xai_summary_tables(summary: dict[str, Any]) -> None:
    """Readable tables from ``xai_summary.json``."""
    st.markdown("##### Özet tablolar")

    det = summary.get("detector_accuracy", {})
    det_df = pd.DataFrame(
        [
            {"Metrik": "Genel doğruluk", "Değer": f"{det.get('overall', 0):.1%}"},
            {"Metrik": "Gerçek sınıfı doğruluğu", "Değer": f"{det.get('real', 0):.1%}"},
            {"Metrik": "Sahte sınıfı doğruluğu", "Değer": f"{det.get('fake', 0):.1%}"},
            {"Metrik": "Örnek sayısı", "Değer": str(summary.get("n_samples", "—"))},
        ]
    )
    st.markdown("**Detector (UCF)** — model sınıflandırma performansı")
    st.dataframe(det_df, hide_index=True, width="stretch")

    faith_labels = {
        "deletion_auc_mean": ("Deletion AUC", "↓ düşük daha iyi"),
        "insertion_auc_mean": ("Insertion AUC", "↑ yüksek daha iyi"),
        "average_drop_mean": ("Average Drop", "↑ yüksek daha iyi"),
        "average_increase_mean": ("Average Increase", "↑ yüksek daha iyi"),
    }
    gc = summary.get("gradcam_faithfulness", {})
    lm = summary.get("lime_faithfulness", {})
    if gc and lm:
        rows = []
        for key, (label, hint) in faith_labels.items():
            rows.append(
                {
                    "Metrik": label,
                    "Yorum": hint,
                    "Grad-CAM": f"{gc.get(key, 0):.4f}",
                    "LIME": f"{lm.get(key, 0):.4f}",
                }
            )
        st.markdown("**XAI faithfulness** — açıklamanın modele sadakati (accuracy değil)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    agree = summary.get("cross_method_agreement", {})
    if agree:
        agree_df = pd.DataFrame(
            [
                {
                    "Metrik": "Spearman korelasyonu",
                    "Değer": f"{agree.get('spearman_mean', 0):.4f}",
                    "Yorum": "↑ iki yöntem benzer bölgeleri işaret ediyor",
                },
                {
                    "Metrik": "IoU @ top %10",
                    "Değer": f"{agree.get('iou_top10_mean', 0):.4f}",
                    "Yorum": "↑ en önemli pikseller örtüşüyor",
                },
            ]
        )
        st.markdown("**Grad-CAM ↔ LIME uyumu**")
        st.dataframe(agree_df, hide_index=True, width="stretch")

    with st.expander("Ham JSON (xai_summary.json)"):
        st.json(summary)


def _tab_dataset_results() -> None:
    st.subheader("Dataset sonuçları")

    root = _project_root()
    choice = st.radio(
        "Dataset",
        options=list(_DATASET_CHOICES.keys()),
        horizontal=True,
    )

    result_dir = root / "results" / _DATASET_CHOICES[choice]
    csv_path = result_dir / "results.csv"
    summary_path = result_dir / "xai_summary.json"

    if not csv_path.is_file():
        st.warning("Önce batch analizi çalıştırın.")
        st.code(
            "python analysis.py --dataset data/dataset1 --output results/dataset1",
            language="bash",
        )
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        st.error(f"Hata: {e}")
        return

    required = {"image_path", "true_label", "predicted_label", "confidence"}
    if not required.issubset(df.columns):
        st.error(f"results.csv beklenen kolonları içermiyor: {required}")
        return

    grad_col = _overlay_col(df, "gradcam")
    lime_col = _overlay_col(df, "lime")

    st.markdown("#### 1) Detector performansı (UCF)")
    acc_real, acc_fake, acc_all = _accuracy_breakdown(df)
    m_real = df["true_label"] == "real"
    m_fake = df["true_label"] == "fake"
    c_real = int((m_real & (df["predicted_label"] == df["true_label"])).sum())
    c_fake = int((m_fake & (df["predicted_label"] == df["true_label"])).sum())
    c_all = int((df["predicted_label"] == df["true_label"]).sum())
    n_real, n_fake, n_all = int(m_real.sum()), int(m_fake.sum()), len(df)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Genel doğruluk", f"{acc_all:.1%}", f"{c_all}/{n_all}")
    m2.metric("Gerçek sınıfı", f"{acc_real:.1%}", f"{c_real}/{n_real}")
    m3.metric("Sahte sınıfı", f"{acc_fake:.1%}", f"{c_fake}/{n_fake}")
    m4.metric("Toplam örnek", str(n_all))

    if _has_xai_metrics(df):
        st.markdown("#### 2) XAI faithfulness — nicel karşılaştırma")
        st.caption(
            "Bu metrikler **detector accuracy değil**, açıklamaların modele ne kadar sadık olduğunu ölçer."
        )

        if summary_path.is_file():
            with open(summary_path, encoding="utf-8") as f:
                summary = json.load(f)
            _render_xai_summary_tables(summary)

        xai_cols = st.columns(4)
        xai_cols[0].metric(
            "Grad-CAM Del. AUC (ort.)",
            f"{df['gradcam_deletion_auc'].mean():.3f}",
            help="Düşük = önemli pikseller silinince güven hızlı düşer",
        )
        xai_cols[1].metric(
            "LIME Del. AUC (ort.)",
            f"{df['lime_deletion_auc'].mean():.3f}",
        )
        xai_cols[2].metric(
            "Grad-CAM Ins. AUC (ort.)",
            f"{df['gradcam_insertion_auc'].mean():.3f}",
            help="Yüksek = önemli pikseller eklenince güven hızlı artar",
        )
        xai_cols[3].metric(
            "Uyum Spearman (ort.)",
            f"{df['agreement_spearman'].mean():.3f}",
        )

        metric_names = [
            "deletion_auc",
            "insertion_auc",
            "average_drop",
            "average_increase",
        ]
        labels = {
            "deletion_auc": "Deletion AUC",
            "insertion_auc": "Insertion AUC",
            "average_drop": "Average Drop",
            "average_increase": "Average Increase",
        }

        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, key in zip(axes.ravel(), metric_names):
            g = df[f"gradcam_{key}"].astype(float)
            l = df[f"lime_{key}"].astype(float)
            means = [g.mean(), l.mean()]
            ax.bar(["Grad-CAM", "LIME"], means, color=[_THEME["gradcam"], _THEME["lime"]], width=0.55)
            ax.set_title(labels[key])
            ax.set_ylabel("Ortalama")
            for i, v in enumerate(means):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        fig.suptitle("Grad-CAM vs LIME — faithfulness metrikleri", fontsize=12)
        fig.tight_layout()
        _style_figure(fig)
        st.pyplot(fig)
        plt.close(fig)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.hist(
            df["agreement_spearman"].astype(float),
            bins=20,
            color=_THEME["accent"],
            alpha=0.8,
            edgecolor="none",
        )
        ax2.set_xlabel("Spearman korelasyonu (Grad-CAM vs LIME)")
        ax2.set_ylabel("Örnek sayısı")
        ax2.set_title("Çapraz yöntem uyumu dağılımı")
        fig2.tight_layout()
        _style_figure(fig2)
        st.pyplot(fig2)
        plt.close(fig2)
    else:
        st.info(
            "Bu results.csv eski formatta (XAI metrikleri yok). "
            "`python analysis.py` ile yeniden üretin."
        )

    st.markdown("#### 3) Nitel örnekler (Grad-CAM + LIME)")
    st.caption(
        "Grad-CAM: gradient ısı haritası. LIME: superpixel önem haritası (renkli overlay). "
        "İkisi de **modelin tahmin gerekçesini** gösterir; Grad-CAM sürekli, LIME bölgesel olabilir."
    )
    if lime_col not in df.columns:
        st.caption("LIME overlay kolonu yok; yalnızca Grad-CAM gösteriliyor.")

    df_r = df[df["true_label"] == "real"]
    df_f = df[df["true_label"] == "fake"]
    n_show = 3
    pick_r = df_r.sample(n=min(n_show, len(df_r)), random_state=42) if len(df_r) else df_r
    pick_f = df_f.sample(n=min(n_show, len(df_f)), random_state=42) if len(df_f) else df_f

    def _show_sample_row(title: str, subset: pd.DataFrame) -> None:
        st.markdown(f"**{title}**")
        for _, row in subset.iterrows():
            cols = st.columns(3)
            cols[0].caption(f"Gerçek etiket: {row['true_label']} → tahmin: {row['predicted_label']}")
            gp = Path(row[grad_col]) if grad_col in row and pd.notna(row[grad_col]) else None
            lp = Path(row[lime_col]) if lime_col in row and pd.notna(row.get(lime_col)) else None
            with cols[0]:
                if gp and gp.is_file():
                    bgr = cv2.imread(str(gp.parent / gp.name.replace("_gradcam_overlay", "_gradcam_original")))
                    if bgr is None:
                        bgr = cv2.imread(str(row["image_path"]))
                    if bgr is not None:
                        st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), width="stretch")
            with cols[1]:
                if gp and gp.is_file():
                    bgr = cv2.imread(str(gp))
                    if bgr is not None:
                        st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Grad-CAM", width="stretch")
            with cols[2]:
                if lp and lp.is_file():
                    orig_for_lime = lp.parent / lp.name.replace("_lime_overlay", "_lime_original")
                    if not orig_for_lime.is_file():
                        orig_for_lime = Path(row["image_path"])
                    try:
                        lime_rgb = lime_overlay_for_display(lp, orig_for_lime)
                        st.image(lime_rgb, caption="LIME", width="stretch")
                    except Exception:
                        bgr = cv2.imread(str(lp))
                        if bgr is not None:
                            st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="LIME", width="stretch")
            if _has_xai_metrics(df):
                st.caption(
                    f"Del.AUC grad/lime: {row['gradcam_deletion_auc']:.3f} / {row['lime_deletion_auc']:.3f} · "
                    f"Spearman: {row['agreement_spearman']:.3f}"
                )
            st.divider()

    _show_sample_row("Gerçek etiketli örnekler", pick_r)
    _show_sample_row("Sahte etiketli örnekler", pick_f)

    st.markdown("#### 4) Detector güven dağılımı")
    fig3, ax3 = plt.subplots(figsize=(9, 4))
    conf_r = df.loc[m_real, "confidence"].astype(float)
    conf_f = df.loc[m_fake, "confidence"].astype(float)
    ax3.hist(
        conf_r,
        bins=20,
        alpha=0.65,
        label="Gerçek (true_label)",
        color=_THEME["real"],
        density=True,
        edgecolor="none",
    )
    ax3.hist(
        conf_f,
        bins=20,
        alpha=0.65,
        label="Sahte (true_label)",
        color=_THEME["fake"],
        density=True,
        edgecolor="none",
    )
    ax3.set_xlabel("Confidence (tahmin edilen sınıf)")
    ax3.set_ylabel("Yoğunluk")
    ax3.legend(loc="upper right")
    ax3.set_title("UCF confidence dağılımı")
    fig3.tight_layout()
    _style_figure(fig3)
    st.pyplot(fig3)
    plt.close(fig3)


def main() -> None:
    provider = _active_llm_provider()
    _inject_styles()

    st.title("Deepfake tespiti — UCF + Grad-CAM + LIME")
    st.caption(
        f"İki farklı XAI kategorisi (gradient vs perturbation), faithfulness metrikleri "
        f"ve {provider.capitalize()} ile nitel denetim."
    )

    tab1, tab2 = st.tabs(["Tekil analiz", "Dataset sonuçları"])
    with tab1:
        _tab_single_image()
    with tab2:
        _tab_dataset_results()


if __name__ == "__main__":
    main()
