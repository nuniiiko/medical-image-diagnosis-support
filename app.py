"""Proje 13 - Streamlit arayuzu.  Calistirma:  streamlit run app.py

Sayfalar:
  1) New prediction   : goruntu yukle -> tahmin + guven skoru + Grad-CAM -> DB'ye kaydet
  2) History          : uygulamadan yapilan tahminler (SQL sorgusu ile birlikte)
  3) Model comparison : training_runs tablosundaki metrikler + grafikler
"""
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from config import BASE_DIR, DATASETS, FIG_DIR, GRADCAM_DIR
from data import display_image, preprocess
from gradcam_utils import predict_with_gradcam
from models import ARCHS, load_trained, weights_path

LOW_CONF = 0.70
UPLOAD_DIR = BASE_DIR / "app_uploads"
MODALITY = {"Chest X-ray": "chest", "Brain MRI": "brain"}
LABEL_TEXT = {
    "NORMAL": "Normal", "PNEUMONIA": "Pneumonia",
    "glioma": "Glioma", "meningioma": "Meningioma",
    "notumor": "No tumor", "pituitary": "Pituitary tumor",
}

st.set_page_config(page_title="Medical Image Pre-Diagnosis Support", page_icon="🩺", layout="wide")


# ------------------------------------------------------------------ yardimcilar
@st.cache_resource(show_spinner="Loading model...")
def get_model(dataset: str, arch: str):
    return load_trained(dataset, arch, device="cpu")


def db_call(fn, *args, **kwargs):
    """DB'ye ulasilamazsa uygulama cokmesin."""
    try:
        return fn(*args, **kwargs), None
    except Exception as e:  # noqa: BLE001
        return None, str(e).splitlines()[0][:200]


def available_archs(dataset: str) -> list[str]:
    return [a for a in ARCHS if weights_path(dataset, a).exists()]


def model_id_for(dataset: str, arch: str):
    from db.db import list_models
    df = list_models(dataset)
    row = df[df["arch"] == arch]
    return int(row["model_id"].iloc[0]) if len(row) else None


# ------------------------------------------------------------------ kenar cubugu
st.sidebar.title("🩺 Pre-Diagnosis Support")
modality = st.sidebar.radio("Imaging type", list(MODALITY))
dataset = MODALITY[modality]
archs = available_archs(dataset)
arch = st.sidebar.selectbox("Model", archs, index=archs.index("DenseNet121") if "DenseNet121" in archs else 0) if archs else None
st.sidebar.caption("Classes: " + ", ".join(LABEL_TEXT[c] for c in DATASETS[dataset]["classes"]))
st.sidebar.warning("This is a **decision-support tool**, not a diagnosis. "
                   "The final decision always belongs to the physician.")

tab_pred, tab_hist, tab_cmp = st.tabs(["New prediction", "History", "Model comparison"])

# ------------------------------------------------------------------ 1) tahmin
with tab_pred:
    st.header(f"New prediction · {modality}")
    if not arch:
        st.error(f"No trained model found for {modality}. Expected a file like "
                 f"`weights/{dataset}_DenseNet121.pt`.")
    else:
        up = st.file_uploader("Upload an image (JPG / PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            raw = up.getvalue()
            img = Image.open(up).convert("RGB")
            model, classes = get_model(dataset, arch)
            probs, pred, _, overlay = predict_with_gradcam(model, arch, preprocess(img), display_image(img))
            label, conf = classes[pred], float(probs[pred])

            c1, c2 = st.columns(2)
            c1.image(img, caption="Original image", width="stretch")
            c2.image(overlay, caption=f"Grad-CAM · regions that drove the decision ({arch})",
                     width="stretch")

            m1, m2 = st.columns(2)
            m1.metric("Prediction", LABEL_TEXT.get(label, label))
            m2.metric("Confidence", f"{conf:.1%}")
            if conf < LOW_CONF:
                st.warning(f"Low confidence (< {LOW_CONF:.0%}). Please consult a radiologist.")
            st.bar_chart(pd.DataFrame({"probability": probs},
                                      index=[LABEL_TEXT.get(c, c) for c in classes]))

            # Ayni goruntu + model icin bir kez kaydet (Streamlit her tiklamada sayfayi yeniden calistirir)
            key = f"{hashlib.md5(raw).hexdigest()}_{dataset}_{arch}"
            saved = st.session_state.setdefault("saved", {})
            if key not in saved:
                UPLOAD_DIR.mkdir(exist_ok=True)
                GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
                fname = f"{key}{Path(up.name).suffix.lower()}"
                (UPLOAD_DIR / fname).write_bytes(raw)
                cam_path = GRADCAM_DIR / f"{key}.png"
                Image.fromarray(overlay).save(cam_path)
                mid, err = db_call(model_id_for, dataset, arch)
                if err or mid is None:
                    saved[key] = ("error", err or "model not registered in DB")
                else:
                    from db.db import save_app_prediction
                    res, err = db_call(save_app_prediction, dataset, f"app_uploads/{fname}",
                                       img.width, img.height, mid, label, conf,
                                       {c: round(float(p), 5) for c, p in zip(classes, probs)},
                                       str(cam_path.relative_to(BASE_DIR)))
                    saved[key] = ("error", err) if err else ("ok", res)
            status, info = saved[key]
            if status == "ok":
                st.success(f"Saved to database · prediction #{info[0]} · anonymous patient {info[1]}")
            else:
                st.error(f"Database offline, prediction not saved. ({info})")

# ------------------------------------------------------------------ 2) gecmis
with tab_hist:
    st.header("Prediction history")
    f1, f2 = st.columns(2)
    ds_filter = f1.selectbox("Imaging type", ["All", *MODALITY])
    low_only = f2.checkbox(f"Only low-confidence (< {LOW_CONF:.0%})")
    from db.db import fetch_history
    res, err = db_call(fetch_history, None if ds_filter == "All" else MODALITY[ds_filter], low_only, LOW_CONF)
    if err:
        st.error(f"Database offline: {err}")
    else:
        df, sql = res
        st.caption(f"{len(df)} records")
        st.dataframe(df, width="stretch", hide_index=True)
        with st.expander("SQL query used"):
            st.code(sql, language="sql")

# ------------------------------------------------------------------ 3) karsilastirma
with tab_cmp:
    st.header("Model comparison (test set)")
    from db.db import fetch_runs
    runs, err = db_call(fetch_runs)
    if err:
        st.error(f"Database offline: {err}")
    elif runs.empty:
        st.info("No training runs in the database yet.")
    else:
        show = runs[["modality", "arch", "accuracy", "precision", "recall", "f1", "roc_auc", "epochs", "train_time_sec"]].copy()
        show["train_time_sec"] = (show["train_time_sec"] / 60).round(1)
        show = show.rename(columns={"arch": "model", "roc_auc": "ROC-AUC", "train_time_sec": "train time (min)"})
        st.dataframe(show.style.format({c: "{:.3f}" for c in ["accuracy", "precision", "recall", "f1", "ROC-AUC"]}),
                     width="stretch", hide_index=True)
        chart = runs.assign(model=runs["modality"] + " · " + runs["arch"]).set_index("model")[["accuracy", "f1", "roc_auc"]]
        st.bar_chart(chart, stack=False)
        st.caption("Chest X-ray: binary metrics (positive class = pneumonia). Brain MRI: macro average over 4 classes.")

    st.subheader("Figures")
    for _, r in (runs.iterrows() if runs is not None and not runs.empty else []):
        tag = f"{r['dataset']}_{r['arch']}"
        imgs = [FIG_DIR / f"{tag}_{k}.png" for k in ("confusion", "roc", "curves")]
        if any(p.exists() for p in imgs):
            st.markdown(f"**{r['modality']} · {r['arch']}**")
            cols = st.columns(3)
            for col, p in zip(cols, imgs):
                if p.exists():
                    col.image(str(p), width="stretch")
