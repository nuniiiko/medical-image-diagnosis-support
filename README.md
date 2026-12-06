# AI-Based Pre-Diagnosis Support System for Chest X-ray and Brain MRI

**Introduction to Intelligent Systems (Zeki Sistemlere Giriş) · Project 13**
Nurefşan Gökçen Tüysüz · Kerime Melda Değer · December 2026

A decision-support system that classifies **chest X-rays** (normal / pneumonia) and **brain MRIs** (glioma / meningioma / no tumour / pituitary), explains every prediction with a **Grad-CAM** heat map, and stores images, models, training runs and predictions in a **PostgreSQL** database. A **Streamlit** web app is used for new predictions, prediction history and model comparison.

> This is a student project. It supports the doctor and does **not** make a diagnosis.

## Results (test sets)

| Dataset | Model | Accuracy | Recall | F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Chest X-ray | SimpleCNN | 77.9% | 0.713 | 0.801 | 0.899 |
| Chest X-ray | MobileNetV2 | 86.7% | 0.997 | 0.904 | 0.984 |
| Chest X-ray | **DenseNet121** | **89.4%** | 0.985 | **0.921** | 0.983 |
| Brain MRI | SimpleCNN | 71.6% | 0.716 | 0.706 | 0.907 |
| Brain MRI | **DenseNet121** | **94.9%** | 0.949 | 0.949 | 0.987 |

Chest: pneumonia is the positive class. Brain: macro average over 4 classes.

![Brain MRI Grad-CAM examples](figures/brain_DenseNet121_gradcam_examples.png)

## Datasets

- **Chest X-Ray Images (Pneumonia)**, Kaggle: 5,856 paediatric X-rays, 2 classes (imbalanced).
- **Brain Tumor MRI Dataset**, Kaggle: 7,200 images, 4 classes (balanced).

The images are not in this repository. Download them from Kaggle into `~/proje13-data/chest_xray` and `~/proje13-data/brain_mri`.

## Method

- Images: grayscale → 3 channels, 224 × 224, ImageNet normalisation; augmentation (rotation, crop, brightness; horizontal flip for MRI only).
- Validation: 15% of training data, chest X-rays split **by patient** (StratifiedGroupKFold) to avoid leakage.
- Models: SimpleCNN (from scratch, 0.39 M parameters), DenseNet121 and MobileNetV2 (ImageNet, transfer learning in two stages).
- Training: Adam, class-weighted cross-entropy, early stopping on validation F1 (patience 3).
- Explainability: Grad-CAM on the last convolutional layer.

## Database

Six tables on PostgreSQL (Neon): `datasets`, `patients`, `images`, `models`, `training_runs`, `predictions`. All relations are one-to-many; patients are stored only as anonymous codes (e.g. P-00042). Schema: [`db/schema.sql`](db/schema.sql).

![ER diagram](figures/er_diagram.png)

Example: confusion matrix computed directly in SQL

```sql
SELECT i.true_label, p.predicted_label, COUNT(*) AS n
FROM predictions p JOIN images i USING (image_id)
WHERE i.split = 'test' AND p.model_id = 2
GROUP BY 1, 2;
```

## Project structure

| File | Purpose |
| --- | --- |
| `config.py` | Paths, classes, settings (reads `.env`) |
| `db/schema.sql`, `db/db.py` | Database schema and helper functions |
| `ingest.py` | Reads the images, makes the train/val/test split, writes them to the database |
| `data.py` | Transforms and PyTorch dataset that reads its image list from the database |
| `models.py` | SimpleCNN, DenseNet121, MobileNetV2 |
| `train.py` | Training, evaluation, figures; writes runs and predictions to the database |
| `gradcam_utils.py` | Grad-CAM heat maps |
| `app.py` | Streamlit app: new prediction, history, model comparison |
| `proje13_chest_colab.ipynb` | Training the chest X-ray models on Google Colab (GPU) |
| `figures/` | ROC curves, confusion matrices, training curves, Grad-CAM examples, metrics |

## How to run

```bash
pip install -r requirements.txt
cp env.ornek .env            # then put your own PostgreSQL address in .env
psql "$DATABASE_URL" -f db/schema.sql
python ingest.py --dataset all
python train.py --dataset brain --arch DenseNet121
streamlit run app.py
```

Trained weights (`weights/*.pt`) are not included because of GitHub's file size limit; run `train.py` to create them.
