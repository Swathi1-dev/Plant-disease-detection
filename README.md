# 🌿 Plant Disease Detection & Diagnosis System

An end-to-end computer vision system that classifies plant leaf diseases from images,
explains *why* it made that prediction using Grad-CAM, and serves predictions through
a production-style REST API with a web demo.

## Why this project
This isn't just a Jupyter notebook that trains a classifier. It demonstrates the full
lifecycle a real ML engineer owns:

| Stage | What's included |
|---|---|
| Problem framing | Real-world use case (agriculture, crop loss prevention) |
| EDA | Class balance, image stats, sample visualization |
| Data pipeline | Augmentation, train/val/test splits, `torch.utils.data.Dataset` |
| Modeling | Transfer learning (EfficientNet-B0), fine-tuning, learning rate scheduling |
| Explainability | Grad-CAM heatmaps — shows *where* the model is looking |
| Experiment tracking | MLflow for metrics/params/artifacts |
| Evaluation | Accuracy, F1, confusion matrix, per-class report |
| Serving | FastAPI REST endpoint with image upload |
| Demo UI | Streamlit app for non-technical users |
| Deployment | Dockerized, docker-compose, ready for Render/HuggingFace Spaces/AWS |
| CI/CD | GitHub Actions: lint, test, build on push |
| Testing | Unit tests for API and data pipeline |

## Architecture

```
Image Upload → FastAPI → Preprocessing → EfficientNet-B0 → Prediction + Confidence
                                                 ↓
                                          Grad-CAM Heatmap
                                                 ↓
                                     JSON response / Streamlit UI
```

## Dataset
[PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) — ~54,000
labeled images across 38 classes (14 crop species, healthy + diseased). Free on Kaggle.
See `data/README.md` for download instructions.

## Quickstart

```bash
# 1. Clone & install
git clone <your-repo-url>
cd plant-disease-detection
pip install -r requirements.txt

# 2. Get the data (see data/README.md), place it in data/raw/

# 3. Train (use Colab/Kaggle GPU — see notebooks/01_EDA_and_Training.ipynb)
python src/train.py --epochs 15 --batch-size 32

# 4. Evaluate
python src/evaluate.py --model-path models/best_model.pth

# 5. Run the API
uvicorn api.main:app --reload --port 8000

# 6. Run the demo UI
streamlit run app/streamlit_app.py

# 7. Or run everything via Docker
docker-compose up --build
```

## Results (fill in after training)
| Metric | Score |
|---|---|
| Test Accuracy | XX.X% |
| Macro F1 | 0.XX |
| Inference time (CPU) | XXms |

## Project Structure
```
plant-disease-detection/
├── src/            # training, model, data pipeline, Grad-CAM
├── api/            # FastAPI serving layer
├── app/            # Streamlit demo
├── tests/          # unit tests
├── notebooks/      # EDA + training notebook
├── models/         # saved checkpoints (gitignored)
├── data/           # dataset (gitignored)
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## Resume Bullet Points
See `RESUME_BULLETS.md` for ready-to-use bullets tailored to this project.

## License
MIT
