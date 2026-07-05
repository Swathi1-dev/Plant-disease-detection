# Resume Bullet Points

Pick 2-4 depending on space. Fill in the [XX%] numbers after you actually train
and evaluate — never put fabricated metrics on a resume.

## Project title
**Plant Disease Detection & Diagnosis System** | Python, PyTorch, FastAPI, Docker, MLflow

## Bullets (choose based on the role you're targeting)

**For ML/Data Science roles:**
- Built an end-to-end computer vision pipeline using transfer learning (EfficientNet-B0)
  to classify 38 plant leaf diseases across 14 crop species, achieving [XX]% test
  accuracy and [0.XX] macro F1-score on a held-out test set of ~8,000 images.
- Implemented Grad-CAM explainability to visualize model decision regions, improving
  stakeholder trust and enabling error analysis on misclassified samples.
- Designed a progressive fine-tuning strategy (frozen backbone → full fine-tuning) with
  learning rate scheduling and early stopping, reducing training time by [XX]% while
  maintaining accuracy.
- Tracked 15+ experiments (hyperparameters, metrics, artifacts) using MLflow to enable
  reproducible model comparison and selection.

**For ML Engineering / MLOps-leaning roles:**
- Deployed a PyTorch image classification model as a production REST API using FastAPI,
  with request validation, error handling, and automatic OpenAPI documentation.
- Containerized the training and serving pipeline with Docker and docker-compose,
  enabling one-command deployment across environments.
- Built a CI/CD pipeline with GitHub Actions running automated linting, unit tests, and
  Docker image builds on every push, catching regressions before deployment.
- Wrote unit tests for the API and data pipeline achieving [XX]% coverage, ensuring
  reliability of the serving layer independent of model availability.

**For Full-stack/Product-facing roles:**
- Built a Streamlit web application allowing non-technical users to upload leaf photos
  and receive real-time disease diagnoses with visual explanations (Grad-CAM heatmaps).
- Designed the system architecture end-to-end: data pipeline, model training,
  explainability layer, REST API, and user-facing demo — deployable via Docker to any
  cloud provider.

## One-liner for a portfolio/LinkedIn "Projects" section
> Plant Disease Detection System — an explainable, deployed computer vision pipeline
> (PyTorch + FastAPI + Docker) that diagnoses 38 crop diseases from leaf images with
> Grad-CAM visual explanations. [GitHub link] [Live demo link]

## Interview talking points
Be ready to explain, in your own words:
1. **Why EfficientNet-B0 over training from scratch?** Limited data (~54K images across
   38 classes) makes transfer learning far more sample-efficient than training a CNN
   from random init.
2. **Why Grad-CAM?** It's a post-hoc, model-agnostic way to visualize which pixels drove
   a CNN's prediction — critical for trust in a domain where a wrong diagnosis has
   real agricultural cost.
3. **Why progressive unfreezing?** Freezing the backbone initially prevents destroying
   pretrained ImageNet features while the new classification head is still random and
   producing large gradients early in training.
4. **What would you improve with more time?** e.g., handle class imbalance with
   weighted loss or focal loss, add TTA (test-time augmentation), quantize the model
   for faster edge inference, add active learning for hard examples.
