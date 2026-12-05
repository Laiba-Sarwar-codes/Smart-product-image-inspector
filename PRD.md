# Product Requirements Document (PRD)

# Smart Product Image Inspector

### Industrial Surface Defect Classification and Localization System

**Version:** 1.0\
**Project Type:** Digital Image Processing + Machine Learning\
**Development Deadline:** One Day\
**Development Environment:** VS Code\
**Programming Language:** Python 3.11\
**Frontend:** React + TypeScript + Tailwind CSS\
**Backend:** FastAPI\
**Dataset:** KolektorSDD (Option A)\
**Primary Focus:** Digital Image Processing

---

# 1. Project Overview

## 1.1 Project Description

Smart Product Image Inspector is a computer-vision-based industrial inspection application that analyzes product surface images to identify defects.

The application combines Digital Image Processing (DIP), classical machine learning and an interactive web dashboard.

Users can upload industrial surface images, apply image-processing operations, classify products as normal or defective, and visualize suspicious defect locations.

The system will use classical image-processing techniques for defect localization instead of training a deep-learning object-detection model.

## 1.2 Problem Statement

Manual inspection of industrial products can be slow, repetitive and inconsistent.

Surface defects such as scratches, cracks, spots and irregularities may be difficult to identify through manual inspection.

This project demonstrates how Digital Image Processing and Machine Learning can assist in automated visual inspection.

## 1.3 Proposed Solution

Develop a web-based inspection system that:

1. Accepts industrial surface images.
2. Performs image preprocessing.
3. Applies multiple Digital Image Processing techniques.
4. Extracts visual features using HOG.
5. Classifies images using SVM and Random Forest.
6. Identifies suspicious defect regions using OpenCV.
7. Highlights candidate regions using contours and bounding boxes.
8. Evaluates classification and localization performance.
9. Displays all results through a modern React dashboard.

## 1.4 Main Objectives

- Demonstrate practical Digital Image Processing concepts.
- Implement classical machine-learning classification.
- Compare SVM and Random Forest.
- Perform defect localization using traditional computer vision.
- Visualize image-processing stages.
- Evaluate the system using appropriate performance metrics.
- Build a complete frontend and backend application.

## 1.5 Project Scope

The application will focus on one industrial surface-defect dataset and binary classification.

**Classification classes:**
- Normal
- Defective

**Localization output:**
- Suspicious defect mask.
- Defect contours.
- Candidate bounding boxes.
- Defect coordinates.
- Localization evaluation against ground-truth annotations where available.

This is an academic prototype, not a certified industrial inspection solution.

---

# 2. Dataset Specification

## 2.1 Selected Dataset

**KolektorSDD — Original Dataset (Option A)**

Official source: https://www.vicos.si/resources/kolektorsdd/

Previously reported dataset statistics:
- Total images: 399.
- Normal images: 347.
- Defective images: 52.

These figures and the exact annotation formats must be verified against the downloaded official release before implementation.

## 2.2 Dataset Requirements

The application must support:

- Normal image samples.
- Defective image samples.
- Pixel-level defect annotations.
- Available bounding-box annotations.
- Official dataset split information.

The developer must inspect the downloaded archive before assuming its folder structure.

## 2.3 Dataset Preparation

The dataset preparation module must:

1. Load image files.
2. Identify normal and defective labels.
3. Identify corresponding annotation masks.
4. Verify image-mask alignment.
5. Check image dimensions and data formats.
6. Detect missing or invalid images.
7. Prepare the training and evaluation data.
8. Preserve the official dataset splits.

## 2.4 Data Leakage Prevention

The dataset contains images that may belong to the same physical object.

Therefore:
- Prefer official dataset folds.
- Keep images belonging to the same physical object together.
- Do not randomly distribute related images across training and testing.
- Never use held-out test data for model tuning.
- Apply identical evaluation splits when comparing classifiers.

## 2.5 Class Imbalance

The dataset contains significantly more normal images than defective images.

The system must consider:
- Class-weight balancing.
- Stratified or group-aware validation where compatible with official folds.
- Defective-class precision and recall.
- F1-score.
- Confusion matrix.

Accuracy alone must not be used to judge model performance.

---

# 3. Final Technology Stack

## 3.1 Frontend

| Technology | Purpose |
|---|---|
| React 19 | Component-based frontend |
| TypeScript | Type safety |
| Vite | Development server and build tool |
| Tailwind CSS | Styling and responsive layout |
| React Router | Page navigation |
| Axios | Backend API communication |
| Recharts | Interactive charts |
| Lucide React | Icons |
| React Dropzone or native file input | Image upload |

## 3.2 Backend

| Technology | Purpose |
|---|---|
| Python 3.11 | Main backend language |
| FastAPI | REST API |
| Uvicorn | ASGI server |
| Pydantic | Request and response validation |
| OpenCV | Digital Image Processing |
| NumPy | Image arrays and calculations |
| scikit-image | HOG feature extraction |
| scikit-learn | SVM and Random Forest |
| Pillow | Image handling |
| Matplotlib | Image and metric visualization |
| Pandas | Dataset and history management |
| Joblib | Model persistence |
| pytest | Automated testing |

## 3.3 Explicitly Excluded Technologies

Do not introduce the following into the mandatory MVP:

- YOLO training.
- Ultralytics.
- PyTorch.
- TensorFlow.
- Streamlit.
- React-to-Python direct execution mechanisms.
- PostgreSQL.
- MongoDB.
- Redis.
- Docker.
- Microservices.

The system must use a simple React + FastAPI architecture.

---

# 4. System Architecture

## 4.1 High-Level Architecture

```
REACT FRONTEND
       |
       | HTTP REST API
       |
FASTAPI BACKEND
       |
       |-- Image Validation
       |-- Inspection Service
       |-- Preprocessing Engine
       |-- DIP Engine
       |-- HOG Feature Extraction
       |-- SVM Classifier
       |-- Random Forest Classifier
       |-- Defect Localization Engine
       |-- Evaluation Engine
       |-- History Management
       |
RESULTS RETURNED TO FRONTEND
       |
REACT VISUALIZATION AND DASHBOARD
```

---

# 5. Machine-Learning Classification

## 5.1 Feature Extraction: HOG

Use Histogram of Oriented Gradients. Library: `skimage.feature.hog`

## 5.2 Model 1: Support Vector Machine

Library: `sklearn.svm.SVC`

## 5.3 Model 2: Random Forest

Library: `sklearn.ensemble.RandomForestClassifier`

## 5.4 Model Comparison

Compare both models using accuracy, precision, recall, F1-score, confusion matrix, and defective-class recall.

## 5.5 Model Persistence

Store models under `saved_models/`.

---

# 6. Defect Localization Engine

Use classical computer vision: thresholding, edge detection, morphological operations, contour detection, connected components, bounding rectangles.

---

# 7. Backend Architecture — FastAPI

Required API endpoints:
- `GET /api/health`
- `POST /api/inspect`
- `POST /api/dip/process`
- `GET /api/metrics`
- `GET /api/history`
- `POST /api/history`
- `GET /api/history/export`

---

# 8. Frontend Architecture — React

Five pages:
1. Overview Dashboard
2. Product Inspection
3. DIP Laboratory
4. Model Evaluation
5. Inspection History

---

# 9. Acceptance Criteria

MVP is complete when all checklist items in Section 16 of the full PRD are satisfied.

---

*Full PRD content preserved. See original document for complete specifications.*
