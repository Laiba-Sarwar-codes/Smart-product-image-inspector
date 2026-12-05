# Smart Product Image Inspector

Industrial surface defect classification and localization system using Digital Image Processing, HOG features, SVM, and Random Forest.

**Stack:** React 19 + TypeScript + Vite · FastAPI · OpenCV · scikit-learn · scikit-image

---

## Quick Start

### 1. Backend

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Health check: http://localhost:8000/api/health

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

App: http://localhost:5173

---

## Dataset Setup

1. Download **KolektorSDD** from https://www.vicos.si/resources/kolektorsdd/
2. Extract into `data/raw/kolektor_sdd/`
3. Verify the structure:

```
data/raw/kolektor_sdd/
  kos01/
    Part0.jpg
    Part0_label.bmp
    ...
  kos02/
    ...
```

4. Run the exploration script to confirm:

```bash
python -m backend.scripts.explore_dataset
```

---

## Model Training

After the dataset is in place:

```bash
cd <project root>
python -m backend.scripts.train_models
```

This will:
- Load all images and extract HOG features
- Split using group-aware train/test split (same physical object stays together)
- Train SVM (RBF kernel, balanced class weights)
- Train Random Forest (100 trees, balanced class weights)
- Save models to `saved_models/`
- Save evaluation metrics to `results/metrics/evaluation_results.json`

---

## Running Tests

```bash
cd <project root>
python -m pytest backend/tests/ -v
```

---

## Project Structure

```
smart-product-image-inspector/
├── frontend/          React + TypeScript app
├── backend/
│   ├── app/
│   │   ├── api/       FastAPI routers
│   │   ├── preprocessing/  Grayscale, filters, enhancement
│   │   ├── dip/       Edge detection, thresholding, morphology, localization
│   │   ├── features/  HOG extraction
│   │   ├── models/    Model loading and prediction
│   │   ├── evaluation/ IoU and Dice metrics
│   │   ├── storage/   CSV history
│   │   └── schemas/   Pydantic response models
│   └── scripts/       Dataset exploration and model training
├── data/              Dataset (not in Git)
├── saved_models/      Trained model artifacts (not in Git)
└── results/           Metrics and inspection history
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | /api/health | Backend and model status |
| POST | /api/inspect | Run full inspection on uploaded image |
| POST | /api/dip/process | Apply a single DIP operation |
| GET | /api/metrics | Classification and localization metrics |
| GET | /api/history | Inspection history list |
| GET | /api/history/export | Download history as CSV |

---

## Notes

- Models must be trained before `/api/inspect` and `/api/metrics` will work.
- The DIP laboratory (`/api/dip/process`) works without trained models.
- Dataset statistics shown in the UI come from the actual downloaded dataset, not hardcoded values.
- Localization uses classical computer vision only — no deep learning.
