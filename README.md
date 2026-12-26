# Fertilizer Recognition

Identifies the type of an NPK fertilizer from a photo, with a YOLOv8 model, a REST API and a web interface. Developed during an internship at OCP.

## Results

Validation set, YOLOv8n trained for 50 epochs on CPU:

| mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|
| 0.995 | 0.995 | 0.962 | 1.000 |

**Reading the results:** the dataset has only 68 images (47 training, 14 validation, 7 test) for 6 classes. These scores show that the pipeline works, not that the model is reliable on new photos.

Classes: `0-0-7`, `13-3-13`, `18-0-9`, `18-24-12`, `19-0-7`, `26-2-11`

## Tech stack

- **Model:** YOLOv8n (Ultralytics)
- **API:** FastAPI, SQLAlchemy, SQLite
- **Frontend:** React, Vite, Tailwind CSS

## Getting started

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Run the tests with `pytest` from `backend/`. Six of the 21 tests need the dataset (see Training).

## API

| Method | URL | Description |
|---|---|---|
| POST | `/predict` | Send an image, get the fertilizer type |
| GET | `/history` | List past predictions |
| DELETE | `/history/{id}` | Delete a prediction |
| GET | `/statistics` | Overall statistics |
| GET | `/health` | API status |

## Training

The dataset is not included. Place the COCO export in `dataset/raw/`, then run `training/convert_coco_to_yolo.py`, `training/train.py` and `training/evaluate.py`.

## Author

Nour Charif Rafaki
