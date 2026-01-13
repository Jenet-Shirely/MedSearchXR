import os
import pickle
import numpy as np
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from torchvision import models, transforms
from PIL import Image
import torch
from typing import List, Optional


# -------------------------
# APP INIT
# -------------------------
app = FastAPI(title="MedSearchXR API")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Dataset")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "Embeddings")

# -------------------------
# LOAD DATA
# -------------------------
with open(os.path.join(EMBEDDINGS_PATH, "image_features.pkl"), "rb") as f:
    image_features = pickle.load(f)

with open(os.path.join(EMBEDDINGS_PATH, "text_embeddings.pkl"), "rb") as f:
    text_embeddings = pickle.load(f)

with open(os.path.join(EMBEDDINGS_PATH, "metadata.pkl"), "rb") as f:
    df = pickle.load(f)

# -------------------------
# MODELS
# -------------------------
text_model = SentenceTransformer("all-MiniLM-L6-v2")

image_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
image_model.fc = torch.nn.Identity()
image_model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# -------------------------
# REQUEST SCHEMA
# -------------------------
class TextSearchRequest(BaseModel):
    query: str
    top_k: int = 5
    categories: Optional[List[str]] = None


# -------------------------
# TEXT SEARCH API
# -------------------------
@app.post("/search/text")
def text_search(req: TextSearchRequest):
    query_emb = text_model.encode([req.query])
    scores = cosine_similarity(query_emb, text_embeddings)[0]
    scores_pct = (scores * 100).round(1)

    idxs = np.argsort(scores)[::-1]

    results = []
    for idx in idxs:
        row = df.iloc[idx]

        if req.categories and row["category"] not in req.categories:
            continue

        results.append({
            "image_name": row["image_name"],
            "category": row["category"],
            "score": float(scores_pct[idx])
        })

        if len(results) == req.top_k:
            break

    return results

# -------------------------
# IMAGE SEARCH API
# -------------------------
@app.post("/search/image")
def image_search(file: UploadFile = File(...), top_k: int = 5):
    image = Image.open(file.file).convert("RGB")
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        q_feat = image_model(tensor).numpy()

    scores = cosine_similarity(q_feat, image_features)[0]
    scores_pct = (scores * 100).round(1)

    idxs = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in idxs:
        row = df.iloc[idx]
        results.append({
            "image_name": row["image_name"],
            "category": row["category"],
            "score": float(scores_pct[idx])
        })

    return results
