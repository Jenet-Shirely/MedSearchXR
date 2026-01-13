import os
import pickle
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torchvision import models, transforms
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# -----------------------------
# PATHS
# -----------------------------
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_PATH, "Dataset")
EMBED_PATH = os.path.join(BASE_PATH, "Embeddings")

os.makedirs(EMBED_PATH, exist_ok=True)

# -----------------------------
# LOAD METADATA CSV
# -----------------------------
metadata_csv = os.path.join(DATASET_PATH, "metadata.csv")
df = pd.read_csv(metadata_csv)

print("Metadata loaded:", len(df))

# -----------------------------
# IMAGE MODEL (ResNet50)
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

resnet = models.resnet50(pretrained=True)
resnet.fc = torch.nn.Identity()
resnet = resnet.to(device)
resnet.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def extract_image_feature(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        feature = resnet(img)

    return feature.cpu().numpy().flatten()

# -----------------------------
# TEXT MODEL
# -----------------------------
text_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# GENERATE IMAGE FEATURES
# -----------------------------
image_features = []
valid_rows = []

for idx, row in df.iterrows():
    img_path = os.path.join(
        DATASET_PATH,
        row["folder"],
        row["image_name"]
    )

    if not os.path.exists(img_path):
        continue

    try:
        feat = extract_image_feature(img_path)
        image_features.append(feat)
        valid_rows.append(idx)
    except Exception as e:
        print("Error:", img_path, e)

image_features = np.array(image_features)
df = df.iloc[valid_rows].reset_index(drop=True)

print("Image features shape:", image_features.shape)

# -----------------------------
# GENERATE TEXT EMBEDDINGS
# -----------------------------
text_corpus = df["description"].fillna("").tolist()
text_embeddings = text_model.encode(text_corpus, show_progress_bar=True)

print("Text embeddings shape:", text_embeddings.shape)

# -----------------------------
# SAVE FILES (LOCAL COMPATIBLE)
# -----------------------------
with open(os.path.join(EMBED_PATH, "image_features.pkl"), "wb") as f:
    pickle.dump(image_features, f)

with open(os.path.join(EMBED_PATH, "text_embeddings.pkl"), "wb") as f:
    pickle.dump(text_embeddings, f)

with open(os.path.join(EMBED_PATH, "metadata.pkl"), "wb") as f:
    pickle.dump(df, f)

print("Embeddings regenerated and saved successfully")
