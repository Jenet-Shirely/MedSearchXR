import os
import pickle
import numpy as np
import streamlit as st
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from torchvision import models, transforms
import torch

# -------------------------------
# STREAMLIT CONFIG
# -------------------------------
st.set_page_config(page_title="MedSearchXR", layout="wide")

# -------------------------------
# PATHS
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Dataset")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "Embeddings")

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    with open(os.path.join(EMBEDDINGS_PATH, "image_features.pkl"), "rb") as f:
        image_features = pickle.load(f)

    with open(os.path.join(EMBEDDINGS_PATH, "text_embeddings.pkl"), "rb") as f:
        text_embeddings = pickle.load(f)

    with open(os.path.join(EMBEDDINGS_PATH, "metadata.pkl"), "rb") as f:
        df = pickle.load(f)

    return image_features, text_embeddings, df


@st.cache_resource
def load_text_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_image_model():
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()
    return model


image_features, text_embeddings, df = load_data()
text_model = load_text_model()
image_model = load_image_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------------
# UI
# -------------------------------
st.title("🩺 MedSearchXR")
st.write("Search medical X-ray images using text or image similarity.")

mode = st.radio("Choose search type", ["Text-based Search", "Image-based Search"])
top_k = st.slider("Number of results", 3, 10, 5)

available_categories = sorted(df["category"].unique().tolist())

selected_categories = st.multiselect(
    "Filter by category",
    options=available_categories,
    default=available_categories
)


# -------------------------------
# IMAGE PATH RESOLVER
# -------------------------------
def find_image_path(folder, image_name):
    folder_path = os.path.join(DATASET_PATH, folder)

    direct = os.path.join(folder_path, image_name)
    if os.path.exists(direct):
        return direct

    for ext in [".jpg", ".png", ".jpeg"]:
        candidate = os.path.join(folder_path, image_name + ext)
        if os.path.exists(candidate):
            return candidate

    return None


def show_image(img_path):
    try:
        img = Image.open(img_path).convert("RGB")
        st.image(img, use_column_width=True)
    except Exception:
        st.error("Failed to load image")

# -------------------------------
# TEXT SEARCH
# -------------------------------
if mode == "Text-based Search":
    query = st.text_input("Enter medical description")

    if query:
        q_emb = text_model.encode([query])
        scores = cosine_similarity(q_emb, text_embeddings)[0]
        scores_pct = (scores * 100).round(1)
        idxs = np.argsort(scores)[::-1][:top_k]

        cols = st.columns(3)
        filtered_idxs = [
            idx for idx in idxs
            if df.iloc[idx]["category"] in selected_categories
        ]
        filtered_idxs = filtered_idxs[:top_k]
        for i, idx in enumerate(filtered_idxs):
            row = df.iloc[idx]

            img_path = find_image_path(row["folder"], row["image_name"])

            with cols[i % 3]:
                if img_path:
                    show_image(img_path)
                else:
                    st.error("Image not found")

                st.markdown(f"""
                            **Rank {i+1}**  
                            {row['category']} X-ray  
                            **Relevance:** {scores_pct[idx]}%
                            """)


# -------------------------------
# IMAGE SEARCH
# -------------------------------
else:
    uploaded = st.file_uploader("Upload X-ray image", type=["png", "jpg", "jpeg"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Query Image", width=300)

        tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            q_feat = image_model(tensor).numpy()

        scores = cosine_similarity(q_feat, image_features)[0]
        scores_pct = (scores * 100).round(1)

        idxs = np.argsort(scores)[::-1][:top_k]

        cols = st.columns(3)
        filtered_idxs = [
            idx for idx in idxs
            if df.iloc[idx]["category"] in selected_categories
        ]
        filtered_idxs = filtered_idxs[:top_k]
        for i, idx in enumerate(filtered_idxs):
            row = df.iloc[idx]

            img_path = find_image_path(row["folder"], row["image_name"])

            with cols[i % 3]:
                if img_path:
                    show_image(img_path)
                else:
                    st.error("Image not found")

                st.markdown(f"""
                            **Rank {i+1}**  
                            {row['category']} X-ray  
                            **Relevance:** {scores_pct[idx]}%
                            """)

