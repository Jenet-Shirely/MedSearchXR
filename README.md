# MedSearchXR – Medical X-ray Image Search System

MedSearchXR is an intelligent medical X-ray image search system that allows
users to search X-ray images using either text queries or uploaded images.

## Features
- Text-based search using Sentence Transformers
- Image-based search using ResNet-50 feature extraction
- Cosine similarity for ranking results
- Interactive Streamlit user interface
- Optional FastAPI backend for search APIs

## Dataset
- Chest X-rays
- Spine X-rays
- Dental X-rays

Images are collected from public medical sources such as NIH, Kaggle,
Radiopaedia, and Google.

## Metadata
A metadata CSV file is generated programmatically and includes:
- Image name
- Category and folder
- Source
- Dataset type
- Clinical hint
- Image resolution
- Description

## Tech Stack
- Python
- PyTorch
- Sentence Transformers
- Scikit-learn
- Streamlit
- FastAPI

## How to Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
