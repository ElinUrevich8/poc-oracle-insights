import pandas as pd
import mlflow.pytorch
import faiss
import numpy as np
import torch

def ingest_headlines_to_faiss():
    """
    This script fetches the trained model from MLflow, converts news headlines
    into vector embeddings, and stores them in a local FAISS index.
    """
    
    # 1. DATA LOADING
    # Load the Hebrew headlines from our local CSV file
    try:
        df = pd.read_csv("news_data.csv")
        headlines = df['headline'].tolist()
        print(f"Successfully loaded {len(headlines)} headlines.")
    except FileNotFoundError:
        print("Error: news_data.csv not found.")
        return

    # 2. MODEL RETRIEVAL (MLOps Best Practice)
    # Instead of loading a local file, we fetch the specific version 
    # registered in our MLflow Model Registry.
    model_uri = "models:/Oracle_Embedding_Model/1"
    print(f"Fetching registered model from: {model_uri}")
    
    try:
        # Load the PyTorch model using MLflow's specialized loader
        model = mlflow.pytorch.load_model(model_uri)
    except Exception as e:
        print(f"Error loading model from MLflow: {e}")
        return

    # 3. VECTORIZATION
    # Convert human language (Hebrew) into numerical vectors (Embeddings)
    # The model 'understands' the context of the headlines here.
    print("Generating embeddings for headlines...")
    embeddings = model.encode(headlines)
    
    # 4. VECTOR DATABASE INITIALIZATION (FAISS)
    # We must ensure the FAISS index dimension matches our model's output size
    # (e.g., 384 for the MiniLM model).
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    
    # 5. INGESTION
    # Convert embeddings to float32 (required by FAISS) and add them to the index
    index.add(np.array(embeddings).astype('float32'))
    
    # 6. PERSISTENCE
    # Save the index locally to act as the 'Permanent Memory' for our RAG system
    faiss.write_index(index, "geopolitical_oracle.index")
    print(f"Success! Ingested {len(headlines)} vectors into 'geopolitical_oracle.index'.")

if __name__ == "__main__":
    ingest_headlines_to_faiss()