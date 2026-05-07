import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
import mlflow
import mlflow.pytorch
import argparse

# Set the experiment name in MLflow 
mlflow.set_experiment("Geopolitical_Oracle_Embeddings")

# --- PHASE 1: DYNAMIC PARAMETER DEFINITION ---
# Parameters are defined outside the training function using argparse.
def get_args():
    parser = argparse.ArgumentParser(description="Train Geopolitical Oracle Embeddings")
    
    # Base model used for training - paraphrase-multilingual is great for Hebrew [cite: 727, 743]
    parser.add_argument("--model_name", type=str, 
                        default="paraphrase-multilingual-MiniLM-L12-v2",
                        help="Base model from Sentence-Transformers")
    
    # Number of training iterations 
    parser.add_argument("--epochs", type=int, default=1, 
                        help="Number of epochs for fine-tuning")
    
    # Number of samples per training step
    parser.add_argument("--batch_size", type=int, default=4, 
                        help="Training batch size")
    
    return parser.parse_args()

def train_geopolitical_model():
    """
    Main function to train an embedding model on news headlines 
    and log the process using MLflow.
    """
    # Get the dynamic arguments from the command line
    args = get_args()
    
    # Start an MLflow run - this creates a unique tracking session
    with mlflow.start_run(run_name="Hebrew_News_FineTuning"):
        
        # --- PHASE 2: LOGGING CONFIGURATION ---
        # Log the argparse values directly to MLflow for perfect reproducibility
        mlflow.log_params(vars(args))
        
        print(f"🚀 Starting training with model: {args.model_name}")

        # --- PHASE 3: DATA LOADING ---
        # Loading our Hebrew headlines from the CSV file
        try:
            df = pd.read_csv("news_data.csv")
            # Convert headlines into InputExample objects for the model, 
            # becuse it's not q&a foramt the foramt should be headline & headline to improve embedding
            train_examples = [InputExample(texts=[s, s]) for s in df['headline']]
            
            # Using the dynamic batch_size from args 
            train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
            print(f"Loaded {len(df)} headlines for training.")
        except FileNotFoundError:
            print("Error: news_data.csv not found. Please create it first.")
            return

        # --- PHASE 4: MODEL INITIALIZATION ---
        # Initializing the model with the dynamic model_name 
        model = SentenceTransformer(args.model_name)
        
        # Loss function used to improve embedding quality 
        train_loss = losses.MultipleNegativesRankingLoss(model=model)

        # --- PHASE 5: TRAINING & METRIC LOGGING ---
        # Running the training loop based on the dynamic number of epochs 
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=args.epochs,
            show_progress_bar=True
        )
        
        # Log final results to MLflow 
        mlflow.log_metric("final_status", 1.0) 

        # --- PHASE 6: MODEL REGISTRY ---
        # Capturing the model weights and environment as an 'Artifact'
        # This registers the model for later use in our Ingestion Pipeline
        mlflow.pytorch.log_model(
            pytorch_model=model, 
            artifact_path="geopolitical_model",
            registered_model_name="Oracle_Embedding_Model"
        )
        
        print("Training complete! Model and metadata are now in MLflow Model Registry.")

if __name__ == "__main__":
    train_geopolitical_model()