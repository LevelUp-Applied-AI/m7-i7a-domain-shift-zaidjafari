import os
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def load_classifier(model_hub_id: str) -> tuple:
    """
    Load model and tokenizer from a Hugging Face Hub repo id.
    """
    print(f"Loading model and tokenizer for: {model_hub_id}")
    model = AutoModelForSequenceClassification.from_pretrained(model_hub_id)
    tokenizer = AutoTokenizer.from_pretrained(model_hub_id)
    return model, tokenizer

def predict(text: str, model, tokenizer) -> tuple:
    """
    Predict label and probability for a single string.
    """
    # Tokenize text with truncation
    inputs = tokenizer(
        text, 
        truncation=True, 
        max_length=128, 
        return_tensors="pt"
    )
    
    # Forward pass under torch.no_grad()
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Softmax the logits along the last dim
    probs = F.softmax(outputs.logits, dim=-1)
    
    # Get argmax index and the probability at that index
    pred_idx = torch.argmax(probs, dim=-1).item()
    probability = probs[0][pred_idx].item()
    
    # Convert index to label name using model.config.id2label
    label_name = model.config.id2label[pred_idx]
    
    return label_name, float(probability)

def apply_to_corpus(csv_path: str, model_hub_id: str, output_path: str) -> None:
    """
    Read csv_path, predict for every row, and write predictions to output_path.
    """
    # Load model and tokenizer once
    model, tokenizer = load_classifier(model_hub_id)
    
    # Read the CSV with pandas
    df = pd.read_csv(csv_path)
    
    results = []
    
    print(f"Processing {len(df)} rows...")
    # Iterate over rows, calling predict() on the `text` column
    for idx, row in df.iterrows():
        text_content = str(row['text'])
        label, prob = predict(text_content, model, tokenizer)
        
        # text_excerpt is the first 200 characters
        excerpt = text_content[:200]
        
        results.append({
            "article_id": row['article_id'],
            "text_excerpt": excerpt,
            "predicted_label": label,
            "predicted_probability": prob
            })
            
    # Build a DataFrame with the four output columns
    output_df = pd.DataFrame(results)
    
    # Write to output_path with index=False
    output_df.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")

if __name__ == "__main__":
    # Get config from environment variables
    MODEL_HUB_ID = os.getenv("MODEL_HUB_ID")
    CORPUS_PATH = os.getenv("CORPUS_PATH", "data/tech_news_articles.csv")
    OUTPUT_PATH = os.getenv("OUTPUT_PATH", "predictions.csv")
    
    if not MODEL_HUB_ID:
        # Fallback if .env isn't loaded correctly in some environments
        MODEL_HUB_ID = "distilbert-base-uncased-finetuned-sst-2-english"

    apply_to_corpus(CORPUS_PATH, MODEL_HUB_ID, OUTPUT_PATH)