### pour lancer le script : 
### uv run python src/annotate_dialogues.py --input data/dialogues_lis1.csv --output data/dialogues_lis1_annotated.csv --batch 32
### si on ne précise rien en arg par défaut:
### ça utilise le csv des dialogues du 1er épisode de lis1 et renvoie un csv nommé pr ce dataset, 
### le batch est fixé à 32 lignes par appel

import argparse
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline

SENTIMENT_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
EMOTION_MODEL   = "j-hartmann/emotion-english-distilroberta-base"

def stars_to_signed(label: str) -> int:
    try:
        n = int(label.split()[0])
    except:
        n = 3
    return n - 3  # -2..+2

def annotate_dataframe(df: pd.DataFrame, batch_size: int = 32) -> pd.DataFrame:
    sentiment_pipe = pipeline("sentiment-analysis", model=SENTIMENT_MODEL, truncation=True)
    emotion_pipe   = pipeline("text-classification",   model=EMOTION_MODEL,   top_k=3, truncation=True)

    texts = df["text"].astype(str).str.slice(0, 512).tolist()

    # Batching manuel
    sent_labels, sent_scores, emo_labels, emo_scores = [], [], [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        s_out = sentiment_pipe(batch)
        e_out = emotion_pipe(batch)
        for s, e in zip(s_out, e_out):
            s_label = s["label"]
            s_score = float(s["score"])
            e_sorted = sorted(e, key=lambda x: x["score"], reverse=True)
            e1_label = e_sorted[0]["label"]
            e1_score = float(e_sorted[0]["score"])

            sent_labels.append(s_label)
            sent_scores.append(s_score)
            emo_labels.append(e1_label)
            emo_scores.append(e1_score)

    df = df.copy()
    df["sentiment_label"] = sent_labels
    df["sentiment_score"] = sent_scores
    df["emotion_label"]   = emo_labels
    df["emotion_score"]   = emo_scores
    df["sentiment_signed"] = df["sentiment_label"].apply(stars_to_signed)
    return df

def main(input_csv: str, output_csv: str, batch_size: int = 32):
    df = pd.read_csv(input_csv)
    df_out = annotate_dataframe(df, batch_size=batch_size)
    df_out.to_csv(output_csv, index=False)
    print(f"[OK] Écrit: {output_csv} ({len(df_out)} lignes)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="../data/dialogues_lis1.csv")
    parser.add_argument("--output", default="../data/dialogues_lis1_annotated.csv")
    parser.add_argument("--batch",  type=int, default=32)
    args = parser.parse_args()
    main(args.input, args.output, args.batch)
