import json
import re
import numpy as np
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pycocoevalcap.cider.cider import Cider

import argparse


def clean_text(text: str) -> str:
    # Remove {...} blocks
    text = re.sub(r"\{[^}]*\}", "", text)

    # Remove HTML-like tags and angle-bracket tokens
    text = re.sub(r"<[^>]*>", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    text = text.encode("ascii", errors="ignore").decode()

    return text

def main(args):
    with open(args.input) as f:
        data = json.load(f)["results"]

    preds = [clean_text(d["response"].strip()) for d in data]
    gts = [d["gt_answer"].strip() for d in data]

    # Tokenized versions (for BLEU / METEOR)
    preds_tok = [p.split() for p in preds]
    gts_tok = [[g.split()] for g in gts]  # Each reference is a list of tokenized sentences

    # -----------------------
    # BLEU (corpus-level) - FIXED ORDER
    # -----------------------
    smooth = SmoothingFunction().method4
    # bleu_1 = corpus_bleu(
    #     gts_tok, preds_tok, weights=(1, 0, 0, 0), smoothing_function=smooth
    # )
    # bleu_2 = corpus_bleu(
    #     gts_tok, preds_tok, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth
    # )
    # bleu_3 = corpus_bleu(
    #     gts_tok, preds_tok, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth
    # )
    bleu_4 = corpus_bleu(
        gts_tok, preds_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth
    )

    # -----------------------
    # ROUGE-L (mean)
    # -----------------------
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = np.mean(
        [rouge.score(gt, pred)["rougeL"].fmeasure for gt, pred in zip(gts, preds)]
    )

    # -----------------------
    # METEOR (mean)
    # -----------------------
    meteor = np.mean(
        [meteor_score([gt.split()], pred.split()) for gt, pred in zip(gts, preds)]
    )

    # -----------------------
    # BERTScore (F1)
    # -----------------------
    P, R, F1 = bert_score(preds, gts, lang="en", verbose=False)
    bert_f1 = F1.mean().item()

    # -----------------------
    # Sentence Embedding Cosine Similarity
    # -----------------------
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    pred_emb = sbert.encode(preds, normalize_embeddings=True)
    gt_emb = sbert.encode(gts, normalize_embeddings=True)
    sbert_cosine = np.mean(np.diag(cosine_similarity(pred_emb, gt_emb)))

    # -----------------------
    # CIDEr
    # -----------------------
    refs = {i: [gts[i]] for i in range(len(gts))}
    hyps = {i: [preds[i]] for i in range(len(preds))}
    cider_score, _ = Cider().compute_score(refs, hyps)

    # -----------------------
    # Final Results
    # -----------------------
    results = {
        "BLEU-4": round(bleu_4 * 100, 2),
        "ROUGE-L": round(rouge_l * 100, 2),
        "METEOR": round(meteor * 100, 2),
        "CIDEr": round(cider_score * 100, 2),
        "BERTScore-F1": round(bert_f1 * 100, 2),
        "SBERT-Cosine": round(sbert_cosine * 100, 2),
    }

    print("\nImage Captioning Evaluation Results")
    for k, v in results.items():
        print(f"{k:15s}: {v:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)

    args = parser.parse_args()
    main(args)