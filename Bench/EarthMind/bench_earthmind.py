import json
import re
import os
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ben_txt_datamodule import BENTxTDataset


# -------------------------
# Utility helpers
# -------------------------

def safe_div(a, b):
    return a / b if b > 0 else 0.0


def extract_answer(response):
    response = response.strip().upper()

    if response and response[0] in ['A', 'B', 'C', 'D']:
        return response[0].lower()

    for option in ['A', 'B', 'C', 'D']:
        if f'答案是{option}' in response or f'答案为{option}' in response:
            return option.lower()
        if f'选{option}' in response or f'选择{option}' in response:
            return option.lower()
        if f'ANSWER IS {option}' in response or f'ANSWER: {option}' in response:
            return option.lower()
        if f'THE ANSWER IS {option}' in response:
            return option.lower()
        if f'OPTION {option}' in response:
            return option.lower()

    return '-'


# -------------------------
# Main inference
# -------------------------

def run_earthmind_inference(
    model_path,
    output_json_path,
    lmdb_file="/data_read_only/BigEarthNet/BigEarthNet-V2/BENv2.lmdb",
    metadata_file="/data/mathis/BENTxT/bigearthnet_txt_full.parquet",
    segmentation_root_dir="../../../bentxt/sample_seg_maps",
    device="cuda:0",
):
    print("Loading EarthMind model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    # -------------------------
    # Metric accumulators
    # -------------------------

    # Binary
    bin_tp = bin_fp = bin_fn = bin_tn = 0
    correct = total = 0

    # MCQ
    mcq_correct = mcq_total = 0

    results = []

    print("Loading dataset...")
    ds = BENTxTDataset(
        lmdb_file=lmdb_file,
        metadata_file=metadata_file,
        segmentation_root_dir=segmentation_root_dir,
        bands=["B04", "B03", "B02"],
        types=["mcq", "binary"],
        splits=["bench"],
    )

    print(f"Dataset size: {len(ds)}")
    print("Starting inference...")

    pbar = tqdm(ds, desc="Evaluating", dynamic_ncols=True)

    for sample in pbar:
        # -------------------------
        # Prepare image: convert raw bands to RGB PIL Image
        # -------------------------
        image = sample['image_input']  # [3, H, W] float tensor
        image = (image / 2000) * 255
        image = image.clamp(0, 255).to(torch.uint8)
        # Convert [C, H, W] -> [H, W, C] -> PIL Image
        image_pil = Image.fromarray(
            image.permute(1, 2, 0).cpu().numpy(), mode='RGB'
        )

        # -------------------------
        # Build prompt
        # -------------------------
        formatted_question = sample['text_input']

        # Prepend area info for tasks that require land cover area analysis
        area_prefix = ""
        if (sample['type'] in ('binary', 'mcq') and sample.get('category') == 'area') \
                or sample['type'] == 'captioning':
            area_prefix = "The whole image area is 1440000 square meters. "

        if sample['type'] == 'binary':
            formatted_question += ' Answer with a single word: "yes" or "no".'
        elif sample['type'] == 'mcq':
            formatted_question += ' Answer with exactly one of a, b, c, d.'

        formatted_question = area_prefix + formatted_question
        text_prompt = f"<image>{formatted_question}"

        # -------------------------
        # Run model inference
        # -------------------------
        result = model.predict_forward(
            image=image_pil,
            text=text_prompt,
            tokenizer=tokenizer,
        )
        output_text = result.get('prediction', '').strip()

        is_correct = False
        predicted_answer = "-"

        # -------------------------
        # MCQ evaluation
        # -------------------------
        if sample['type'] == 'mcq':
            mcq_total += 1
            gt = sample['reference_output']
            pred = extract_answer(output_text)
            predicted_answer = pred

            if pred == gt:
                mcq_correct += 1
                is_correct = True

        # -------------------------
        # Binary evaluation
        # -------------------------
        elif sample['type'] == 'binary':
            total += 1
            gt = sample['reference_output'].lower()

            if output_text.lower().startswith('yes'):
                pred = 'yes'
            elif output_text.lower().startswith('no'):
                pred = 'no'
            else:
                pred = '-'

            predicted_answer = pred

            if pred == gt:
                correct += 1
                is_correct = True

            if gt == 'yes' and pred == 'yes':
                bin_tp += 1
            elif gt == 'no' and pred == 'yes':
                bin_fp += 1
            elif gt == 'yes' and pred == 'no':
                bin_fn += 1
            elif gt == 'no' and pred == 'no':
                bin_tn += 1

        else:
            predicted_answer = output_text

        accuracy = safe_div(correct, total)
        mcq_accuracy = safe_div(mcq_correct, mcq_total)

        pbar.set_postfix({
            "Bin Acc": f"{accuracy:.2%}",
            "MCQ Acc": f"{mcq_accuracy:.2%}",
        })

        results.append({
            "ID": int(sample['ID']),
            "patch_id": sample['patch_id'],
            "type": str(sample['type']),
            "category": str(sample['category']),
            "difficulty": str(sample['difficulty']),
            "country": str(sample['country']),
            "season": str(sample['season']),
            "climate_zone": str(sample['climate_zone']),
            "latitude": float(sample['latitude']),
            "longitude": float(sample['longitude']),
            "question": formatted_question,
            "response": output_text,
            "predicted_answer": predicted_answer,
            "gt_answer": sample['reference_output'],
            "counted_as_correct": is_correct,
        })

        torch.cuda.empty_cache()

    # -------------------------
    # Final metrics
    # -------------------------

    bin_precision = safe_div(bin_tp, bin_tp + bin_fp)
    bin_recall = safe_div(bin_tp, bin_tp + bin_fn)
    bin_f1 = safe_div(2 * bin_precision * bin_recall, bin_precision + bin_recall)

    model_name = os.path.basename(model_path.rstrip("/"))

    output_data = {
        "model": model_name,
        "binary": {
            "total": total,
            "correct": correct,
            "accuracy": safe_div(correct, total),
            "precision": bin_precision,
            "recall": bin_recall,
            "f1": bin_f1,
            "confusion_matrix": {
                "tp": bin_tp,
                "fp": bin_fp,
                "fn": bin_fn,
                "tn": bin_tn,
            },
        },
        "mcq": {
            "total": mcq_total,
            "correct": mcq_correct,
            "accuracy": safe_div(mcq_correct, mcq_total),
        },
        "results": results,
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print("\nInference completed")
    print("Binary Results:\n")
    print(json.dumps(output_data["binary"], indent=2))
    print("\nMCQ Results:\n")
    print(json.dumps(output_data["mcq"], indent=2))

    return output_data


# -------------------------
# CLI
# -------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="EarthMind Benchmark Inference")
    parser.add_argument("--model-path", type=str, default="/scratch/htc/yshu/EarthMind-4B")
    parser.add_argument("--output-json", type=str, default="earthmind_results.json")
    parser.add_argument("--lmdb-file", type=str,
                        default="/scratch/htc/lhackel/data/BigEarthNet-V2/BENv2.lmdb")
    parser.add_argument("--metadata-file", type=str,
                        default="/scratch/htc/madler/bigearthnet_txt_full.parquet")
    parser.add_argument("--segmentation-root-dir", type=str,
                        default="../../../bentxt/sample_seg_maps")
    parser.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()

    run_earthmind_inference(
        model_path=args.model_path,
        output_json_path=args.output_json,
        lmdb_file=args.lmdb_file,
        metadata_file=args.metadata_file,
        segmentation_root_dir=args.segmentation_root_dir,
        device=args.device,
    )
