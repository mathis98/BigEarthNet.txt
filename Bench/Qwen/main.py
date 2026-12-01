from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import re
import json
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import torch

import argparse
import yaml
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ben_txt_datamodule import BENTxTDataset

# Load the lmdb path and BigEarthNet.txt.parquet path from the config
with open("../config.yaml", "r") as f:
    config = yaml.safe_load(f)
LMDB_PATH = Path(config["paths"]["lmdb_path"])
BEN_TXT_PATH = Path(config["paths"]["metadata_path"])


def safe_div(a, b):
    return a / b if b > 0 else 0


def parse_groundtruth(s):
    return [float(x) for x in re.findall(r"-?\d*\.?\d+", s)]


def extract_bbox(text: str):
    pattern = r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]"
    match = re.search(pattern, text)

    if not match:
        return [0, 0, 0, 0]

    bbox = [float(v) for v in match.groups()]

    if any(v < 0.0 or v > 1.0 for v in bbox):
        return [0.0, 0.0, 0.0, 0.0]

    return bbox


def run_our_inference(output_json_path=None, types=None, categories=None):
    print("Loading Configuration...")

    # default: Load the model on the available device(s)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct", dtype="auto", device_map="auto"
    )

    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")

    results = []

    print("Starting Inference...")

    ds = BENTxTDataset(
        lmdb_file=LMDB_PATH,
        metadata_file=BEN_TXT_PATH,
        bands=["B04", "B03", "B02"],
        types=types,
        categories=categories,
        ref_token=["", ""],
        point_token=["<point>", "</point>"],
        splits=["bench"],
    )

    print(f"BEN-TxT dataset loaded with {len(ds)} samples.")

    pbar = tqdm(ds, desc="Evaluating", dynamic_ncols=True)

    for sample in pbar:
        image = sample["image_input"]
        image = (image / 2000) * 255
        image = image.to(torch.uint8)

        image = image.permute(1, 2, 0)
        image = Image.fromarray(image.cpu().numpy(), mode="RGB")

        formatted_question = sample["text_input"]

        if sample["type"] == "captioning" or sample["category"] == "area":
            formatted_question = (
                "The whole image area is 1440000 square meters. " + formatted_question
            )

        if sample["type"] == "binary":
            formatted_question += ' Answer with a single word: "yes" or "no".'

        elif sample["type"] == "mcq":
            formatted_question += " answer with exactly one of a, b, c, or d."

        elif sample["type"] == "bounding box":
            formatted_question += " Output ONLY the bounding box as [x1, y1, x2, y2]. Values in the ranges of 0 to 1."

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    },
                    {"type": "text", "text": formatted_question},
                ],
            }
        ]

        # Preparation for inference
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)

        # Inference: Generation of the output
        generated_ids = model.generate(**inputs, max_new_tokens=2048)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        print("\nQuestion:", formatted_question)
        print("\nResponse:", output_text)

        gt_answer = sample["reference_output"]

        is_correct = False
        predicted_answer = "-"

        if sample["type"] == "mcq":
            gt = sample["reference_output"]
            pred = output_text[0].strip().lower()
            predicted_answer = pred

        elif sample["type"] == "binary":
            gt = gt_answer.strip().lower()
            pred = output_text.strip().lower()

            predicted_answer = pred

        elif sample["type"] == "bounding box":
            predicted_answer = extract_bbox(output_text.strip())
            sample["reference_output"] = parse_groundtruth(sample["reference_output"])

        else:
            predicted_answer = output_text.strip()

        results.append(
            {
                "ID": int(sample["ID"]),
                "patch_id": sample["patch_id"],
                "type": str(sample["type"]),
                "category": str(sample["category"]),
                "country": str(sample["country"]),
                "season": str(sample["season"]),
                "climate_zone": str(sample["climate_zone"]),
                "latitude": float(sample["latitude"]),
                "longitude": float(sample["longitude"]),
                "question": formatted_question,
                "response": output_text,
                "predicted_answer": predicted_answer,
                "gt_answer": sample["reference_output"],
            }
        )

    output_data = {
        "model": "Qwen3-VL-8B-Instruct",
        "results": results,
    }

    if output_json_path is None:
        output_json_path = "results.json"
        if categories is not None:
            output_json_path = "_".join(categories) + "_" + output_json_path
        if types is not None:
            output_json_path = "_".join(types) + "_" + output_json_path
        output_json_path = "Qwen3-VL-8B-Instruct" + "_" + output_json_path

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"Results are written to {output_json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Qwen3-VL-8B-Instruct BigEarthNet.txt Inference"
    )
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument(
        "--ben-types",
        type=str,
        default=None,
        help="Comma separated BEN types to include from the BigEarthNet.txt dataset",
    )
    parser.add_argument(
        "--ben-categories",
        type=str,
        default=None,
        help="Comma separated BEN categories to include from the BigEarthNet.txt dataset",
    )

    args = parser.parse_args()

    run_our_inference(
        args.output_json,
        types=args.ben_types.split(",") if args.ben_types is not None else None,
        categories=args.ben_categories.split(",")
        if args.ben_categories is not None
        else None,
    )
