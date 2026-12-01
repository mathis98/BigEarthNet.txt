import math
import requests
import numpy as np
import torch
import torchvision.transforms as T
from decord import VideoReader, cpu
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer, AutoConfig

# from transformers import LlavaOnevisionForConditionalGeneration, AutoProcessor
import re
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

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


def split_model(model_name):
    device_map = {}
    world_size = torch.cuda.device_count()
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    num_layers = config.llm_config.num_hidden_layers
    # Since the first GPU will be used for ViT, treat it as half a GPU.
    num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f"language_model.model.layers.{layer_cnt}"] = i
            layer_cnt += 1
    device_map["vision_model"] = 0
    device_map["mlp1"] = 0
    device_map["language_model.model.tok_embeddings"] = 0
    device_map["language_model.model.embed_tokens"] = 0
    device_map["language_model.output"] = 0
    device_map["language_model.model.norm"] = 0
    device_map["language_model.model.rotary_emb"] = 0
    device_map["language_model.lm_head"] = 0
    device_map[f"language_model.model.layers.{num_layers - 1}"] = 0

    return device_map


path = model_path = "OpenGVLab/InternVL3-1B"
device_map = split_model("InternVL3-1B")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

model_path = "OpenGVLab/InternVL3-1B"


def safe_div(a, b):
    return a / b if b > 0 else 0


def parse_groundtruth(s):
    return [float(x) for x in re.findall(r"-?\d*\.?\d+", s)]


def extract_bbox(text: str):
    pattern = r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]"
    match = re.search(pattern, text)

    if not match:
        return [0, 0, 0, 0]

    try:
        bbox = [float(v) for v in match.groups()]

    except ValueError:
        return [0.0, 0.0, 0.0, 0.0]

    if any(v < 0.0 or v > 1.0 for v in bbox):
        return [0.0, 0.0, 0.0, 0.0]

    return bbox


def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]
    )
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(
    image, min_num=1, max_num=12, image_size=448, use_thumbnail=False
):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image(image_file, input_size=448, max_num=12):
    # image = Image.open(image_file).convert("RGB")
    image = image_file.convert("RGB")
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(
        image, image_size=input_size, use_thumbnail=True, max_num=max_num
    )
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


def run_our_inference(output_json_path=None, types=None, categories=None):
    print("Loading Configuration...")

    model = AutoModel.from_pretrained(
        path,
        torch_dtype=torch.float,
        load_in_8bit=False,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True,
        device_map=device_map,
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        path, trust_remote_code=True, use_fast=False
    )

    # Binary
    bin_tp = bin_fp = bin_tn = bin_fn = 0
    correct = total = 0

    # MCQ
    mcq_correct = mcq_total = 0

    results = []

    print("Starting Inference...")

    ds = BENTxTDataset(
        lmdb_file=LMDB_PATH,
        metadata_file=BEN_TXT_PATH,
        bands=["B04", "B03", "B02"],
        types=types,
        categories=categories,
        point_token=["<point>", "</point>"],
        ref_token=["", ""],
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

        image = load_image(image).to(next(model.vision_model.parameters()).device)

        formatted_question = sample["text_input"]

        if sample["type"] != "bounding box" and sample["category"] == "area":
            formatted_question = (
                "The whole image area is 1440000 square meters. " + formatted_question
            )

        if sample["type"] == "binary":
            formatted_question += ' Answer with a single word: "yes" or "no".'

        elif sample["type"] == "mcq":
            formatted_question += " answer with exactly one of a, b, c, or d."

        elif sample["type"] == "bounding box":
            formatted_question += " Output ONLY the bounding box as [x1, y1, x2, y2]. Values in the ranges of 0 to 1."

        generation_config = dict(max_new_tokens=2048, do_sample=True)

        output_text, _ = model.chat(
            tokenizer,
            image,
            formatted_question,
            generation_config,
            history=None,
            return_history=True,
        )

        gt_answer = sample["reference_output"]

        predicted_answer = "-"

        if sample["type"] == "mcq":
            gt = sample["reference_output"]
            pred = output_text[0].strip().lower()
            predicted_answer = pred

        elif sample["type"] == "binary":
            total += 1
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
        "model": "InternVL3-1B",
        "results": results,
    }

    if output_json_path is None:
        output_json_path = "results.json"
        if categories is not None:
            output_json_path = "_".join(categories) + "_" + output_json_path
        if types is not None:
            output_json_path = "_".join(types) + "_" + output_json_path
        output_json_path = "InternVL3-1B" + "_" + output_json_path

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"Results are written to {output_json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="InternVL3-1B BigEarthNet.txt Inference"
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
