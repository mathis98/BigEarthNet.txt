import json
import re
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import os
import torch
from PIL import Image
from pathlib import Path
from tqdm import tqdm

from geochat.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from geochat.conversation import conv_templates, SeparatorStyle
from geochat.model.builder import load_pretrained_model
from geochat.utils import disable_torch_init
from geochat.mm_utils import (
    tokenizer_image_token,
    get_model_name_from_path,
    KeywordsStoppingCriteria,
)

import yaml
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ben_txt_datamodule import BENTxTDataset

# Load the lmdb path and BigEarthNet.txt.parquet path from the config
with open('../config.yaml', 'r') as f:
    config = yaml.safe_load(f)
LMDB_PATH = Path(config['paths']['lmdb_path'])
BEN_TXT_PATH = Path(config['paths']['metadata_path'])

# -------------------------
# Utility helpers
# -------------------------


def safe_div(a, b):
    return a / b if b > 0 else 0.0


def build_prompt(question: str, conv_mode: str, use_im_start_end: bool):
    if use_im_start_end:
        qs = (
            DEFAULT_IM_START_TOKEN
            + DEFAULT_IMAGE_TOKEN
            + DEFAULT_IM_END_TOKEN
            + "\n"
            + question
        )
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + question

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    return prompt, stop_str


def extract_answer(response):
    response = response.strip().upper()

    if response and response[0] in ["A", "B", "C", "D"]:
        return response[0].lower()

    for option in ["A", "B", "C", "D"]:
        if f"答案是{option}" in response or f"答案为{option}" in response:
            return option.lower()
        if f"选{option}" in response or f"选择{option}" in response:
            return option.lower()
        if f"ANSWER IS {option}" in response or f"ANSWER: {option}" in response:
            return option.lower()
        if f"THE ANSWER IS {option}" in response:
            return option.lower()
        if f"OPTION {option}" in response:
            return option.lower()

    return "-"


def parse_bracket_values(s):
    left_part = s.split("|")[0]

    values = re.findall(r"<(\d+)>", left_part)

    return [int(v) / 100.0 for v in values]


def parse_groundtruth(s):
    return [float(x) for x in re.findall(r"-?\d*\.?\d+", s)]


def plot_bbox(image_path, bbox, color="red", linewidth=2, show=True):
    if isinstance(image_path, str):
        image = Image.open(image_path)
    else:
        image = image_path

    width, height = image.size

    x_min, y_min, x_max, y_max = bbox
    x_min_px = x_min * width
    x_max_px = x_max * width
    y_min_px = y_min * height
    y_max_px = y_max * height

    fig, ax = plt.subplots(1)
    ax.imshow(image)

    rect = patches.Rectangle(
        (x_min_px, y_min_px),
        x_max_px - x_min_px,
        y_max_px - y_min_px,
        linewidth=linewidth,
        edgecolor=color,
        facecolor="none",
    )
    ax.add_patch(rect)

    if show:
        plt.axis("off")
        plt.show()


# -------------------------
# Main inference
# -------------------------


def run_geochat_inference(
    model_path,
    output_json_path,
    model_base=None,
    conv_mode="llava_v1",
    temperature=0.2,
    top_p=None,
    num_beams=1,
    max_new_tokens=128,
    crop_size=504,
    shortest_edge=504,
    types=None,
    categories=None,
):
    disable_torch_init()

    print("Loading GeoChat model...")
    model_path = os.path.expanduser(model_path)
    model_name = get_model_name_from_path(model_path)

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, model_base, model_name
    )
    model.eval()

    device = getattr(
        model, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)

    results = []

    print("Starting inference...")

    ds = BENTxTDataset(
        lmdb_file=LMDB_PATH,
        metadata_file=BEN_TXT_PATH,
        bands=["B04", "B03", "B02"],
        types=types,
        categories=categories,
        point_token=["<point>", "</point>"],
        ref_token=["<p>", "</p>"],
        splits=["bench"],
    )

    pbar = tqdm(ds, desc="Evaluating", dynamic_ncols=True)

    for sample in pbar:
        image = sample["image_input"]
        image = (image / 2000) * 255
        image = image.to(torch.uint8)

        formatted_question = sample["text_input"]

        if (sample["type"] == "captioning") or (sample["category"] == "area"):
            formatted_question = (
                "The whole image area is 1440000 square meters. " + formatted_question
            )

        if sample["type"] == "bounding box":
            formatted_question = f"[refer] {formatted_question}"

        elif sample["type"] == "binary":
            formatted_question += ' Answer with a single word: "yes" or "no".'

        elif sample["type"] == "mcq":
            formatted_question += " Answer with exactly one of a, b, c, d."

        prompt, stop_str = build_prompt(formatted_question, conv_mode, use_im_start_end)

        input_ids = (
            tokenizer_image_token(
                prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            )
            .unsqueeze(0)
            .to(device)
        )

        pixel_values = image_processor.preprocess(
            image,
            crop_size={"height": crop_size, "width": crop_size},
            size={"shortest_edge": shortest_edge},
            return_tensors="pt",
        )["pixel_values"].to(
            device=device, dtype=getattr(model, "dtype", torch.float16)
        )

        stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=pixel_values,
                do_sample=False,
                temperature=temperature,
                top_p=top_p,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
            )

        input_token_len = input_ids.shape[1]
        output_text = tokenizer.decode(
            output_ids[0, input_token_len:], skip_special_tokens=True
        ).strip()

        if output_text.endswith(stop_str):
            output_text = output_text[: -len(stop_str)].strip()

        if sample["type"] == "mcq":
            predicted_answer = extract_answer(output_text)
        elif sample["type"] == "bounding box":
            predicted_answer = parse_bracket_values(output_text)
            sample["reference_output"] = parse_groundtruth(sample["reference_output"])
        else:
            predicted_answer = output_text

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

        torch.cuda.empty_cache()

    output_data = {
        "model": model_name,
        "results": results,
    }

    if output_json_path is None:
        output_json_path = "results.json"
        if categories is not None:
            output_json_path = "_".join(categories) + "_" + output_json_path
        if types is not None:
            output_json_path = "_".join(types) + "_" + output_json_path
        output_json_path = model_name + "_" + output_json_path

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    return output_data


# -------------------------
# CLI
# -------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="MBZUAI/geochat-7B")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--crop-size", type=int, default=504)
    parser.add_argument("--shortest-edge", type=int, default=504)

    parser.add_argument('--ben-types', type=str, default=None, help='Comma separated BEN types to include from the BigEarthNet.txt dataset')
    parser.add_argument('--ben-categories', type=str, default=None, help='Comma separated BEN categories to include from the BigEarthNet.txt dataset')


    args = parser.parse_args()

    run_geochat_inference(
        model_path=args.model_path,
        output_json_path=args.output_json,
        model_base=args.model_base,
        conv_mode=args.conv_mode,
        temperature=args.temperature,
        top_p=args.top_p,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        crop_size=args.crop_size,
        shortest_edge=args.shortest_edge,
        types=args.ben_types.split(',') if args.ben_types is not None else None,
        categories=args.ben_categories.split(',') if args.ben_categories is not None else None,
    )
