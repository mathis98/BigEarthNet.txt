import json
import re
import torch
import transformers
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import ml_collections

from lhrs.CustomTrainer.utils import ConfigArgumentParser, str2bool
from lhrs.Dataset.build_transform import build_vlp_transform
from lhrs.Dataset.conversation import SeparatorStyle, default_conversation
from lhrs.models import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IMAGE_TOKEN_INDEX,
    build_model,
    tokenizer_image_token,
)
from lhrs.utils import KeywordsStoppingCriteria, type_dict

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
    return a / b if b > 0 else 0.0


def load_image(image_file):
    """加载图像"""
    image = Image.open(image_file).convert("RGB")
    return image


def parse_groundtruth(s):
    return [float(x) for x in re.findall(r"-?\d*\.?\d+", s)]


def extract_bbox(text, divisor=224.0):
    # Try to find the full box first: [x1, y1, x2, y2] = [...]
    full_pattern = r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
    match = re.search(full_pattern, text)
    if match:
        coords = [float(v) for v in match.groups()]
    else:
        # Try to find two separate pairs: [x1, y1] and [x2, y2]
        pair_pattern = r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
        pairs = re.findall(pair_pattern, text)
        if len(pairs) >= 2:
            coords = [
                float(pairs[0][0]),
                float(pairs[0][1]),
                float(pairs[1][0]),
                float(pairs[1][1]),
            ]
        else:
            # No box found
            return [0, 0, 0, 0]

    return [round(v / divisor, 2) for v in coords]


def disable_torch_init():
    """禁用torch默认初始化以加速模型创建"""
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)


def extract_answer(response):
    if not response:
        return None

    text = response.strip()

    # --------------------------------------------------
    # 1. EXACT answer only: "a" / "b" / "c" / "d"
    # --------------------------------------------------
    if re.fullmatch(r"[ABCDabcd]", text):
        return text.upper()

    text = text.upper()

    # --------------------------------------------------
    # 2. Answer with delimiters: a) (a) a. a:
    # --------------------------------------------------
    match = re.search(
        r"(?<![A-Z])"  # not part of a word
        r"[\(\[]?\s*"  # optional opening bracket
        r"([ABCD])"  # the option
        r"\s*[\)\].:]"  # required delimiter
        r"(?![A-Z])",  # not part of a word
        text,
    )
    if match:
        return match.group(1)

    # --------------------------------------------------
    # 3. Explicit answer phrases
    # --------------------------------------------------
    patterns = [
        r"答案是\s*[\(\[]?\s*([ABCD])",
        r"答案为\s*[\(\[]?\s*([ABCD])",
        r"选\s*([ABCD])",
        r"选择\s*([ABCD])",
        r"ANSWER\s*(IS|:)?\s*[\(\[]?\s*([ABCD])",
        r"THE ANSWER\s*(IS|:)?\s*[\(\[]?\s*([ABCD])",
        r"CORRECT ANSWER\s*(IS|:)?\s*[\(\[]?\s*([ABCD])",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.groups()[-1]

    return "-"


def format_question_with_candidates(question, candidates):
    """格式化问题，添加候选选项"""
    formatted = f"{question}\n"
    for key in sorted(candidates.keys()):
        formatted += f"{key}. {candidates[key]}\n"
    formatted += "Please answer with only the letter of the correct option (A, B, C, or D). One letter answer only!"
    return formatted


def run_our_inference(
    config_path, model_path, output_json_path=None, types=None, categories=None
):
    accelerator = "gpu"
    temperature = 0.2
    disable_torch_init()
    parser = ConfigArgumentParser()

    # 解析配置
    print("Loading configuration...")
    import sys

    old_argv = sys.argv
    sys.argv = ["", "--config", config_path]
    config = parser.parse_args(wandb=False)
    sys.argv = old_argv
    sys.argv = old_argv

    config = ml_collections.config_dict.ConfigDict(config)
    config.model_path = model_path
    config.accelerator = accelerator
    config.adjust_norm = False

    # 构建模型
    print("Building LHRS model...")
    model = build_model(config, activate_modal=("rgb", "text"))
    sum(p.numel() for p in model.parameters())
    # exit()

    # 构建vision processor
    if getattr(config, "hf_model", False):
        vision_processor = model.get_image_processor()
    else:
        vision_processor = build_vlp_transform(config, is_train=False)

    dtype = type_dict[config.dtype]
    model.to(dtype)

    # 加载模型权重
    print(f"Loading model weights from {model_path}...")
    if getattr(config, "hf_model", False):
        msg = model.custom_load_state_dict(model_path, strict=False)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            config.path, use_fast=False
        )
    else:
        if hasattr(model, "custom_load_state_dict"):
            msg = model.custom_load_state_dict(model_path)
        else:
            ckpt = torch.load(model_path, map_location="cpu")
            if "model" in ckpt:
                ckpt = ckpt["model"]
            msg = model.load_state_dict(ckpt, strict=False)
            del ckpt
        tokenizer = model.text.tokenizer
    print(msg)

    # 设置设备
    if accelerator == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device(accelerator)
    model.to(device)
    model.eval()

    results = []

    print("Starting inference...")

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

        image_tensor = (
            (vision_processor(image, return_tensors="pt"))
            .pixel_values.to(device)
            .to(dtype)
        )

        formatted_question = sample["text_input"]

        if sample["type"] == "captioning" or sample["category"] == "area":
            formatted_question = (
                "The whole image area is 1440000 square meters. " + formatted_question
            )

        if sample["type"] == "bounding box":
            # Add special tokens for bounding box
            formatted_question += " Output ONLY the bounding box as [x1, y1, x2, y2]. Coordinates must be in the 224x224 image space. Do not include any other text."
            pass

        elif sample["type"] == "binary":
            formatted_question += ' Answer with a single word: "yes" or "no".'

        elif sample["type"] == "mcq":
            formatted_question += " Answer with exactly one of a, b, c, d."

        # 构建对话
        conv = default_conversation.copy()

        # 添加图像token
        if config.tune_im_start:
            inp = (
                DEFAULT_IM_START_TOKEN
                + DEFAULT_IMAGE_TOKEN
                + DEFAULT_IM_END_TOKEN
                + "\n"
                + formatted_question
            )
        else:
            inp = DEFAULT_IMAGE_TOKEN + "\n" + formatted_question

        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        # tokenize
        input_ids = (
            tokenizer_image_token(
                prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            )
            .unsqueeze(0)
            .to(device)
        )

        # stopping criteria
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

        # 生成
        try:
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor,
                    do_sample=(temperature > 0),
                    max_new_tokens=2048,
                    temperature=temperature if temperature > 0 else 1.0,
                    use_cache=True,
                    stopping_criteria=[stopping_criteria],
                )

            # 解码
            outputs = tokenizer.decode(output_ids[0]).strip()
            outputs = outputs.split("<s>")[-1].strip()  # remove <s>

            # 清理stop_str
            if outputs.endswith(stop_str):
                outputs = outputs[: -len(stop_str)].strip()

        except Exception as e:
            print(f"Error generating response for {sample['ID']}: {e}")
            outputs = ""

        # 提取答案
        # predicted_answer = extract_answer(outputs)
        # print(f"Q: {formatted_question}")
        # print(f"Predicted Answer: {outputs}, Ground Truth: {sample['reference_output']}")
        gt_answer = sample["reference_output"]

        predicted_answer = "-"

        print(f"DEBUG: {outputs}")

        # ------------------------
        # MCQ
        # ------------------------
        if sample["type"] == "mcq":
            gt = sample["reference_output"]
            pred = extract_answer(outputs).lower()
            predicted_answer = pred

        # ------------------------
        # Binary
        # ------------------------
        elif sample["type"] == "binary":
            gt = sample["reference_output"].lower()

            if outputs.lower().startswith("yes"):
                pred = "yes"
            elif outputs.lower().startswith("no"):
                pred = "no"
            else:
                pred = "-"

            predicted_answer = pred

        # ------------------------
        # Bounding Box (not evaluated here)
        # ------------------------
        elif sample["type"] == "bounding box":
            predicted_answer = extract_bbox(outputs)
            sample["reference_output"] = parse_groundtruth(sample["reference_output"])

        # ------------------------
        # Captioning (not evaluated here)
        # ------------------------
        else:
            predicted_answer = outputs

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
                "response": outputs,
                "predicted_answer": predicted_answer,
                "gt_answer": sample["reference_output"],
            }
        )

    # ------------------------
    # Final Metrics
    # -----------------------

    output_data = {
        "model": "LHRS-Bot",
        "results": results,
    }

    if output_json_path is None:
        output_json_path = "results.json"
        if categories is not None:
            output_json_path = "_".join(categories) + "_" + output_json_path
        if types is not None:
            output_json_path = "_".join(types) + "_" + output_json_path
        output_json_path = "LHRS-Bot" + "_" + output_json_path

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
    parser.add_argument(
        "--config",
        type=str,
        default="Config/multi_modal_eval.yaml",
        help="Path to model config file",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="FINAL.pt",
        help="Path to model checkpoint",
    )

    args = parser.parse_args()

    run_our_inference(
        args.config,
        args.model_path,
        args.output_json,
        types=args.ben_types.split(",") if args.ben_types is not None else None,
        categories=args.ben_categories.split(",")
        if args.ben_categories is not None
        else None,
    )
