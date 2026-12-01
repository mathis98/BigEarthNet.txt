import json
import re
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path

from PIL import Image
import torch
import argparse
from minigpt4.common.registry import registry
from minigpt4.common.config import Config
from minigpt4.conversation.conversation import Conversation, SeparatorStyle, Chat

import argparse
import yaml
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ben_txt_datamodule import BENTxTDataset

# Load the lmdb path and BigEarthNet.txt.parquet path from the config
with open("../../config.yaml", "r") as f:
    config = yaml.safe_load(f)
LMDB_PATH = Path(config["paths"]["lmdb_path"])
BEN_TXT_PATH = Path(config["paths"]["metadata_path"])


def safe_div(a, b):
    return a / b if b != 0 else 0


def disable_torch_init():
    setattr(torch.nn.Linear, "reset_parameters", lambda x: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda x: None)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark SkyEyeGPT Model")
    parser.add_argument(
        "--cfg-path",
        default="eval_configs/minigptv2_eval.yaml",
        help="path to configuration file.",
    )
    parser.add_argument(
        "--gpu-id", type=int, default=0, help="specify the gpu to load the model."
    )
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file (deprecate), "
        "change to --cfg-options instead.",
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
    return args


def parse_groundtruth(s):
    return [float(x) for x in re.findall(r"-?\d*\.?\d+", s)]


def extract_answer(response):
    response = response.strip().upper()

    if response and response[0] in ["A", "B", "C", "D"]:
        return response[0].lower()

    return "-"


def extract_bbox(text: str):
    pattern = r"\{<(\d+)><(\d+)><(\d+)><(\d+)>\}"
    match = re.search(pattern, text)

    if not match:
        return [0, 0, 0, 0]

    return [round(int(v) / 100, 2) for v in match.groups()]


def run_our_inference(output_json_path=None, types=None, categories=None):
    # disable_torch_init()

    print("Loading Configuration...")

    args = parse_args()
    cfg = Config(args)

    device = "cuda:{}".format(args.gpu_id)
    torch.set_default_dtype(torch.float32)

    model_config = cfg.model_cfg
    model_config.device_8bit = None
    model_config.load_in_8bit = False

    model_cls = registry.get_model_class(model_config.arch)
    model = model_cls.from_config(model_config).to(device)

    vis_processor_cfg = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
    vis_processor = registry.get_processor_class(vis_processor_cfg.name).from_config(
        vis_processor_cfg
    )

    model = model.eval()

    CONV_VISION = Conversation(
        system="",
        roles=(r"<s>[INST] ", r" [/INST]"),
        messages=[],
        offset=2,
        sep_style=SeparatorStyle.SINGLE,
        sep="",
    )

    chat = Chat(model, vis_processor, device=device)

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
        ref_token=["", ""],
        # point_token=["<point>", "</point>"],
        splits=["bench"],
    )

    print(f"BEN-TxT dataset loaded with {len(ds)} samples.")

    pbar = tqdm(ds, desc="Evaluating", dynamic_ncols=True)

    for sample in pbar:
        image = sample["image_input"]
        image = (image / 2000) * 255
        image = image.to(torch.uint8).to(device)

        image = image.permute(1, 2, 0)

        image = Image.fromarray(image.cpu().numpy(), mode="RGB")

        chat_state = CONV_VISION.copy()
        img_list = []

        chat.upload_img(image, chat_state, img_list)

        formatted_question = sample["text_input"]
        if sample["type"] == "captioning" or sample["category"] == "area":
            formatted_question = (
                "The whole image area is 1440000 square meters. " + formatted_question
            )

        if sample["type"] == "binary":
            formatted_question += ' Answer with a single word: "yes" or "no".'
            formatted_question = f"[vqa] {formatted_question}"

        elif sample["type"] == "mcq":
            formatted_question += " answer with exactly one of a, b, c, d."
            formatted_question = f"[vqa] {formatted_question}"

        elif sample["type"] == "captioning":
            formatted_question = f"[caption] {formatted_question}"

        elif sample["type"] == "bounding box":
            formatted_question = f"[refer] {formatted_question}"

        chat.ask(formatted_question, chat_state)

        chat.encode_img(img_list)

        with torch.no_grad():
            outputs = chat.answer(
                conv=chat_state,
                img_list=img_list,
                temperature=0.2,
                max_new_tokens=64,
                max_length=2000,
            )[0]

        gt_answer = sample["reference_output"]

        predicted_answer = "-"

        if sample["type"] == "mcq":
            gt = sample["reference_output"]
            pred = extract_answer(outputs)
            predicted_answer = pred

        elif sample["type"] == "binary":
            gt = gt_answer.lower().strip()
            pred = outputs.lower().strip()

            predicted_answer = pred

        elif sample["type"] == "bounding box":
            predicted_answer = extract_bbox(outputs.strip())
            sample["reference_output"] = parse_groundtruth(sample["reference_output"])

        else:
            predicted_answer = outputs.strip()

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

    output_data = {
        "model": "SkyEyeGPT",
        "results": results,
    }

    if output_json_path is None:
        output_json_path = "results.json"
        if categories is not None:
            output_json_path = "_".join(categories) + "_" + output_json_path
        if types is not None:
            output_json_path = "_".join(types) + "_" + output_json_path
        output_json_path = "SkyEyeGPT" + "_" + output_json_path

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"Results are written to {output_json_path}")

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    args = parse_args()

    run_our_inference(
        args.output_json,
        types=args.ben_types.split(",") if args.ben_types is not None else None,
        categories=args.ben_categories.split(",")
        if args.ben_categories is not None
        else None,
    )
