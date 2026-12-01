import math
import re
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
import warnings
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoTokenizer
from typing import List
import numpy as np
import wandb
import random
from transformers.trainer_pt_utils import LabelSmoother

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size, imagenet=True):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD

    if imagenet:
        transform = T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize(
                    (input_size, input_size), interpolation=InterpolationMode.BICUBIC
                ),
                T.ToTensor(),
                T.Normalize(mean=MEAN, std=STD),
            ]
        )
    else:
        transform = T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize(
                    (input_size, input_size), interpolation=InterpolationMode.BICUBIC
                ),
                T.ToTensor(),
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


def load_image(image, input_size=448, max_num=12):
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
        transform = build_transform(input_size=input_size)
    else:
        image = T.ToPILImage()(image)
        transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(
        image, image_size=input_size, use_thumbnail=True, max_num=max_num
    )
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


class LinearWarmupCosineAnnealingLR(LRScheduler):
    """
    Sets the learning rate of each parameter group to follow a linear warmup schedule
    between warmup_start_lr and base_lr followed by a cosine annealing schedule between
    base_lr and eta_min.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        warmup_start_lr: float = 0.0,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        """
        Args:
            optimizer (Optimizer): Wrapped optimizer.
            warmup_epochs (int): Maximum number of iterations for linear warmup
            max_epochs (int): Maximum number of iterations
            warmup_start_lr (float): Learning rate to start the linear warmup.
                                     Default: 0.
            eta_min (float): Minimum learning rate. Default: 0.
            last_epoch (int): The index of last epoch. Default: -1.
        """
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min

        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        """Compute learning rate using chainable form of the scheduler."""
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, "
                "please use `get_last_lr()`.",
                UserWarning,
            )

        if self.last_epoch == 0:
            return [self.warmup_start_lr] * len(self.base_lrs)
        if self.last_epoch < self.warmup_epochs:
            return [
                group["lr"]
                + (base_lr - self.warmup_start_lr) / (self.warmup_epochs - 1)
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]
        if self.last_epoch == self.warmup_epochs:
            return self.base_lrs
        if (self.last_epoch - 1 - self.max_epochs) % (
            2 * (self.max_epochs - self.warmup_epochs)
        ) == 0:
            return [
                group["lr"]
                + (base_lr - self.eta_min)
                * (1 - math.cos(math.pi / (self.max_epochs - self.warmup_epochs)))
                / 2
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]

        return [
            (
                1
                + math.cos(
                    math.pi
                    * (self.last_epoch - self.warmup_epochs)
                    / (self.max_epochs - self.warmup_epochs)
                )
            )
            / (
                1
                + math.cos(
                    math.pi
                    * (self.last_epoch - self.warmup_epochs - 1)
                    / (self.max_epochs - self.warmup_epochs)
                )
            )
            * (group["lr"] - self.eta_min)
            + self.eta_min
            for group in self.optimizer.param_groups
        ]


tokenizer = AutoTokenizer.from_pretrained(
    "OpenGVLab/InternVL3-1B", trust_remote_code=True, use_fast=False
)


def input_to_instruction(prompt, caption="", num_tokens=706):
    # system_msg = "你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。"

    # prompt = "Please provide the bounding box coordinates of the region this sentence describes: <ref>agricultural field</ref>"

    # Insert image tokens
    # prompt = prompt + " <image>"
    prompt = "<image>\n" + prompt
    image_tokens = "<img>" + "<IMG_CONTEXT>" * num_tokens + "</img>"
    prompt = prompt.replace("<image>", image_tokens)

    # Build messages
    # system_message = f"<|im_start|>system\n{system_msg}<|im_end|>\n"
    user_message = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    assistant_message = f"<|im_start|>assistant\n{caption}<|im_end|>"

    full_text = user_message + assistant_message

    # Tokenize
    tokenized_input = tokenizer(
        full_text,
        return_tensors="pt",
        padding="max_length",
        truncation=False,
        max_length=2048,
    )

    input_ids = tokenized_input["input_ids"]
    attention_mask = tokenized_input["attention_mask"].squeeze(0)

    # Prepare labels
    labels = input_ids.clone()
    IGNORE_TOKEN_ID = LabelSmoother.ignore_index

    # Ignore padding
    labels[input_ids == tokenizer.pad_token_id] = IGNORE_TOKEN_ID

    # Compute lengths
    sys_hum_len = len(tokenizer(user_message, add_special_tokens=False).input_ids)
    assist_prefix_len = len(
        tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    )

    # Mask everything before assistant content
    labels[0, : sys_hum_len + assist_prefix_len] = IGNORE_TOKEN_ID

    # Mask everything after assistant end (<|im_end|>)
    # assistant_ids = tokenizer(assistant_message, add_special_tokens=False).input_ids
    assistant_content_ids = tokenizer(
        caption + "<|im_end|>", add_special_tokens=False
    ).input_ids
    assistant_start = sys_hum_len + assist_prefix_len
    assistant_end = assistant_start + len(assistant_content_ids)

    # Include trailing newline (if present) and anything after
    labels[0, assistant_end : assistant_end + 1] = IGNORE_TOKEN_ID
    labels[0, assistant_end + 1 :] = IGNORE_TOKEN_ID

    instruction = user_message + "<|im_start|>assistant\n"

    tokenized_instruction = tokenizer(
        instruction,
        return_tensors="pt",
        padding="max_length",
        truncation=False,
        max_length=2048,
    )

    instruction = tokenized_instruction["input_ids"]
    instruction_mask = tokenized_instruction["attention_mask"].squeeze(0)

    return input_ids, attention_mask, labels, instruction, instruction_mask


def split_instruction_output(text):
    # Find the positions of 'user' and 'assistant' in the text
    user_pos = text.find("user")
    assistant_pos = text.find("assistant")

    # Extract the instruction (text between 'user' and 'assistant')
    instruction = text[user_pos + len("user") : assistant_pos].strip()

    # Extract the output (text after 'assistant')
    output = text[assistant_pos + len("assistant") :].strip()

    return instruction, output


def get_rgb_image(s2_features):
    rgb_features = s2_features[[2, 1, 0]]

    rgb_means = [438.3720703125, 614.0556640625, 588.4096069335938]
    rgb_stds = [607.02685546875, 603.2968139648438, 684.56884765625]

    rgb_means_tensor = torch.tensor(rgb_means).view(-1, 1, 1).to(s2_features.device)
    rgb_stds_tensor = torch.tensor(rgb_stds).view(-1, 1, 1).to(s2_features.device)

    rgb_denorm = rgb_features * rgb_stds_tensor + rgb_means_tensor
    r, g, b = (
        rgb_denorm[0].cpu().numpy(),
        rgb_denorm[1].cpu().numpy(),
        rgb_denorm[2].cpu().numpy(),
    )

    def normalize_band(band):
        return (band - band.min()) / (band.max() - band.min())

    r_norm = normalize_band(r)
    g_norm = normalize_band(g)
    b_norm = normalize_band(b)

    rgb_image = np.dstack((r_norm, g_norm, b_norm)) * 255
    rgb_image = rgb_image.astype(np.uint8)

    return wandb.Image(rgb_image)


def classify_indices(*lists):
    length = len(lists[0])
    edge_list = [i for i in range(length) if any(lst[i] in (0, 1) for lst in lists)]
    middle_list = [i for i in range(length) if i not in edge_list]

    return edge_list, middle_list


def get_random_prompt():
    image_description_prompts_loc = [
        "Describe this image in detail.",
        "Describe the satellite image in detail.",
        "Describe this satellite image, including the location, season, and observed land cover.",
        "Provide a detailed description of the image, specifying the geographic region and land cover types.",
        "Explain what this satellite image shows, mentioning the location, season, and landscape features.",  # 5
        "Describe the content of the image, including the region, climate zone, and land cover distribution.",
        "Provide a comprehensive description of the scene, including the location, seasonal context and land cover distribution.",
        "Explain what can be seen in this satellite image, specifying where and when it was captured.",
        "Give a detailed overview of the image content, including the geographic location and land cover features.",
        "Describe the landscape shown in this satellite image, mentioning the region, climate, and land cover classes.",  # 10
        "Provide a description of this image, including the location, season, and distribution of land cover types.",
        "Explain the observed features in the image, specifying the geographic and seasonal context.",
        "Provide a description of this satellite image, including its geographic location, season, and land cover types.",
        "Describe the image, specifying the region, climate, and landscape features.",
        "Explain the content of the image, highlighting the location, seasonal context, and land cover distribution.",  # 15
        "Give a detailed overview of this satellite scene, including the region and land cover classes.",
        "Describe the image, noting where it was captured, the season, and the distribution of land cover types.",
        "Provide an analysis of the satellite image, mentioning the geographic location, season, and land cover features.",
        "Explain what this image shows, including the region, climate zone, and land cover characteristics.",
        "Describe the observed landscape, specifying the geographic location, season, and land cover composition.",  # 20
        "Provide a detailed summary of the scene, including the location and distribution of different land cover types.",
        "Explain the features in the image, highlighting the geographic context, season, and land cover classes.",
        "Describe the content of the satellite image, including where and when it was captured and the landscape composition.",
        "Provide a detailed description, mentioning the location, seasonal context, and different land covers.",
        "Explain the distribution of land cover in this image, including the geographic region and season.",  # 25
        "Give a comprehensive overview of the image, specifying the location, climate, and landscape features.",
        "Describe the satellite scene, including the region, time of year, and land cover classes.",
        "Provide an description of the image content, highlighting the geographic location, season, and spatial patterns.",
        "Explain the landscape features visible in this image, including where and when it was captured.",
        "Describe this satellite image, noting the region, seasonal context, and distribution of land cover types.",  # 30
        "Provide a summary of the scene, including geographic information, season, and land cover classes.",
        "Explain the observed land cover and spatial patterns, including the location and climate context.",
    ]

    random_elem = random.choice(image_description_prompts_loc)

    return random_elem


def safe_div(a, b):
    return a / b if b > 0 else 0.0


def to_json_safe(x):
    if torch.is_tensor(x):
        if x.ndim == 0:
            return x.item()
        return x.tolist()
    return x


def parse_groundtruth(s):
    return [float(x) for x in re.findall(r"-?\d*\.?\d+", s)]
