import os
from vllm import LLM, SamplingParams
import pandas as pd
from pathlib import Path
import tomllib
from transformers import AutoTokenizer, GenerationConfig

root_env = os.getenv("DEVENV_ROOT")

cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES")

print(f"CUDA_VISIBLE_DEVICES={cuda_visible_devices}")

num_available_gpus = len(cuda_visible_devices.split(","))

if cuda_visible_devices is None:
    raise ValueError(
        "No CUDA devices detected! Requires at least two H100 GPUs with CUDA12!"
    )

max_samples = None

tensor_parallel_size = None

for i in range(1, num_available_gpus + 1):
    # 40 is specific to the model!
    if 40 % i == 0:
        tensor_parallel_size = i

print(
    f"Detected {num_available_gpus=}, will set `tensor_parallel_size` to the largest possible value {tensor_parallel_size=}"
)

# from: https://docs.vllm.ai/en/stable/examples/offline_inference/reproducibility.html
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
SEED = 42

model_hf = "RedHatAI/Llama-4-Scout-17B-16E-Instruct-quantized.w4a16"
# https://docs.vllm.ai/en/latest/configuration/optimization.html

l = LLM(
    model=model_hf,
    seed=SEED,
    # https://docs.vllm.ai/en/latest/examples/offline_inference/prefix_caching.html?h=prefix
    # -> If possible, I want to have prefix-caching enabled, as it should help to speed up the dataset generation quite a bit!
    enable_prefix_caching=True,
    task="generate",
    tensor_parallel_size=tensor_parallel_size,
    # max_model_len: Sets the upper bound for any single request's total token count
    max_model_len=8192,
    # gpu_memory_utilization=0.9 is the default
    gpu_memory_utilization=0.9,
)

gen_cfg = GenerationConfig.from_pretrained(model_hf)

# https://docs.vllm.ai/en/latest/api/vllm/index.html#vllm.SamplingParams
sampling_params = SamplingParams(
    temperature=gen_cfg.temperature,
    stop_token_ids=gen_cfg.eos_token_id,
    top_p=gen_cfg.top_p,
    seed=SEED,
    max_tokens=2048,
)

tokenizer = AutoTokenizer.from_pretrained(model_hf)

prompts = tomllib.loads(Path(f"{root_env}/vllm_runner/system_prompt.toml").read_text())
paraphrase_prompt = prompts["paraphrase"]

full_paraphrase_prompt = paraphrase_prompt["header"] + paraphrase_prompt["rules"] + paraphrase_prompt["examples"]

system_prompt = full_paraphrase_prompt

df = pd.read_parquet(f"{root_env}/data/template_captions.parquet").sort_values(
    "caption", ignore_index=True
)

inp_df = df if max_samples is None else df.head(max_samples)

inp_captions = inp_df["caption"].to_list()
messages = [
    [
        {
            "role": "system",
            "content": system_prompt,
        },
        {"role": "user", "content": caption},
    ]
    for caption in inp_captions
]

# VLM: https://docs.vllm.ai/en/stable/features/multimodal_inputs.html#offline-inference
outputs = l.chat(messages, sampling_params=sampling_params)

# Self-refinement
refinement_prompt = prompts["refinement"]
self_refinement_prompt = refinement_prompt["prompt"]

refined_messages = [
    [
        *message,
        {"role": "assistant", "content": output.outputs[0].text},
        {"role": "user", "content": self_refinement_prompt},
    ]
    for message, output in zip(messages, outputs)
]

refined_outputs = l.chat(refined_messages, sampling_params=sampling_params)

refined_res = pd.DataFrame.from_dict(
    {
        "patch_id": inp_df.patch_id,
        "refined_caption": [
            refined_output.outputs[0].text for refined_output in refined_outputs
        ],
    }
)

# Save the refined results to a parquet file
refined_res.to_parquet(f"{root_env}/data/llm_captions_result.parquet")
