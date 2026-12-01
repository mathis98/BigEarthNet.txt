## SkyEyeGPT
This repository benchmarks [SkyEyeGPT](https://github.com/ZhanYang-nwpu/SkyEyeGPT) on BigEarthNet.txt.

### Installation and Setup

The environment is managed using conda, defined in the *environment.yml* file. To set up the environment, run the following command: 

```bash
conda env create -f environment.yml
conda activate minigpt4
```

Alternatively you can use micromamba:

```bash
micromamba create -f environment.yml
micromamba activate minigpt4
```

Additionally, you need to download checkpoints for the Llama-2 base model and SkyEyeGPT. For example, you can use the following commands to download the checkpoints:

```bash
hf download ZhanYang-nwpu/SkyEyeGPT \
    SkyEyeGPT.pt \
    --local-dir [CHECKPOINT_DIR]
```

```bash
hf download meta-llama/Llama-2-7b-chat-hf \
    --local-dir [LLAMA_DIR]
```

### Evaluation

The evaluation script is *main.py*. You can run it with the following command:

```bash
python main.py --ben-types "binary"
```

The following arguments are available:
- `--ben-types`: Comma separated `types` (binary, mcq, captioning, bounding box) to filter the BigEarthNet.txt dataset for. Can be excluded for all types.
- `--ben-categories`: Comma separated `categories` (adjacency, area, count, presence, climate zone, country, relative pos, season, point, reference) to filter the BigEarthNet.txt dataset for. Can be excluded for all categories.
- `--output-json`: The path for the results file. Defaulting to `SkyEyeGPT_{ben-types}_{ben-categories}_results.json`.

Example prompt to benchmark the binary and MCQ questions for the presence category.
```bash
python main.py --ben-types "binary","mcq" --ben-categories "presence"
```

Set the model paths to the download checkpoints in *eval_configs/minigptv2_eval.yaml* (ckpt) and *minigpt4/configs/models/minigpt_v2.yam* (llama\_model) respectively.

