## LLaVA-OneVision-Qwen2-7B
This repository benchmarks [LLaVA-OneVision](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf) on BigEarthNet.txt.

### Installation and Setup

In order to run the code you need to have *uv* installed. You can install it via:

```bash
pip install uv
```

### Evaluation

The evaluation script is *main.py*. You can run it with the following command:

```bash
uv run main.py --ben-types "binary"
```

The following arguments are available:
- `--ben-types`: Comma separated `types` (binary, mcq, captioning, bounding box) to filter the BigEarthNet.txt dataset for. Can be excluded for all types.
- `--ben-categories`: Comma separated `categories` (adjacency, area, count, presence, climate zone, country, relative pos, season, point, reference) to filter the BigEarthNet.txt dataset for. Can be excluded for all categories.
- `--output-json`: The path for the results file. Defaulting to `LLaVA-OV_{ben-types}_{ben-categories}_results.json`.

Example prompt to benchmark the binary and MCQ questions for the presence category.
```bash
uv run main.py --ben-types "binary","mcq" --ben-categories "presence"
```