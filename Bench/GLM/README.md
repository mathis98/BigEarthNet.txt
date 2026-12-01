## GLM-4.6V-Flash BigEarthNet.txt Benchmarking
This repository benchmarks [GLM-4.6V-Flash](https://huggingface.co/zai-org/GLM-4.6V-Flash) on BigEarthNet.txt.

### Installation and Setup

In order to run the code you need to have *uv* installed. You can install it via:

```bash
pip install uv
```

After installing *uv*, you can install the environment via:
```bash
uv sync --python 3.12
```

You need to obtain `BigEarthNet.txt.parquet` and BENv2.lmdb files according to [huggingface](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt). Set the paths in *main.py* accordingly.

### Evaluation

The evaluation script is *main.py*. You can run it with the following command:

```bash
uv run main.py
```

The following arguments are available:
- `--ben-types`: Comma separated `types` (binary, mcq, captioning, bounding box) to filter the BigEarthNet.txt dataset for. Can be excluded for all types.
- `--ben-categories`: Comma separated `categories` (adjacency, area, count, presence, climate zone, country, relative pos, season, point, reference) to filter the BigEarthNet.txt dataset for. Can be excluded for all categories.
- `--output-json`: The path for the results file. Defaulting to `GLM-4.6V-Flash_{ben-types}_{ben-categories}_results.json`.

Example prompt to benchmark the binary and MCQ questions for the presence category.
```bash
uv run main.py --ben-types "binary","mcq" --ben-categories "presence"
```