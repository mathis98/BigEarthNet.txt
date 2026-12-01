# GeoChat BigEarthNet.txt Benchmarking
This repository benchmarks [GeoChat](https://github.com/mbzuai-oryx/GeoChat) on BigEarthNet.txt.

### Installation and Setup
```bash
conda create -n geochat python=3.10
conda activate geochat
pip install --upgrade pip  # enable PEP 660 support
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118 # Install pytorch with CUDA 11.8
pip install -e .
```

You need to obtain `BigEarthNet.txt.parquet` and BENv2.lmdb files according to [huggingface](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt). Set the paths in `../config.yaml` accordingly.

### Evaluation

The evaluation script is `geochat/eval/bench_geochat_ben_txt.py`. You can run it with the following command:

```bash
python geochat/eval/bench_geochat_ben_txt.py
```

The following arguments are available:
- `--ben-types`: Comma separated `types` (binary, mcq, captioning, bounding box) to filter the BigEarthNet.txt dataset for. Can be excluded for all types.
- `--ben-categories`: Comma separated `categories` (adjacency, area, count, presence, climate zone, country, relative pos, season, point, reference) to filter the BigEarthNet.txt dataset for. Can be excluded for all categories.
- `--output-json`: The path for the results file. Defaulting to `geochat-7B_{ben-types}_{ben-categories}_results.json`.

Example prompt to benchmark the binary and MCQ questions for the presence category.
```bash
python geochat/eval/bench_geochat_ben_txt.py --ben-types "binary","mcq" --ben-categories "presence"
```