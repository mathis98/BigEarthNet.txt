## GPT-5.2 BigEarthNet.txt Benchmarking
This repository benchmarks [GPT-5.2](https://openai.com/de-DE/index/introducing-gpt-5-2/) on BigEarthNet.txt.

### Installation and Setup

In order to run the code you need to have *uv* installed. You can install it via:

```bash
pip install uv
```

After installing *uv*, you can install the environment via:
```bash
uv sync --python 3.10
```

You need to obtain `BigEarthNet.txt.parquet` from [huggingface](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt). The image data is provided via a link in the GPT requests.

### GPT5.2 Batch Processing TODO
For each sample in the BigEarthNet.txt benchmark split, a request will be generated that is processed by GPT-5.2. The requests will be written in batches (1000 samples per batch file) and need to be manually uploaded to the [Batch API of OpenAI](https://developers.openai.com/api/docs/guides/batch). The batches will be written to `batches/`.

```bash
uv run prepare_batch_jsonl.py
```

The following arguments are available:
- `--ben-types`: Comma separated `types` (binary, mcq, captioning, bounding box) to filter the BigEarthNet.txt dataset for. Can be excluded for all types.
- `--ben-categories`: Comma separated `categories` (adjacency, area, count, presence, climate zone, country, relative pos, season, point, reference) to filter the BigEarthNet.txt dataset for. Can be excluded for all categories.


Example prompt to prepare batches for the binary and MCQ questions for the presence category.
```bash
uv run prepare_batch_jsonl.py --ben-types "binary","mcq" --ben-categories "presence"
```

After OpenAI has processed the batches, download the generated response files to `replies/` and transform the JSONL files to the required evaluation format.

```bash
uv run transform_jsonl.py
```

The following arguments are available:
- `--input-dir`: Input path to the directory containing OpenAI batch replies in JSONL format. Defaulting to `replies/`.
- `--output-file`: Output path for the transformed JSON file. Defaulting to `gpt5_2_results.json`