## LHRS-Bot BigEarthNet.txt Benchmarking
This repository benchmarks [LHRS-Bot](https://github.com/NJU-LHRS/LHRS-Bot) on BigEarthNet.txt.

### Installation and Setup

In order to run the code you need to have *uv* installed. You can install it via:

```bash
pip install uv
```

You need the *Final.pt* checkpoint according to the [LHRS-Bot GitHub](https://github.com/NJU-LHRS/LHRS-Bot).

### Evaluation

The evaluation script is *main.py*. You can run it with the following command:

```bash
uv run main.py --ben-types "binary","mcq"
```

The following arguments are available:
- `--ben-types`: Comma separated `types` (binary, mcq, captioning, bounding box) to filter the BigEarthNet.txt dataset for. Can be excluded for all types.
- `--ben-categories`: Comma separated `categories` (adjacency, area, count, presence, climate zone, country, relative pos, season, point, reference) to filter the BigEarthNet.txt dataset for. Can be excluded for all categories.
- `--output-json`: The path for the results file. Defaulting to `LHRS-Bot_{ben-types}_{ben-categories}_results.json`.

Example prompt to benchmark the binary and MCQ questions for the presence category.
```bash
uv run main.py --ben-types "binary","mcq" --ben-categories "presence"
```