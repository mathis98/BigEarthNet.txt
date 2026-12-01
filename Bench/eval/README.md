This folder contains the evaluation scripts used to calculate different metrics for captioning, binary VQA, MCQ, and referring expression detection annotations of BigEarthNet.txt.

### Installation and Setup

In order to run the code you need to have *uv* installed. You can install it via:

```bash
pip install uv
```

After installing *uv*, you can install the environment via:
```bash
uv sync --python 3.10
```

### Evaluation - Captioning
Before the first evaluation, please download the WordNet corpus required to calculate the METEOR score. Then use `eval_captioning.py` to calculate the captioning metrics.

```bash
uv run python -c "import nltk; nltk.download('wordnet')"
uv run eval_captioning.py --input path/to/captioning_results.json
```

### Evaluation - Binary
Use `eval_binary.py` to calculate the accuracy metric for the binary annotations for each category and overall.

```bash
uv run eval_binary.py --input path/to/binary_results.json
```

### Evaluation - MCQ
Use `eval_mcq.py` to calculate the accuracy metric for the MCQ annotations for each category and overall.

```bash
uv run eval_mcq.py --input path/to/mcq_results.json
```

### Evaluation - Referring Expression Detection
Use `eval_bounding_box.py` to calculate the mIoU score and accuracy@k for the referring expression detection annotations.

```bash
uv run eval_bounding_box.py --input path/to/bounding_box_results.json
```