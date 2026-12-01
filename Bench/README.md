# BigEarthNet.txt Benchmarking

This is the repository for benchmarking a variety of VLMs on the bench part of BigEarthnet.txt.

## Structure

The respective code for evaluation is in the model subfolder. Please refer to the README.md in the model subfolder for more details on how to run the specific model evaluation.

## Prerequisites

### Data

The code assumes you have `BENv2.lmdb` and `BigEarthNet.txt.parquet` files both obtainable according to the [huggingface](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt). Please add the respective paths to the `config.yaml`.

### Evaluation

After running the respective model evaluation, you will get a `results.json` file in the model subfolder. You can then use respective scripts in the `eval/` subfolder to evaluate the results. Add the path to the result file via the `--input` argument.

- `eval/eval_bounding_box.py`: Evaluates the results for the referring expression detection annotations.
- `eval/eval_captioning.py`: Evaluates the results for captioning annotations.
- `eval/eval_binary.py`: Evaluates the results for binary VQA annotations.
- `eval/eval_mcq.py`: Evaluates the results for MCQ annotations.
