# BigEarthNet.txt Benchmarking

This is the repository for benchmarking a variety of VLMs on the bench part of BigEarthnet.txt.

<p align="center">
<img src="../dataset.svg" alt="BigEarthNet.txt Overview" width="800">
</p>

This folder contains the code of InternVL\* an adaptation of InternVL to multispectral input.
These are all scripts for fine-tuning and evaulating the model on BigEarthNet.txt. The dataset is available at [txt.bigearth.net](https://txt.bigearth.net/).

## Citation

If you use this work please cite as:

> J. Herzog, M. Adler, L. Hackel, Y. Shu, A. Zavras, I. Papoutsis, P. Rota, B. Demir, "BigEarthNet.txt: A Large-Scale Multi-Sensor Image-Text Dataset and Benchmark for Earth Observation", Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), Lake Buena Vista, Florida, USA, 2027.

```bibtex
@article{Herzog2026BigEarthNetTXT,
  title={BigEarthNet.txt: A Large-Scale Multi-Sensor Image-Text Dataset and Benchmark for Earth Observation},
  author={Johann-Ludwig Herzog and Mathis Jürgen Adler and Leonard Hackel and Yan Shu and Angelos Zavras and Ioannis Papoutsis and Paolo Rota and Begüm Demir},
  journal={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2027},
}
```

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
