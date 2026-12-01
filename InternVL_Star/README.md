# InternVL\*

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

## Prerequisites

### Environment

To run first install `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then install the dependencies:

```bash
uv sync
```

We use python version 3.12.

If you want to use Wandb for logging, log in via CLI and set the project and paths in `conf/base_config.yaml` and `main.py` accordingly.

### Data

The code assumes you have `BENv2.lmdb` and `BigEarthNet.txt.parquet` files which are both obtainable according to the [huggingface](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt).
Further, if you want to use our pretrained checkpoints, you can download them from [huggingface](https://huggingface.co/BIFOLD-BigEarthNetv2-0/InternVL_Star).

Set paths to the lmdb and parquet in `main.py` accordingly.

## Training

Then you can start the training with:
```bash
uv run main.py
```

## Configuration

The base configuration is in `conf/base_config.yaml`.


### Arguments

- `--trainer.devices`: Number of GPUs to use for training. Default is 1.
- `--trainer.accelerator`: Accelerator to use for training. Default is "gpu".
- `--trainer.max_epochs`: Maximum number of epochs to train. Default is 1.
- `--trainer.inference_only`: Set to true to run inference only. Default is false.
- `--trainer.task`: Task to train/ evaluate (binary, bounding box, mcq, captioning)
- `--trainer.subtask`: Subtask for bounding box (point, reference)

- `--model.base_model_path`: Path of the base model. Default is "OpenGVLab/InternVL3-1B".
- `--model.learning_rate`: Learning rate for training. Default is 1e-4.
- `--model.checkpoint`: Path to checkpoint to load. `null` means checkpoint loads from the hub, otherwise path to local .ckpt or folder containing config.json and model.safetensors (e.g. downloaded from huggingface). Default is `null`.

- `--data.batch_size`: Batch size for training. Default is 8.
- `--data.num_workers`: Number of workers for data loading. Default is 31.
- `--data.output_json_path`: Path to save output JSON file of evaluation.

- `--logging.project`: Wandb project name. Default is "Geo-VLM".
- `--logging.checkpoint_dir`: Directory to save checkpoints. Default is "/scratch/htc/madler/experiments".
- `--logging.wandb_dir`: Directory to save wandb logs. Default is "/scratch/htc/madler/experiments${now:%Y-%m-%d}\_${now:%H-%M-%S}/wandb".

- `--hydra.run.dir`: Directory to save logs. Default is "/scratch/htc/madler/experiments${now:%Y-%m-%d}\_${now:%H-%M-%S}/logs".
- `--hydra.job.chdir`: Set to true to change the working directory to the hydra run directory. Default is false.

## Evaluation

To evaluate a pretrained model from a checkpoint set `inference_only: true` in the configuration file and run:

```bash
uv run main.py
```

In the main script checkpoint names are set based on the path. Either get these from huggingface (our pretrained checkpoints), or use your own.
It is important to note if you use multi-GPU training, the output JSON file might contain only 1/n of the results, where n is the number of GPUs used. To get the full results, you can either use a single GPU or merge the output JSON files from each GPU.

## License

```
MIT License

Copyright (c) 2026 Johann-Ludwig Herzog and Mathis Jürgen Adler

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
