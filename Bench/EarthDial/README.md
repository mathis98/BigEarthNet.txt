# EarthDial BigEarthNet.txt Benchmarking
This repository benchmarks [EarthDial](https://github.com/hiyamdebary/EarthDial) on BigEarthNet.txt.

## Set up the Environment
```bash
cd EarthDial # Start at the root of the EarthDial repository
conda create -n earthdial python=3.9 -y
conda activate earthdial
pip install --upgrade pip # enable PEP 660 support
pip install -e .
# Make the inference scripts exectuable
chmod +x src/earthdial/eval/ben_txt/run_rgb_inference.sh
chmod +x src/earthdial/eval/ben_txt/run_ms_inference.sh
```

## Download the Model Weights
Download the model weights using the `huggingface_hub` Python package. Set the `local_dir` to your preferred path. Write your chosen path for the RGB and MS model weights to `--checkpoint` at `src/earthdial/eval/ben_txt/run_rgb_inference.sh` and `src/earthdial/eval/ben_txt/run_ms_inference.sh`, respectively.

```python
from huggingface_hub import snapshot_download
# Download the RGB model weights
snapshot_download(
    repo_id="akshaydudhane/EarthDial_4B_RGB",
    repo_type="model",
    local_dir="checkpoints/EarthDial_4B_RGB" # write the chosen path to --checkpoint at src/earthdial/eval/ben_txt/run_rgb_inference.sh
)

# Download the MS model weights
snapshot_download(
    repo_id="akshaydudhane/EarthDial_4B_MS",
    repo_type="model",
    local_dir="checkpoints/EarthDial_4B_MS" # write the chosen path to --checkpoint at src/earthdial/eval/ben_txt/run_ms_inference.sh
)
```

## Run the Benchmark
The following two scripts can be used to inference EarthDial for BigEarthNet.txt. The following arguments can be used to filter BigEarthNet.txt for specific types or categories and can be adapted in the scripts:
- `--ben-types`: Comma separated `types` (binary, mcq, captioning, bounding box) to filter the BigEarthNet.txt dataset for. Can be excluded for all types.
- `--ben-categories`: Comma separated `categories` (adjacency, area, count, presence, climate zone, country, relative pos, season, point, reference) to filter the BigEarthNet.txt dataset for. Can be excluded for all categories.

```bash
./src/earthdial/eval/ben_txt/run_rgb_inference.sh # To inference the RGB model with RGB imagery
./src/earthdial/eval/ben_txt/run_ms_inference.sh # To inference the MS model with S2 imagery
```
A result JSON file will be written to `src/earthdial/eval/ben_txt/results/` containing the question, generated answer, reference answer, and metadata for each sample.