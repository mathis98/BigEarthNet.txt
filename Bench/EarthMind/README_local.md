## Set up the environment
```bash
conda create -n earthmind python=3.10
conda activate earthmind
# pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121 # Install with CUDA 12.1
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
# pip install mmcv==2.2.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.3/index.html
pip install mmcv==2.2.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.4/index.html
pip install -r requirements.txt
# If we use HF model we need to install flash-attn, otherwise error
# ImportError: This modeling file requires the following packages that were not found in your environment: flash_attn. Run `pip install flash_attn`
# This was not possible with torch2.3.1 and cuda12.1, because there was no pre-build wheel (https://wheels.astral.sh/) for this configuration -> torch 2.4
pip install flash-attn==2.8.3.post1+cu.12.1.torch.2.4 --extra-index-url https://wheels.astral.sh/simple/cu121/
```