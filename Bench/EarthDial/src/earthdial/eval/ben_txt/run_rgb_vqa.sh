set -x

MASTER_PORT=${MASTER_PORT:-6391}
GPUS=${GPUS:-1}

torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --nproc_per_node=${GPUS} \
    --master_port=${MASTER_PORT} \
    src/earthdial/eval/ben_txt/rgb_vqa.py \
        --checkpoint /data/johann/ben_txt_bench_models/EarthDial_4B_RGB \
        --datasets BigEarthNet_RGB \
        --out-dir src/earthdial/eval/ben_txt/results/area_prompt_included \
        --dynamic \
        --ben-types "binary" \

# --out-dir ../eval/earthdial \