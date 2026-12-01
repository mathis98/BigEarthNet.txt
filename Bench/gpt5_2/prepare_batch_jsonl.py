import argparse
import json
import sys
from typing import Any, Dict, Iterable, List, Optional

from pathlib import Path
import duckdb
from tqdm import tqdm
import yaml

# Load the lmdb path and BigEarthNet.txt.parquet path from the config
with open('../config.yaml', 'r') as f:
    config = yaml.safe_load(f)

BEN_TXT_PATH = Path(config['paths']['metadata_path'])


def batch(patch_ids, batch_size=1000):
    l = len(patch_ids)
    for ndx in range(0, l, batch_size):
        yield patch_ids[ndx:min(ndx + batch_size, l)]

def main(types=None, categories=None, temperature=0.0, max_tokens=256) -> int:
    con = duckdb.connect(':memory:')
    if (types is not None) and (categories is not None):
        con.execute(f"CREATE TABLE ben_txt AS SELECT patch_id, ID, input, type, category FROM read_parquet('{BEN_TXT_PATH}') WHERE type IN {types} AND category IN {categories} AND split='bench';")
    elif types is not None:
        con.execute(f"CREATE TABLE ben_txt AS SELECT patch_id, ID, input, type, category FROM read_parquet('{BEN_TXT_PATH}') WHERE type IN {types} AND split='bench';")
    elif categories is not None:
        con.execute(f"CREATE TABLE ben_txt AS SELECT patch_id, ID, input, type, category FROM read_parquet('{BEN_TXT_PATH}') WHERE category IN {categories} AND split='bench';")
    else:
        con.execute(f"CREATE TABLE ben_txt AS SELECT patch_id, ID, input, type, category FROM read_parquet('{BEN_TXT_PATH}') WHERE split='bench';")


    data = con.execute("""
        SELECT
            patch_id, ID, input, type, category FROM ben_txt
        ORDER BY patch_id
        ;""").fetchall()
    
    batch_size = 1000
    n_written = 0


    output_dir = Path('batches')
    output_dir.mkdir(exist_ok=True)

    file_prefix = 'ben_txt'
    if types is not None:
        file_prefix = file_prefix + "_" + "_".join(types)
    if categories is not None:
        file_prefix = file_prefix + "_" + "_".join(categories)
        
    for b in tqdm(batch(data, batch_size), desc="Batches"):        
        output_file = output_dir / (file_prefix + "_" + str(n_written // batch_size) + ".jsonl")
        with open(output_file, 'w', encoding='utf-8') as f:
            for row in tqdm(b, desc="Batch samples", leave=False):
                patch_id, id, input, type, category = row

                if type == 'binary':
                    if category == 'area':
                        input = "The whole image area is 1440000 square meters. " + input
                    input = input + " Answer with a single word: \"yes\" or \"no\"."
                if type == 'mcq':
                    if category == 'area':
                        input = "The whole image area is 1440000 square meters. " + input
                    input = input + ". Answer using either a), b), c), or d)."
                if type == 'captioning':
                    input = "The whole image area is 1440000 square meters. " + input

                    input = input  + " Answer in form of a descriptive, unformatted caption."
                if type == 'bounding box':
                    if category == 'point':
                        input = input.replace("<point>", "").replace("</point>", "")
                    else:
                        input = input.replace("<ref>", "").replace("</ref>", "")
                    input = input + " Answer by only providing the bounding box in the format of: [x_min, y_min, x_max, y_max] where (x_min, y_min) is the top-left corner and (x_max, y_max) is the bottom-right corner and all values are between 0 and 1. The origin of the image is at the top-left corner."

                url = f"https://tubcloud.tu-berlin.de/s/p876zCiXEdkoWsF/download?path=%2F&files={patch_id}.jpg"

                message = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": input
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"{url}"
                                }

                            }

                        ]
                    },
                ]

                body: Dict[str, Any] = {
                    "model": "gpt-5.2-2025-12-11",
                    "messages": message,
                    "temperature": temperature,
                    "top_p": 0.01, # At the time of performing the experiments, top_p was allowed to be 0.0, at the time of publishing this code, it is not anymore, therefore we set 0.01
                    "max_completion_tokens": max_tokens,
                }

                req = {
                    "custom_id": f"{id}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": body,
                }

                f.write(json.dumps(req, ensure_ascii=False) + "\n")
                n_written += 1

    con.close()
    print(f"Wrote {n_written} requests to {output_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate OpenAI Batch JSONL from a DuckDB table.")
    
    p.add_argument("--ben-types", type=str, default=None, help='Comma separated BEN types to include from the BigEarthNet.txt dataset')
    p.add_argument("--ben-categories", type=str, default=None, help='Comma separated BEN categories to include from the BigEarthNet.txt dataset') 
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature, default is 0.0.")
    p.add_argument("--max-tokens", type=int, default=256, help="max_tokens for chat/completions.")
    
    args = p.parse_args()

    raise SystemExit(
        main(
            types=args.ben_types.split(',') if args.ben_types is not None else None,
            categories=args.ben_categories.split(',') if args.ben_categories is not None else None,
            temperature=args.temperature,
            max_tokens=args.max_tokens
        )
    )
