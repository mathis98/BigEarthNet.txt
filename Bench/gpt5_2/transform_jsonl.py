import json
import argparse
import os
import duckdb
from tqdm import tqdm
import re
import ast
from pathlib import Path
import yaml

# Load the lmdb path and BigEarthNet.txt.parquet path from the config
with open('../config.yaml', 'r') as f:
    config = yaml.safe_load(f)
BEN_TXT_PATH = Path(config['paths']['metadata_path'])

def transform_gt_bbox(s: str):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]

def main(args):
    con = duckdb.connect(':memory:')
    con.execute(f"CREATE TABLE ben_txt AS SELECT * FROM read_parquet('{BEN_TXT_PATH}') WHERE split = 'bench';")

    responses = []
    for filename in os.listdir(args.input_dir):
        if filename.endswith(".jsonl"):
            with open(os.path.join(args.input_dir, filename), "r", encoding="utf-8") as f_in:
                for line in f_in:
                    try:
                        responses.append(json.loads(line))
                    except json.JSONDecodeError:
                        print(f"Failed to parse after {len(responses)} entries: {line}")

    results = []
    for resp in tqdm(responses):
        resp_id = resp["custom_id"]

        sample = con.execute(f"SELECT patch_id, type, category, country, season, climate_zone, input, output FROM ben_txt WHERE ID = '{resp_id}';").fetchall()

        patch_id, type, category, country, season, climate_zone, input, gt_answer = sample[0]

        model_answer = resp["response"]["body"]["choices"][0]["message"]["content"].strip()

        if type == 'binary':
            if category == 'area':
                input = "The whole image area is 1440000 square meters. " + input

            prompt_addition = " Answer with a single word: \"yes\" or \"no\"."
            predicted_answer = model_answer
        if type == 'mcq':
            if category == 'area':
                input = "The whole image area is 1440000 square meters. " + input

            prompt_addition = ". Answer using either a), b), c), or d)."
            predicted_answer = model_answer
        if type == 'captioning':
            input = "The whole image area is 1440000 square meters. " + input

            prompt_addition = ""
            predicted_answer = model_answer.encode('ascii', 'ignore').decode()
        if type == 'bounding box':
            if category == 'point':
                input = input.replace("<point>", "").replace("</point>", "")
            else:
                input = input.replace("<ref>", "").replace("</ref>", "")
            
            prompt_addition = " Answer by only providing the bounding box in the format of: [x_min, y_min, x_max, y_max] where (x_min, y_min) is the top-left corner and (x_max, y_max) is the bottom-right corner and all values are between 0 and 1. The origin of the image is at the top-left corner."
            
            
            try:
                # Convert string representation of list to actual list
                predicted_answer = ast.literal_eval(model_answer)
            except:
                # Answer may contain more than just the bounding box
                m = re.search(r"\[\[[^\]]+\]\]", model_answer)
                if m:
                    predicted_answer = ast.literal_eval(m.group(0))[0]
            
            gt_answer = transform_gt_bbox(gt_answer)

        input = input + prompt_addition

        entry = {
            "ID": resp_id,
            "patch_id": patch_id,
            "type": type,
            "category": category,
            "country": country,
            "season": season,
            "climate_zone": climate_zone,
            "question": input,
            "response": model_answer,
            "predicted_answer": predicted_answer,
            "gt_answer": gt_answer
        }
        results.append(entry)
    
    con.close()

    output = {
        "model": responses[0]["response"]["body"]["model"],
        "results": results,
    }
    
    with open(args.output_file, "w", encoding="utf-8") as f_out:
        json.dump(output, f_out, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Transform OpenAI batch reply to our evaluation format.")
    p.add_argument("--input-dir", default='replies/', help="Input path to the directory containing OpenAI batch replies in JSONL format.")
    p.add_argument("--output-file", default='gpt5_2_results.json', help="Output path for the transformed JSON file.")

    args = p.parse_args()
    
    main(args)