import argparse
import itertools
import os
import random
from functools import partial
import sys
sys.path.append('./src')
import torch
from earthdial.model.internvl_chat import InternVLChatModel
from earthdial.train.dataset import build_transform, dynamic_preprocess
from tqdm import tqdm
from transformers import AutoTokenizer
import json
import numpy as np
import warnings
import cv2

# from ben_txt_datamodule import BENImageReader, _predefined_bandcombinations, _s2_bandnames
from pathlib import Path
import pandas as pd
import torchvision.transforms.functional as F
import re
import ast
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from ben_txt_datamodule import BENImageReader, _predefined_bandcombinations, _s2_bandnames

warnings.filterwarnings("once")

# Load the LMDB path and BigEarthNet.txt.parquet path from the config file
with open('../config.yaml', 'r') as f:
    config = yaml.safe_load(f)
LMDB_PATH = Path(config['paths']['lmdb_path'])
BEN_TXT_PATH = Path(config['paths']['metadata_path'])

ds_collections = {
    'BigEarthNet_txt_RGB': {
        'shard_path': LMDB_PATH,
        'max_new_tokens': 1024,
        'normalization': 'imagenet',
        'pooling': None
    },
    'BigEarthNet_txt_S2': {
        'shard_path': LMDB_PATH,
        'max_new_tokens': 1024,
        'bands':12,
        'normalization':'s2_l2a', # This was used by the EarthDial authors for their BigEarthNet evaluation -> use it also for BigEarthNet.txt
        'pooling': 'average'
    },
}

def _s2_l2a_to_rgb(image):
    image = (image / 2000) * 255
    image = torch.clamp(image, 0, 255)
    image = image.to(torch.uint8)
    return image

def collate_fn(batches, tokenizer):
    pixel_values = torch.cat([_['pixel_values'] for _ in batches], dim=0)
    questions = [_['question'] for _ in batches]
    annotations = [_['annotation'] for _ in batches]
    sample_metadata = [_['sample_metadata'] for _ in batches]

    return pixel_values, questions, annotations, sample_metadata

# Transform the point format from 0-1 to 0-100, which is the format EarthDial uses
point_re = re.compile(r"<point>\(\s*([01](?:\.\d+)?)\s*,\s*([01](?:\.\d+)?)\s*\)\s*</point>")
def transform_point(text: str):
    m = point_re.search(text)

    x = float(m.group(1))
    y = float(m.group(2))

    x_100 = round(x * 100)
    y_100 = round(y * 100)
    return text[:m.start()] + f"<point>({x_100},{y_100})</point>" + text[m.end():]

def transform_gt_bbox(s: str):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


class ClassificationDataset(torch.utils.data.Dataset):
    _expected_columns = {'s1_name', 'output', 'longitude', 'country', 'climate_zone', 'type', 'input', 'split', 'latitude', 'ID', 'patch_id', 'category', 'season'}
    def __init__(self, model, ds_name, shard_path,
                metadata_file = BEN_TXT_PATH,
                input_size=224, dynamic_image_size=False,
                use_thumbnail=False, max_num=6, normalize_type="imagenet", pooling='average', ben_config=None):
        
        self.ben_config = ben_config
        if ds_name == "BigEarthNet_txt_RGB":
            self.image_reader = BENImageReader(shard_path, metadata_file, bands=_predefined_bandcombinations["RGB"], img_size=input_size, upsample_mode="nearest", info_fn=lambda x: x)
        else:
            self.image_reader = BENImageReader(shard_path, metadata_file, bands=_s2_bandnames, img_size=input_size, upsample_mode="nearest", info_fn=lambda x: x)
        
        self.text_data = pd.read_parquet(metadata_file)

        # check the format of the text file
        assert self._expected_columns.issubset(set(self.text_data.columns)), f"The text data at {metadata_file} does not contain the expected columns"

        if self.ben_config["types"] is not None:
            self.text_data = self.text_data[self.text_data["type"].isin(self.ben_config["types"])]
        if self.ben_config["categories"] is not None:
            self.text_data = self.text_data[self.text_data["category"].isin(self.ben_config["categories"])]
        if self.ben_config["countries"] is not None:
            self.text_data = self.text_data[self.text_data["country"].isin(self.ben_config["countries"])]
        if self.ben_config["seasons"] is not None:
            self.text_data = self.text_data[self.text_data["season"].isin(self.ben_config["seasons"])]
        if self.ben_config["climate_zones"] is not None:
            self.text_data = self.text_data[self.text_data["climate_zone"].isin(self.ben_config["climate_zones"])]
        self.text_data = self.text_data.reset_index(drop=True)

        if self.ben_config["splits"] is not None:
            self.text_data = self.text_data[self.text_data["split"].isin(self.ben_config["splits"])].reset_index(drop=True)
        
        print(f"Loaded BEN dataset with {len(self.text_data)} samples after applying filters: {self.ben_config}")
        
        self.point_token = ["", ""] if self.ben_config["point_token"] is None else self.ben_config["point_token"]
        assert len(self.point_token) == 2, "Point tokens must have length 2."
        self.ref_token = ["", ""] if self.ben_config["ref_token"] is None else self.ben_config["ref_token"]
        assert len(self.ref_token) == 2, "Reference tokens must have length 2."

        if self.ben_config["preprocess_ben"] is not None:
            if self.ben_config["preprocess_ben"] == "rgb":
                self.preprocess_ben = _s2_l2a_to_rgb
            else:
                self.preprocess_ben = None
        else:
            self.preprocess_ben = None

        self.ds_name = ds_name
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.max_num = max_num

        self.model=model        
        self.transform = build_transform(is_train=False, input_size=input_size, normalize_type=normalize_type)
        self.pooling = pooling

    def __len__(self):
        return len(self.text_data)

    def convert_ms_bands(self, band_images):
        band_images = np.array(band_images, dtype=np.float32)

        if band_images.ndim < 3 or band_images.size == 0:
            raise ValueError("Invalid input: Bands must have at least 3 dimensions and be non-empty.")

        resized_bands = [
            cv2.resize(band, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
            if band.shape[:2] != (self.input_size, self.input_size) else band
            for band in band_images
        ]

        return torch.tensor(np.stack(resized_bands, axis=0), dtype=torch.float32)

    def __getitem__(self, idx):
        sample = self.text_data.iloc[idx]
        img_id = sample.patch_id
        image = self.image_reader[img_id]
        
        if self.preprocess_ben is not None:
            image = self.preprocess_ben(image)
            # Needed for dynamic_preprocess for RGB images
            if self.ds_name == "BigEarthNet_txt_RGB":
                image = F.to_pil_image(image)

        if sample.type in {'binary', 'mcq', 'captioning', 'bounding box'}:
            output = sample.output
        else:
            raise NotImplementedError(f"{sample.type} is not supported")
        
        text_in = sample.input

        # Prepend the area information for area questions and captioning
        if sample.category == 'area' or sample.type == 'captioning':
            text_in = 'The whole image area is 1440000 square meters. ' + text_in

        # EarthDial tags to signal the band combinations
        if self.ds_name == "BigEarthNet_txt_RGB":
            question = "[s2_rgb_10] <image> \n " + text_in
        else:
            question = "[s2_ms_10] <image> \n " + text_in

        prompt_addition = None

        if sample.type == "binary":
            if self.ds_name == "BigEarthNet_txt_S2":
                prompt_addition = " Answer the question using a single word."
            else:
                prompt_addition = ' Answer with a single word: "yes" or "no".'
        elif sample.type ==  "mcq":
            if self.ds_name == "BigEarthNet_txt_S2":
                prompt_addition = '. Answer with exactly one of A, B, C, or D.'
        # Prepend the EarthDial captioning tag
        elif sample.type ==  "captioning":
            question = " [caption] " + question
        # Prepend the EarthDial referring expression tag
        elif sample.type == "bounding box":
            question = " [refer] " + question
            if sample.category == "point":
                question = transform_point(question)

        if prompt_addition is not None:
            question = question + prompt_addition
        
        question = question.replace("<ref>", self.ref_token[0]).replace("</ref>", self.ref_token[1])
        question = question.replace("<point>", self.point_token[0]).replace("</point>", self.point_token[1])
        
        annotation = output

        if self.ds_name == "BigEarthNet_txt_RGB":
            images = (dynamic_preprocess(image, image_size=self.input_size,
                                        use_thumbnail=self.use_thumbnail,
                                        max_num=self.max_num)
                    if self.dynamic_image_size else [image])
            pixel_values = torch.stack([self.transform(img) for img in images])
        else:
            # LMDB data is already a tensor with dtype float32
            pixel_values = image.unsqueeze(0)
            pixel_values = self.transform(pixel_values).unsqueeze(0)
            pixel_values = self.model.sequential_vit_features(pixel_values, self.pooling)

        return {
            'question': question,
            'pixel_values': pixel_values,
            'annotation': annotation,
            'sample_metadata': {
                "ID": str(sample.ID),
                "patch_id": sample.patch_id,
                "type": sample.type,
                "category": sample.category,
                "country": sample.country,
                "season": sample.season,
                "climate_zone": sample.climate_zone
            }
        }


class InferenceSampler(torch.utils.data.sampler.Sampler):

    def __init__(self, size):
        self._size = int(size)
        assert size > 0
        self._rank = torch.distributed.get_rank()
        self._world_size = torch.distributed.get_world_size()
        self._local_indices = self._get_local_indices(size, self._world_size, self._rank)

    @staticmethod
    def _get_local_indices(total_size, world_size, rank):
        shard_size = total_size // world_size
        left = total_size % world_size
        shard_sizes = [shard_size + int(r < left) for r in range(world_size)]

        begin = sum(shard_sizes[:rank])
        end = min(sum(shard_sizes[:rank + 1]), total_size)
        return range(begin, end)

    def __iter__(self):
        yield from self._local_indices

    def __len__(self):
        return len(self._local_indices)


def evaluate_chat_model(model, ben_config):
    random.seed(args.seed)

    for ds_name in args.datasets:

        dataset = ClassificationDataset(
            model=model,
            ds_name=ds_name,
            shard_path=ds_collections[ds_name]['shard_path'],
            input_size=image_size,
            dynamic_image_size=args.dynamic,
            use_thumbnail=use_thumbnail,
            max_num=args.max_num,
            normalize_type=ds_collections[ds_name]['normalization'],
            pooling=ds_collections[ds_name]['pooling'],
            ben_config=ben_config
        )
        print("Finished loading dataset:", ds_name, "with", len(dataset), "samples.")
        
        dataloader = torch.utils.data.DataLoader(
            dataset=dataset,
            sampler=InferenceSampler(len(dataset)),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=partial(collate_fn, tokenizer=tokenizer),
        )

        outputs = []

        for pixel_values, questions, annotations, sample_metadata in tqdm(dataloader):
            pixel_values = pixel_values.to(torch.bfloat16).cuda()
            generation_config = dict(
                num_beams=args.num_beams,
                max_new_tokens=ds_collections[ds_name]['max_new_tokens'],
                min_new_tokens=1,
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
            )
            pred = model.chat(
                tokenizer=tokenizer,
                pixel_values=pixel_values,
                question=questions[0],
                generation_config=generation_config,
                verbose=False
            )
            answers = [pred]

            for question, answer, annotation, sample_metadata in zip(questions, answers, annotations, sample_metadata):
                output = sample_metadata
                output["question"] = question.strip('\"')
                output["response"] = answer
                output["predicted_answer"] = answer
                output["gt_answer"] = annotation.strip('\"')
                
                # Post-processing of answers for bounding box questions
                # Try to convert the textual bounding box into a list of coordinates + angle
                predicted_answer = answer
                if sample_metadata['type'] == "bounding box":
                    try:
                        # Convert string representation of list to actual list
                        predicted_answer = ast.literal_eval(answer)[0]
                    except:
                        # Answer may contain more than just the bounding box
                        # Find the bounding box pattern of EarthDial, i.e., [[x1, y1, x2, y2, angle]]
                        m = re.search(r"\[\[[^\]]+\]\]", answer)
                        if m:
                            predicted_answer = ast.literal_eval(m.group(0))[0]
                    try:
                        x1, y1, x2, y2, angle = map(int, predicted_answer)
                        output["predicted_answer"] = [x1/100, y1/100, x2/100, y2/100, angle]
                        output["gt_answer"] = transform_gt_bbox(annotation)
                    except:
                        pass
                
                outputs.append(output)


        torch.distributed.barrier()

        world_size = torch.distributed.get_world_size()
        merged_outputs = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(merged_outputs, json.dumps(outputs))

        merged_outputs = [json.loads(_) for _ in merged_outputs]
        merged_outputs = [_ for _ in itertools.chain.from_iterable(merged_outputs)]

        if torch.distributed.get_rank() == 0:
            checkpoint_name = args.checkpoint.split('/')[-1]
            results_file = "_results.json"
            if ben_config["categories"] is not None:
                results_file = "_" + "_".join(ben_config["categories"]) + results_file
            if ben_config["types"] is not None:
                results_file = "_".join(ben_config["types"]) + results_file

            results_file = os.path.join(args.out_dir, results_file)
            
            output_data = {
                "model": checkpoint_name,
                "binary": {
                    "total": 'tbd',
                    "correct": 'tbd',
                    "accuracy": 'tbd',
                    "precision": 'tbd',
                    "recall": 'tbd',
                    "f1": 'tbd',
                    "confusion_matrix": {
                        "tp": 'tbd',
                        "fp": 'tbd',
                        "fn": 'tbd',
                        "tn": 'tbd'
                    }
                },
                "mcq": {
                    "total": 'tbd',
                    "correct": 'tbd',
                    "accuracy": 'tbd'
                },
                "results": merged_outputs
            }
            
            with open(results_file, 'w', encoding='utf-8') as outfile:
                json.dump(output_data, outfile, indent=2, ensure_ascii=False)
            print('Results saved to {}'.format(results_file))

        torch.distributed.barrier()



if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/EarthDial_4B_RGB')
    parser.add_argument('--datasets', type=str, default='BigEarthNet_txt_RGB')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--num-beams', type=int, default=5)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dynamic', action='store_true')
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--max-num', type=int, default=6)
    parser.add_argument('--load-in-8bit', action='store_true')
    parser.add_argument('--load-in-4bit', action='store_true')
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--ben-types', type=str, default=None, help='Comma separated BEN types to include from the BigEarthNet.txt dataset')
    parser.add_argument('--ben-categories', type=str, default=None, help='Comma separated BEN categories to include from the BigEarthNet.txt dataset')
    args = parser.parse_args()

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    args.datasets = args.datasets.split(',')
    print('datasets:', args.datasets)
    assert args.batch_size == 1, 'Only batch size 1 is supported'

    torch.distributed.init_process_group(
        backend='nccl',
        world_size=int(os.getenv('WORLD_SIZE', '1')),
        rank=int(os.getenv('RANK', '0')),
    )

    torch.cuda.set_device(int(os.getenv('LOCAL_RANK', 0)))
    
    if args.auto:
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    kwargs = {'device_map': 'auto'} if args.auto else {}
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True, use_fast=False)
    model = InternVLChatModel.from_pretrained(
        args.checkpoint, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16,
        load_in_8bit=args.load_in_8bit, load_in_4bit=args.load_in_4bit, **kwargs).eval()
    if not args.load_in_8bit and not args.load_in_4bit and not args.auto:
        model = model.cuda()
    image_size = model.config.force_image_size or model.config.vision_config.image_size
    use_thumbnail = model.config.use_thumbnail

    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    if total_params > 20 or args.dynamic:
        args.num_beams = 1
        print(f'[test] total_params: {total_params}B, use num_beams: {args.num_beams}')
    else:
        print(f'[test] total_params: {total_params}B')
    print(f'[test] image_size: {image_size}')
    print(f'[test] template: {model.config.template}')
    print(f'[test] dynamic_image_size: {args.dynamic}')
    print(f'[test] use_thumbnail: {use_thumbnail}')

    ben_config = {
        "types": args.ben_types.split(',') if args.ben_types is not None else None,
        "categories":args.ben_categories.split(',') if args.ben_categories is not None else None,
        "countries": None,
        "seasons": None,
        "climate_zones": None,
        "splits": ["bench"],
        "point_token": ["<point>", "</point>"],
        "ref_token": ["<ref>", "</ref>"],
        "preprocess_ben": "rgb" if args.datasets[0] == "BigEarthNet_txt_RGB" else "MS"
    }

    evaluate_chat_model(model, ben_config=ben_config)
    torch.distributed.destroy_process_group()