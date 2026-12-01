from pathlib import Path
from typing import Callable
from typing import Dict
from typing import Iterable
from typing import Optional
from typing import Union

import lmdb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.transforms import v2
from safetensors.numpy import load as safetensor_load
from torch.utils.data import Dataset, DataLoader

from utils import input_to_instruction, load_image

try:
    import lightning.pytorch as pl
except ImportError:
    import pytorch_lightning as pl

_s1_bandnames = ["VV", "VH"]
_s2_bandnames = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12",
]
_predefined_bandcombinations = {
    "RGB": ["B04", "B03", "B02"],
    "S2-10m20m": ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
    "S1S2-10m20m": [
        "VV",
        "VH",
        "B02",
        "B03",
        "B04",
        "B05",
        "B06",
        "B07",
        "B08",
        "B8A",
        "B11",
        "B12",
    ],
    "all": _s1_bandnames + _s2_bandnames,
}

BANDS = {
    # S1
    2: ["VV", "VH"],
    # RGB
    3: ["B04", "B03", "B02"],
    # BGR IR
    4: ["B02", "B03", "B04", "B08"],
    # 10m alphabetical + 20m alphabetical
    10: ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
    # 10m alphabetical + 20m alphabetical + S1
    12: [
        "VH",
        "VV",
        "B02",
        "B03",
        "B04",
        "B05",
        "B06",
        "B07",
        "B08",
        "B8A",
        "B11",
        "B12",
    ],
    # all bands
    14: [
        "B01",
        "B02",
        "B03",
        "B04",
        "B05",
        "B06",
        "B07",
        "B08",
        "B8A",
        "B09",
        "B11",
        "B12",
        "VH",
        "VV",
    ],
}

"""
This file contains band statistics for BigEarthNet v2 (including S1 stats from v1) after 
interpolating the images to 120x120 with nearest neighbor.
The statistics are calculated based on the images of the official train split.
"""

means = {
    "B01": 361.0767822265625,
    "B02": 438.3720703125,
    "B03": 614.0556640625,
    "B04": 588.4096069335938,
    "B05": 942.8433227539062,
    "B06": 1769.931640625,
    "B07": 2049.551513671875,
    "B08": 2193.2919921875,
    "B09": 2241.455322265625,
    "B11": 1568.226806640625,
    "B12": 997.7324829101562,
    "B8A": 2235.556640625,
    "VH": -19.352558135986328,
    "VV": -12.643863677978516,
}
stds = {
    "B01": 575.0687255859375,
    "B02": 607.02685546875,
    "B03": 603.2968139648438,
    "B04": 684.56884765625,
    "B05": 738.4326782226562,
    "B06": 1100.4560546875,
    "B07": 1275.805419921875,
    "B08": 1369.3717041015625,
    "B09": 1316.393310546875,
    "B11": 1070.1612548828125,
    "B12": 813.5276489257812,
    "B8A": 1356.5440673828125,
    "VH": 5.590505599975586,
    "VV": 5.133493900299072,
}


def default_train_transform(img_size, mean, std):
    return None
    return transforms.Compose(
        [
            transforms.Resize(img_size, antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.Normalize(mean, std),
        ]
    )


def default_transform(img_size, mean, std):
    return None
    return transforms.Compose(
        [
            transforms.Resize(img_size, antialias=True),
            transforms.Normalize(mean, std),
        ]
    )


def normalize_transform(img_size, mean, std):
    return transforms.Compose(
        [
            v2.Resize(img_size, antialias=True),
            v2.Normalize(mean, std),
        ]
    )


def collate_mixed(batch):
    IDs = []
    patch_ids = []
    images = []
    latlons = []
    input_ids = []
    attention_masks = []
    labels = []
    instructions = []
    instruction_masks = []
    types = []
    categories = []
    difficulties = []
    countries = []
    seasons = []
    climate_zones = []

    for item in batch:
        IDs.append(item["ID"])
        patch_ids.append(item["patch_id"])
        images.append(item["image_input"])
        latlons.append(item["latlon"])
        input_ids.append(item["input_ids"])
        attention_masks.append(item["attention_mask"])
        labels.append(item["labels"])
        instructions.append(item["instruction"])
        instruction_masks.append(item["instruction_mask"])
        types.append(item["type"])
        categories.append(item["category"])
        difficulties.append(item["difficulty"])
        countries.append(item["country"])
        seasons.append(item["season"])
        climate_zones.append(item["climate_zone"])

    # stack the images into a tensor batch
    images = torch.stack(images, dim=0)

    return {
        "ID": IDs,
        "patch_id": patch_ids,
        "image_input": images,
        "latlon": latlons,
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels,
        "instruction": instructions,
        "instruction_mask": instruction_masks,
        "type": types,
        "category": categories,
        "difficulty": difficulties,
        "country": countries,
        "season": seasons,
        "climate_zone": climate_zones,
    }


class BENImageReader:
    def __init__(
        self,
        image_lmdb_file: Union[str, Path],
        metadata_file: Union[str, Path],
        bands: Iterable[str],
        img_size: int = 120,
        upsample_mode: str = "nearest",
        info_fn: Optional[Callable] = lambda x: x,
    ):
        self.img_size = img_size
        self.upsample_mode = upsample_mode
        self.image_lmdb_file = image_lmdb_file
        self.bands = bands
        self.env = None

        info_fn(f"Using bandorder {self.bands}")
        self.uses_s1 = any([x in _s1_bandnames for x in self.bands])
        self.uses_s2 = any([x in _s2_bandnames for x in self.bands])

        metadata = pd.read_parquet(metadata_file)
        self.mapping = {p: s for p, s in zip(metadata["patch_id"], metadata["s1_name"])}
        info_fn("S1-S2 mapping created")

    def stack_and_interpolate(
        self,
        data: Dict[str, np.ndarray],
    ) -> np.array:
        def _interpolate(img_data):
            if not img_data.shape[-2:] == (self.img_size, self.img_size):
                return F.interpolate(
                    torch.Tensor(np.float32(img_data)).unsqueeze(0).unsqueeze(0),
                    (self.img_size, self.img_size),
                    mode=self.upsample_mode,
                    align_corners=True
                    if self.upsample_mode in ["bilinear", "bicubic"]
                    else None,
                ).squeeze()
            else:
                return torch.Tensor(np.float32(img_data))

        return torch.stack([_interpolate(data[x]) for x in self.bands])

    def open_env(self):
        if self.env is None:
            print("Opening LMDB environment ...")
            self.env = lmdb.open(
                str(self.image_lmdb_file),
                readonly=True,
                lock=False,
                meminit=False,
                readahead=True,
                map_size=8 * 1024**3,  # 8GB blocked for caching
                max_spare_txns=16,  # expected number of concurrent transactions (e.g. threads/workers)
            )

    def __getitem__(self, key: str):
        # open lmdb file if not opened yet
        self.open_env()
        img_data_dict: dict = {}
        if self.uses_s2:
            assert self.env is not None, "Environment not opened yet"
            # read image data for S2v2
            with self.env.begin(write=False, buffers=True) as txn:
                byte_data = txn.get(key.encode())
            img_data_dict.update(safetensor_load(bytes(byte_data)))

        if self.uses_s1:
            # read image data for S1
            assert self.mapping is not None, (
                "S1 bands are used, but no mapping is provided"
            )
            s1_key = self.mapping[key]
            assert self.env is not None, "Environment not opened yet"
            with self.env.begin(write=False, buffers=True) as txn:
                byte_data = txn.get(s1_key.encode())
            img_data_dict.update(safetensor_load(bytes(byte_data)))

        img_data_dict = {k: v for k, v in img_data_dict.items() if k in self.bands}

        img_data = self.stack_and_interpolate(img_data_dict)
        return img_data


class BENTxTDataset(Dataset):
    _expected_columns = {
        "s1_name",
        "output",
        "longitude",
        "country",
        "climate_zone",
        "type",
        "difficulty",
        "input",
        "split",
        "latitude",
        "ID",
        "patch_id",
        "category",
        "season",
    }

    def __init__(
        self,
        lmdb_file: Union[str, Path],
        metadata_file: Union[str, Path],
        bands: Iterable[str],
        img_size: int = 120,
        upsample_mode: str = "nearest",
        types: Optional[Iterable[str]] = None,
        categories: Optional[Iterable[str]] = None,
        difficulties: Optional[Iterable[str]] = None,
        countries: Optional[Iterable[str]] = None,
        seasons: Optional[Iterable[str]] = None,
        climate_zones: Optional[Iterable[str]] = None,
        transform: Optional[Callable] = None,
        normalize_transform: Optional[Callable] = None,
        splits: Optional[Iterable[str]] = None,
        point_token: Optional[str] = None,
        ref_token: Optional[str] = None,
        info_fn: Callable = lambda x: x,
    ):
        super().__init__()
        self.image_reader = BENImageReader(
            lmdb_file, metadata_file, bands, img_size, upsample_mode, info_fn=info_fn
        )

        self.text_data = pd.read_parquet(metadata_file)
        # check the format of the text file
        assert self._expected_columns.issubset(set(self.text_data.columns)), (
            f"The text data at {metadata_file} does not contain the expected columns"
        )
        info_fn(f"Loaded text data with {len(self.text_data)} entries")
        if types is not None:
            self.text_data = self.text_data[self.text_data["type"].isin(types)]
        if categories is not None:
            self.text_data = self.text_data[self.text_data["category"].isin(categories)]
        if difficulties is not None:
            self.text_data = self.text_data[
                self.text_data["difficulty"].isin(difficulties)
            ]
        if countries is not None:
            self.text_data = self.text_data[self.text_data["country"].isin(countries)]
        if seasons is not None:
            self.text_data = self.text_data[self.text_data["season"].isin(seasons)]
        if climate_zones is not None:
            self.text_data = self.text_data[
                self.text_data["climate_zone"].isin(climate_zones)
            ]
        self.text_data = self.text_data.reset_index(drop=True)
        info_fn(f"After filtering, text data contains {len(self.text_data)} entries")

        if splits is not None:
            self.text_data = self.text_data[
                self.text_data["split"].isin(splits)
            ].reset_index(drop=True)
            info_fn(f"Split {splits} text data contains {len(self.text_data)} entries")

        self.transform = transform
        self.normalize_transform = normalize_transform
        self.point_token = ["", ""] if point_token is None else point_token
        assert len(self.point_token) == 2, "Point tokens must have length 2."
        self.ref_token = ["", ""] if ref_token is None else ref_token
        assert len(self.ref_token) == 2, "Reference tokens must have length 2."

    def __len__(self):
        return len(self.text_data)

    def __getitem__(self, idx):
        sample = self.text_data.iloc[idx]

        img_id = sample.patch_id
        img_data = self.image_reader[img_id]
        channel_order = BANDS[12]
        rgb_img = img_data[
            [channel_order.index(b) for b in channel_order if b in BANDS[3]],
            :,
            :,
        ]

        scale = rgb_img.quantile(0.99)
        scale = 2000
        rgb_img = (rgb_img / scale) * 255
        rgb_img = torch.clamp(rgb_img, 0, 255)
        rgb_img = rgb_img.to(torch.uint8)

        img_data = self.normalize_transform(img_data)

        s1_img = img_data[
            [channel_order.index(b) for b in channel_order if b in _s1_bandnames],
            :,
            :,
        ]

        s2_img = img_data[
            [channel_order.index(b) for b in channel_order if b in _s2_bandnames],
            :,
            :,
        ]

        rgb_img = load_image(rgb_img).squeeze()

        text_in = sample.input.replace("<ref>", self.ref_token[0]).replace(
            "</ref>", self.ref_token[1]
        )
        text_in = text_in.replace("<point>", self.point_token[0]).replace(
            "</point>", self.point_token[1]
        )

        img_context_len = 706

        input_ids, attention_mask, labels, instruction, instruction_mask = (
            input_to_instruction(text_in, sample["output"], num_tokens=img_context_len)
        )

        if sample.type in {"binary", "mcq", "captioning", "bounding box"}:
            pass
        elif sample.type in {"segmentation"}:
            pass
        else:
            raise NotImplementedError(f"{sample.type} is not supported")

        return {
            "ID": sample.ID,
            "patch_id": sample.patch_id,
            "rgb_img": rgb_img,
            "s1_img": s1_img,
            "s2_img": s2_img,
            "latitude": sample.latitude,
            "longitude": sample.longitude,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "instruction": instruction,
            "instruction_mask": instruction_mask,
            "type": sample.type,
            "category": sample.category,
            "difficulty": sample.difficulty,
            "country": sample.country,
            "season": sample.season,
            "climate_zone": sample.climate_zone,
        }


class BENTxTDataModule(pl.LightningDataModule):
    train_ds = None
    val_ds = None
    test_ds = None
    bench_ds = None

    def __init__(
        self,
        image_lmdb_file: Union[str, Path],
        metadata_file: Union[str, Path],
        bands: Optional[Union[Iterable[str], str]] = None,
        img_size: int = 120,
        upsample_mode: str = "nearest",
        types: Optional[Iterable[str]] = None,
        categories: Optional[Iterable[str]] = None,
        difficulties: Optional[Iterable[str]] = None,
        countries: Optional[Iterable[str]] = None,
        seasons: Optional[Iterable[str]] = None,
        climate_zones: Optional[Iterable[str]] = None,
        num_workers_dataloader: Optional[int] = 4,
        batch_size: Optional[int] = 16,
        image_transforms_train: Optional[Callable] = None,
        image_transforms_eval: Optional[Callable] = None,
        point_token: Iterable[str] = None,
        ref_token: Iterable[str] = None,
        info_fn: Optional[Callable] = lambda x: x,
    ):
        super().__init__()
        self.num_workers_dataloader = num_workers_dataloader
        self.batch_size = batch_size
        self.pin_memory = torch.cuda.is_available()

        if isinstance(bands, str):
            assert bands in _predefined_bandcombinations, (
                f"{bands} not in predefined options: {_predefined_bandcombinations.keys()}"
            )
            self.bands = _predefined_bandcombinations[bands]
        elif isinstance(bands, Iterable):
            self.bands = list(bands)
        elif bands is None:
            self.bands = _predefined_bandcombinations["all"]
        else:
            raise NotImplementedError(f"{bands} is not supported")

        self.ds_kwargs = {
            "lmdb_file": image_lmdb_file,
            "metadata_file": metadata_file,
            "bands": self.bands,
            "img_size": img_size,
            "upsample_mode": upsample_mode,
            "types": types,
            "categories": categories,
            "difficulties": difficulties,
            # "countries": countries,
            "seasons": seasons,
            "climate_zones": climate_zones,
            "point_token": point_token,
            "ref_token": ref_token,
            "info_fn": info_fn,
        }

        # set mean and std based on bands selected
        self.mean = [means[b] for b in self.bands]
        self.std = [stds[b] for b in self.bands]

        self.train_transforms = (
            image_transforms_train
            if image_transforms_train is not None
            else default_train_transform(img_size, mean=self.mean, std=self.std)
        )
        self.eval_transforms = (
            image_transforms_eval
            if image_transforms_eval is not None
            else default_transform(img_size, mean=self.mean, std=self.std)
        )
        ben_mean, ben_std = band_combi_to_mean_std(12)
        self.normalize_transform = normalize_transform(
            img_size=(120, 120),
            mean=ben_mean,
            std=ben_std,
        )

        self.train_transforms = None
        self.eval_transforms = None

    def setup(self, stage: Optional[str] = None) -> None:
        if stage == "fit" or stage is None:
            self.train_ds = BENTxTDataset(
                **self.ds_kwargs,
                splits=["train", "validation"],
                transform=self.train_transforms,
                normalize_transform=self.normalize_transform,
            )
            self.val_ds = BENTxTDataset(
                **self.ds_kwargs,
                splits=["validation"],
                transform=self.eval_transforms,
                normalize_transform=self.normalize_transform,
            )
        if stage == "test" or stage is None:
            self.test_ds = BENTxTDataset(
                **self.ds_kwargs,
                splits=["bench"],
                transform=self.eval_transforms,
                normalize_transform=self.normalize_transform,
            )
        if stage == "bench" or stage is None:
            self.bench_ds = BENTxTDataset(
                **self.ds_kwargs,
                splits=["bench"],
                transform=self.eval_transforms,
                normalize_transform=self.normalize_transform,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers_dataloader,
            shuffle=True,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers_dataloader,
            shuffle=False,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers_dataloader,
            shuffle=False,
            pin_memory=self.pin_memory,
        )

    def bench_dataloader(self):
        return DataLoader(
            self.bench_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers_dataloader,
            shuffle=False,
            pin_memory=self.pin_memory,
        )


def resolve_band_combi(bands: Union[Iterable, str, int]) -> list:
    if isinstance(bands, str):
        if bands in BANDS[14]:
            bands = [bands]
        else:
            assert bands in BANDS.keys(), (
                "Band combination unknown, please use a list of strings or one of "
                f"{BANDS.keys()}"
            )
            bands = BANDS[bands]
    elif isinstance(bands, int):
        assert bands in BANDS.keys(), (
            "Band combination unknown, please use a list of strings or one of "
            f"{BANDS.keys()}"
        )
        bands = BANDS[bands]
    elif isinstance(bands, Iterable):
        for band in bands:
            assert band in BANDS[14], f"Band '{band}' unknown"
    else:
        raise ValueError(f"Unknown type of bands: {type(bands)}")
    assert isinstance(bands, list), "Bands should be a list"
    return bands


def band_combi_to_mean_std(bands: Iterable[str], interpolation: str = "120_nearest"):
    if interpolation not in means.keys():
        print(f"Interpolation {interpolation} unknown, using '120_nearest' instead.")
        interpolation = "120_nearest"
    bands = resolve_band_combi(bands)
    ben_channel_mean = np.array([means[band] for band in bands])
    ben_channel_std = np.array([stds[band] for band in bands])
    return ben_channel_mean, ben_channel_std


if __name__ == "__main__":
    ds = BENTxTDataset(
        lmdb_file="/data_read_only/BigEarthNet/BigEarthNet-V2/BENv2.lmdb",
        metadata_file="./fake_sampledata.parquet",
        bands=("B04", "B03", "B02"),
    )
    for b in ds:
        print(f"Input Image: {b['image_input'].shape}")
        print(f"Input Text: {b['text_input']}")
        if isinstance(b["reference_output"], torch.Tensor):
            print(f"Reference Output: {b['reference_output'].shape}")
        else:
            print(f"Reference Output: {b['reference_output']}")
        print()
