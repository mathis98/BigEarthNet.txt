from models.MultiSpectralInternVL import MultiSpectralInternVL as Model
from models.GenerationCallback import GenerationCallback
from models.hub import load_from_hub
from data.ben_txt_datamodule import BENTxTDataModule
import lightning as L
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf
import hydra
import os
import torch

torch.set_float32_matmul_precision("high")
# Fine-tuned models from the paper (one subfolder per task in the Hub repo).
# Used in inference mode when model.checkpoint is null.
HUB_REPO = "hacktron3/InternVL_Star"
HUB_MODELS = {
    "binary": f"{HUB_REPO}/VQA",
    "mcq": f"{HUB_REPO}/MCQ",
    "captioning": f"{HUB_REPO}/CAP",
    "bounding box/point": f"{HUB_REPO}/BB_POINT",
    "bounding box/reference": f"{HUB_REPO}/BB_REF",
}


def build_model(cfg: DictConfig):
    """Returns (model, ckpt_path) for trainer.test / trainer.fit."""
    if not cfg.trainer.inference_only:
        # Training: start from the public base weights.
        return Model(
            base_model_path=cfg.model.base_model_path,
            learning_rate=cfg.model.learning_rate,
            output_json_path=cfg.data.output_json_path,
        ), None

    checkpoint = cfg.model.checkpoint
    if checkpoint is None:
        task = cfg.trainer.task
        if task == "bounding box":
            task = f"{task}/{cfg.trainer.subtask}"
        checkpoint = HUB_MODELS[task]

    if str(checkpoint).endswith(".ckpt"):
        # Your own Lightning checkpoint from training with this script.
        model = Model(
            base_model_path=cfg.model.base_model_path,
            output_json_path=cfg.data.output_json_path,
        )
        return model, checkpoint

    # Hub repo ID (or a local folder exported with export_checkpoints.py).
    print(f"Loading fine-tuned weights from {checkpoint}")
    return load_from_hub(checkpoint, output_json_path=cfg.data.output_json_path), None


@hydra.main(version_base=None, config_path="conf", config_name="base_config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    data_module = BENTxTDataModule(
        image_lmdb_file=cfg.data.image_lmdb_file,
        metadata_file=cfg.data.metadata_file,
        bands="S1S2-10m20m",
        categories=[cfg.trainer.subtask]
        if cfg.trainer.task == "bounding box"
        else None,
        types=[cfg.trainer.task],
        ref_token=["<ref>", "</ref>"],
        batch_size=cfg.data.batch_size,
    )

    data_module.setup()

    model, ckpt_path = build_model(cfg)

    wandb_logger = WandbLogger(
        project=cfg.logging.project,
        save_dir=cfg.logging.wandb_dir,
    )

    print(f"Saving wandb stuff to: {cfg.logging.wandb_dir}")

    wandb_logger.experiment.config.update(OmegaConf.to_container(cfg, resolve=True))

    if cfg.trainer.inference_only:
        trainer = L.Trainer(
            devices=1,
            accelerator=cfg.trainer.accelerator,
            logger=wandb_logger,
        )
        trainer.test(model, data_module, ckpt_path=ckpt_path)
        return

    checkpoint_dir = os.path.join(
        cfg.logging.checkpoint_dir, wandb_logger.experiment.name, "checkpoints"
    )
    print(f"Saving checkpoints to: {checkpoint_dir}")

    early_stopping_callback = EarlyStopping(
        monitor="val_loss",
        patience=3,
        mode="min",
    )

    best_ckpt = ModelCheckpoint(
        monitor="val_loss",
        dirpath=checkpoint_dir,
        filename="best",
        save_top_k=1,
        mode="min",
    )

    # Periodic checkpoint every 10000 steps
    periodic_ckpt = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="step-{step}",
        every_n_train_steps=10000,
        save_top_k=-1,  # keep all
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")

    sample_batch = next(iter(data_module.val_dataloader()))
    gen_callback = GenerationCallback(sample_batch, every_n_steps=1000)

    strategy = (
        "auto" if int(cfg.trainer.devices) == 1 else "ddp_find_unused_parameters_true"
    )

    trainer = L.Trainer(
        devices=cfg.trainer.devices,
        strategy=strategy,
        accelerator=cfg.trainer.accelerator,
        max_epochs=cfg.trainer.max_epochs,
        callbacks=[
            early_stopping_callback,
            best_ckpt,
            periodic_ckpt,
            lr_monitor,
            gen_callback,
        ],
        logger=wandb_logger,
        log_every_n_steps=1,
        num_nodes=1,
    )

    trainer.fit(model, data_module)
    trainer.test(model, data_module, ckpt_path="best")


if __name__ == "__main__":
    main()
