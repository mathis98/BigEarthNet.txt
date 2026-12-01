import lightning as L
import torch
import wandb
from utils import get_rgb_image


class GenerationCallback(L.Callback):
    def __init__(self, sample_batch, every_n_steps=1000):
        super().__init__()
        self.sample_batch = sample_batch
        self.every_n_steps = every_n_steps
        self.table = wandb.Table(
            columns=[
                "Epoch",
                "Step",
                "Patch ID",
                "Image",
                "Instruction",
                "Reference",
                "Generated",
            ],
            log_mode="MUTABLE",
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        global_step = trainer.global_step
        if global_step % self.every_n_steps == 0:
            self.generate_and_log(pl_module, trainer, batch)

    @torch.no_grad()
    def generate_and_log(self, pl_module, trainer, batch):
        was_training = pl_module.training
        pl_module.eval()
        try:
            with torch.cuda.amp.autocast(enabled=False):
                device = pl_module.device

                # Move tensors to device
                pixel_values = batch["rgb_img"].to(device)
                s1_features = batch["s1_img"].to(device)
                s2_features = batch["s2_img"].to(device)
                input_ids = batch["input_ids"].to(device)
                instructions = batch["instruction"].to(
                    device
                )  # shape [B] or [B, seq_len]
                instruction_mask = batch["instruction_mask"].to(device)
                labels = batch["labels"].to(device)
                patch_ids = batch["patch_id"]

                generations = pl_module.generate(
                    pixel_values,
                    s1_features,
                    s2_features,
                    instructions,
                    instruction_mask,
                    labels,
                    patch_id=patch_ids,
                )

                for i in range(len(patch_ids)):
                    instr_tokens = input_ids[i]
                    actual_instr = pl_module.tokenizer.decode(
                        instr_tokens[instr_tokens != -100], skip_special_tokens=True
                    )
                    cleaned_instr = "".join([t for t in actual_instr])

                    instruction_input = cleaned_instr.splitlines()[2]
                    reference_output = cleaned_instr.splitlines()[4]

                    gen_output = (
                        generations[i]
                        if isinstance(generations, list)
                        else str(generations)
                    )

                    reference_image = get_rgb_image(s2_features[i])

                    self.table.add_data(
                        int(pl_module.current_epoch),
                        int(trainer.global_step),
                        str(patch_ids[i]),
                        reference_image,
                        str(instruction_input),
                        str(reference_output),
                        str(gen_output),
                    )

                    print(
                        f"{i}: Instruction: {str(instruction_input)} --> {str(gen_output)}, [[{str(reference_output)}]]"
                    )

                trainer.logger.experiment.log({"Gen Table": self.table})

        finally:
            if was_training:
                pl_module.train()
