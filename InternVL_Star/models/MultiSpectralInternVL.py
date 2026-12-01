from typing import Optional
import lightning as L
import torch
import json
import torch.nn as nn
import torch.nn.functional as F
from utils import (
    LinearWarmupCosineAnnealingLR,
    get_rgb_image,
    safe_div,
    to_json_safe,
    parse_groundtruth,
)
from torch.nn import CrossEntropyLoss
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast
from models.ViT import ViT
from peft import get_peft_model, LoraConfig, TaskType
import wandb

IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"


class MultiSpectralInternVL(L.LightningModule):
    def __init__(
        self,
        base_model_path="OpenGVLab/InternVL3-1B",
        s1_model_path="BIFOLD-BigEarthNetv2-0/vit_base_patch8_224-s1-v0.2.0",
        s2_model_path="BIFOLD-BigEarthNetv2-0/vit_base_patch8_224-s2-v0.2.0",
        learning_rate=1e-5,
        output_json_path="ours_results_cap.json",
    ):
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.base_model_path = base_model_path

        self.output_json_path = output_json_path

        internvl_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            dtype=torch.float,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        internvl_model._tied_weights_keys = []

        # LoRA configuration
        lora_config = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=[
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.down_proj",
                "mlp.up_proj",
            ],
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

        self.internvl_model = get_peft_model(internvl_model, lora_config)

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(
            IMG_CONTEXT_TOKEN
        )

        s1_vit = ViT.from_pretrained(s1_model_path)
        s2_vit = ViT.from_pretrained(s2_model_path)

        self.s1_encoder = nn.Sequential(
            *list(s1_vit.model.vision_encoder.children())[:-2]
        )
        self.s2_encoder = nn.Sequential(
            *list(s2_vit.model.vision_encoder.children())[:-2]
        )

        self.rgb_dim = self.internvl_model.config.vision_config.hidden_size

        self.s1_s2_dim = 768

        self.s1_projection = nn.Linear(
            self.s1_s2_dim, self.internvl_model.mlp1[3].out_features
        )
        self.s2_projection = nn.Linear(
            self.s1_s2_dim, self.internvl_model.mlp1[3].out_features
        )

        # Freeze S1 ViT
        for param in self.s1_encoder:
            param.requires_grad = False

            for layer in self.s1_encoder.children():
                for param in layer.parameters():
                    param.requires_grad = False

        # Freeze S2 ViT
        for param in self.s2_encoder:
            param.requires_grad = False

            for layer in self.s2_encoder.children():
                for param in layer.parameters():
                    param.requires_grad = False

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.num_devices = self.trainer.num_devices
            self.batch_size = self.trainer.datamodule.train_dataloader().batch_size

            train_dl = self.trainer.datamodule.train_dataloader()
            self.train_len = len(train_dl.dataset)

            self.effective_len = self.train_len / (self.batch_size * self.num_devices)

    def _shuffle(
        self,
        pixel_values: torch.FloatTensor,
    ):
        padding = 256 - pixel_values.shape[1]
        raw = F.pad(pixel_values, (0, 0, 0, padding))

        shuffle = raw[:, 1:, :]
        h = w = int(raw.shape[1] ** 0.5)
        shuffle = raw.reshape(raw.shape[0], h, w, -1)
        shuffle = self.internvl_model.pixel_shuffle(shuffle, scale_factor=0.5)
        shuffle = shuffle.reshape(shuffle.shape[0], -1, shuffle.shape[-1])

        return shuffle

    def extract_multimodal_features(
        self,
        pixel_values: torch.FloatTensor = None,
        s1_images: torch.FloatTensor = None,
        s2_images: torch.FloatTensor = None,
        patch_id=None,
    ):
        # ------------------
        # PATCH EMBEDDINGS:
        # ------------------

        # RGB (using InternVL patch embedder)
        rgb_embedded = self.internvl_model.vision_model.embeddings(pixel_values)

        # S1 and S2 (using respective ViT patch embedders)
        s1_embedded = self.s1_encoder[0](s1_images)
        s2_embedded = self.s2_encoder[0](s2_images)

        # ------------------
        # Encoding
        # ------------------

        # RGB (using InternVL encoder)
        encoded_features = self.internvl_model.vision_model.encoder(rgb_embedded)
        encoded_features = encoded_features.last_hidden_state

        encoded_features = encoded_features[:, 1:, :]
        h = w = int(encoded_features.shape[1] ** 0.5)
        encoded_features = encoded_features.reshape(encoded_features.shape[0], h, w, -1)
        shuffled = self.internvl_model.pixel_shuffle(encoded_features, scale_factor=0.5)
        shuffled = shuffled.reshape(shuffled.shape[0], -1, shuffled.shape[-1])
        rgb_features = self.internvl_model.mlp1(shuffled)

        s1_raw = self.s1_encoder[1:](s1_embedded)
        s1_features = self.s1_projection(s1_raw)

        s2_raw = self.s2_encoder[1:](s2_embedded)
        s2_features = self.s2_projection(s2_raw)

        fused_features = torch.cat([rgb_features, s1_features, s2_features], dim=1)

        # return fused_features
        return fused_features

    def _get_input_embeds(
        self,
        pixel_values,
        s1_features,
        s2_features,
        input_ids,
        attention_mask,
        labels,
        patch_id=None,
    ):
        # ------------------
        # EMBEDDINGS
        # ------------------

        # Get input embeddings for text
        input_embeds = self.internvl_model.language_model.get_input_embeddings()(
            input_ids
        )

        input_embeds = input_embeds.squeeze(1)

        # Get fused embeddings for images (RGB + S1 + S2)
        vit_embeds = self.extract_multimodal_features(
            pixel_values,
            s1_features,
            s2_features,
            patch_id=patch_id,
        )

        # Replace image tokens in input embeddings with fused embeddings

        # Replace image tokens in input embeddings with fused embeddings
        B, N, C = input_embeds.shape
        input_embeds = input_embeds.reshape(B * N, C)
        input_ids = input_ids.reshape(B * N)
        selected = input_ids == self.img_context_token_id

        assert selected.sum() != 0, "Image token not found in input_ids"
        assert vit_embeds.reshape(-1, C).shape[0] == selected.sum(), (
            "Mismatch between image tokens and extracted embeddings"
        )

        input_embeds = input_embeds.clone()
        input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(
            -1, C
        )

        input_embeds = input_embeds.reshape(B, N, C)

        return input_embeds

    def forward(
        self,
        pixel_values: torch.FloatTensor,
        s1_features: torch.FloatTensor,
        s2_features: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        patch_id=None,
    ) -> CausalLMOutputWithPast:
        input_embeds = self._get_input_embeds(
            pixel_values,
            s1_features,
            s2_features,
            input_ids,
            attention_mask,
            labels,
            patch_id=patch_id,
        )

        # ------------------
        # LANGUAGE MODEL FORWARD
        # ------------------

        outputs = self.internvl_model.language_model(
            inputs_embeds=input_embeds, attention_mask=attention_mask
        )

        # ------------------
        # LOSS COMPUTATION
        # ------------------

        # Get logits
        logits = outputs.logits

        # Compute loss by shifting logits and labels
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss_fct = CrossEntropyLoss()
        shift_logits = shift_logits.view(
            -1, self.internvl_model.language_model.config.vocab_size
        )
        shift_labels = shift_labels.view(-1)

        shift_labels = shift_labels.to(shift_logits.device)
        loss = loss_fct(shift_logits, shift_labels)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )

    def shared_step(self, batch, stage: str, drop=False) -> torch.Tensor:
        outputs = self(
            pixel_values=batch["rgb_img"],
            s1_features=batch["s1_img"],
            s2_features=batch["s2_img"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            patch_id=batch["patch_id"],
        )

        loss = outputs.loss
        self.log(
            f"{stage}_loss",
            loss,
            prog_bar=True,
            logger=True,
            on_epoch=True,
            sync_dist=True,
        )

        return loss

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        if batch_idx == 0:
            print(f"[Rank {self.global_rank}] First training batch")
        return self.shared_step(batch, "train")

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        return self.shared_step(batch, "val")

    def on_test_start(self):
        self.test_table = wandb.Table(
            columns=["Patch ID", "Image", "Instruction", "Reference", "Generated"],
            log_mode="MUTABLE",
        )

        self.results = []
        # Binary
        self.bin_tp = self.bin_fp = self.bin_fn = self.bin_tn = 0
        self.correct = self.total = 0

        self.correct_no = self.correct_yes = 0
        self.total_no = self.total_yes = 0

        # MCQ
        self.mcq_correct = self.mcq_total = 0

    @torch.no_grad()
    def test_step(self, batch, batch_idx) -> torch.Tensor:
        # return self.shared_step(batch, "test")
        pixel_values = batch["rgb_img"]
        s1_features = batch["s1_img"]
        s2_features = batch["s2_img"]
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        instructions = batch["instruction"]
        instruction_mask = batch["instruction_mask"]
        patch_ids = batch["patch_id"]
        ID = batch["ID"]
        typ = batch["type"]
        category = batch["category"]
        difficulty = batch["difficulty"]
        country = batch["country"]
        season = batch["season"]
        climate_zone = batch["climate_zone"]
        latitude = batch["latitude"]
        longitude = batch["longitude"]

        generations = self.generate(
            pixel_values,
            s1_features,
            s2_features,
            instructions,
            instruction_mask,
            labels,
        )

        for i in range(len(patch_ids)):
            instr_tokens = input_ids[i]
            actual_instr = self.tokenizer.decode(
                instr_tokens[instr_tokens != -100], skip_special_tokens=True
            )
            cleaned_instr = "".join([t for t in actual_instr])

            instruction_input = cleaned_instr.splitlines()[2]
            reference_output = cleaned_instr.splitlines()[4]

            gen_output = (
                generations[i] if isinstance(generations, list) else str(generations)
            )

            reference_image = get_rgb_image(s2_features[i])

            print(f"Patch ID: {patch_ids[i]}:")
            print(f"Instruction: {instruction_input}")
            print(f"Reference Output: {reference_output}")
            print(f"Generated Output: {gen_output}\n")

            is_correct = False
            predicted_answer = "-"

            if typ[i] == "mcq":
                self.mcq_total += 1
                gt = reference_output
                if gen_output:
                    pred = gen_output[0].lower()
                else:
                    pred = ""
                predicted_answer = pred

                if pred == gt:
                    self.mcq_correct += 1
                    is_correct = True

            elif typ[i] == "binary":
                self.total += 1
                gt = reference_output.lower()
                if gt == "no":
                    self.total_no += 1
                else:
                    self.total_yes += 1

                if gen_output.lower().startswith("yes"):
                    pred = "yes"
                elif gen_output.lower().startswith("no"):
                    pred = "no"
                elif "yes" in gen_output.lower():
                    pred = "yes"
                elif "no" in gen_output.lower():
                    pred = "no"
                else:
                    pred = "-"

                predicted_answer = pred

                if pred == gt:
                    self.correct += 1
                    if gt == "yes":
                        self.correct_yes += 1
                    else:
                        self.correct_no += 1
                    is_correct = True

                if gt == "yes" and pred == "yes":
                    self.bin_tp += 1
                elif gt == "yes" and pred == "no":
                    self.bin_fn += 1
                elif gt == "no" and pred == "yes":
                    self.bin_fp += 1
                elif gt == "no" and pred == "no":
                    self.bin_tn += 1

            elif typ[i] == "bounding box":
                predicted_answer = parse_groundtruth(gen_output.strip())
                reference_output = parse_groundtruth(reference_output)

            else:
                predicted_answer = gen_output

            self.accuracy = safe_div(self.correct, self.total)
            self.mcq_accuracy = safe_div(self.mcq_correct, self.mcq_total)

            self.test_table.add_data(
                str(patch_ids[i]),
                reference_image,
                str(instruction_input),
                str(reference_output),
                str(gen_output),
            )

            self.results.append(
                {
                    "ID": to_json_safe(ID[i]),
                    "patch_id": to_json_safe(patch_ids[i]),
                    "type": to_json_safe(typ[i]),
                    "category": to_json_safe(category[i]),
                    "difficulty": to_json_safe(difficulty[i]),
                    "country": to_json_safe(country[i]),
                    "season": to_json_safe(season[i]),
                    "climate_zone": to_json_safe(climate_zone[i]),
                    "latitude": to_json_safe(latitude[i]),
                    "longitude": to_json_safe(longitude[i]),
                    "question": instruction_input,
                    "response": to_json_safe(gen_output).strip(),
                    "predicted_answer": predicted_answer,
                    "gt_answer": reference_output,
                    "counted_as_correct": is_correct,
                }
            )

        self.logger.experiment.log({"Test Generation Table": self.test_table})

    def on_test_end(self):
        self.logger.experiment.log({"Test Table": self.test_table})
        self.bin_precision = safe_div(self.bin_tp, self.bin_tp + self.bin_fp)
        self.bin_recall = safe_div(self.bin_tp, self.bin_tp + self.bin_fn)
        self.bin_f1 = safe_div(
            2 * self.bin_precision * self.bin_recall,
            self.bin_precision + self.bin_recall,
        )

        print(f"Precision: {self.bin_precision}")
        print(f"Recall: {self.bin_recall}")
        print(f"F1: {self.bin_f1}")

        output_data = {
            "model": "Ours, 1B",
            "binary": {
                "total": self.total,
                "correct": self.correct,
                "accuracy": safe_div(self.correct, self.total),
                "precision": self.bin_precision,
                "recall": self.bin_recall,
                "f1": self.bin_f1,
                "confusion_matrix": {
                    "tp": self.bin_tp,
                    "fp": self.bin_fp,
                    "fn": self.bin_fn,
                    "tn": self.bin_tn,
                },
            },
            "mcq": {
                "total": self.mcq_total,
                "correct": self.mcq_correct,
                "accuracy": safe_div(self.mcq_correct, self.mcq_total),
            },
            "results": self.results,
        }

        print(output_data)

        with open(self.output_json_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

    def configure_optimizers(self):
        trainable_params = filter(lambda p: p.requires_grad, self.parameters())

        optimizer = torch.optim.AdamW(trainable_params, lr=self.learning_rate)

        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer,
            max_epochs=int(self.effective_len),
            warmup_epochs=int(self.effective_len * 0.01),
            warmup_start_lr=1e-6,
            eta_min=1e-6,
        )

        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    def generate(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        s1_features: Optional[torch.FloatTensor] = None,
        s2_features: Optional[torch.FloatTensor] = None,
        input_ids: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        labels=None,
        patch_id=None,
    ):
        input_embeds = self._get_input_embeds(
            pixel_values,
            s1_features,
            s2_features,
            input_ids,
            attention_mask,
            labels=None,
            patch_id=patch_id,
        )

        # ---- GENERATE ----
        generation_output = self.internvl_model.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            max_new_tokens=2048,
            min_new_tokens=1,
            do_sample=False,
            # temperature=0.7,
            # top_p=0.9,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # Decode output + return
        result = self.tokenizer.batch_decode(
            generation_output, skip_special_tokens=True
        )

        return result
