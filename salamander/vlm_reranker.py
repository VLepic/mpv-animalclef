"""Score two salamander images with Qwen and cache its frozen visual tokens."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures,
)

MODEL = "Qwen/Qwen3-VL-Reranker-2B"
REVISION = "4bd860ac4f15ad1897a214615cccc700f8f71818"
IMAGE_SIDE = 352
LORA_RANK = 8
LORA_ALPHA = 16
LORA_LAYERS = 4
LORA_PROJECTIONS = ("q_proj", "v_proj")
SYSTEM = "Decide whether the Document matches the Query. Answer only yes or no."
INSTRUCTION = (
    "The two photos show fire salamanders. Compare the arrangement and shape of "
    "the yellow markings on their heads and bodies. Are they the same individual?"
)


def read_crop(path):
    with Image.open(path) as source:
        return ImageOps.pad(
            source.convert("RGB"),
            (IMAGE_SIDE, IMAGE_SIDE),
            Image.Resampling.BICUBIC,
        )


class SalamanderReranker:
    def __init__(self, model_path, paths):
        self.paths = paths
        self.device = torch.device("cuda:0")
        self.features = {}
        self.processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True
        )
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": self.device},
                use_safetensors=True,
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
        )
        tokens = json.loads((Path(model_path) / "1_LogitScore/config.json").read_text())
        weight = self.model.lm_head.weight
        with torch.no_grad():
            self.score_weight = (
                weight[tokens["true_token_id"]] - weight[tokens["false_token_id"]]
            )[None, :]
        self.prompt = self.processor.apply_chat_template(
            [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<Instruct>: " + INSTRUCTION},
                        {"type": "text", "text": "\n<Query>:"},
                        {"type": "image", "image": "query"},
                        {"type": "text", "text": "\n<Document>:"},
                        {"type": "image", "image": "document"},
                    ],
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.input_ids = None
        self.position_ids = None
        self.adapter = None

    def prepare_prompt(self, grid, image_tokens):
        tokenizer = self.processor.tokenizer
        placeholder = self.model.config.image_token_id
        template = tokenizer(self.prompt, add_special_tokens=False)["input_ids"]
        if template.count(placeholder) != 2:
            raise ValueError("The reranker requires exactly two image placeholders")
        ids = [
            token
            for piece in template
            for token in ([piece] * image_tokens if piece == placeholder else [piece])
        ]
        ids = torch.tensor([ids], dtype=torch.long)
        types = ids.eq(placeholder).int()
        positions, _ = self.model.model.get_rope_index(
            input_ids=ids,
            mm_token_type_ids=types,
            image_grid_thw=grid.repeat(2, 1),
        )
        self.input_ids = ids.to(self.device)
        self.position_ids = positions.to(self.device)

    @torch.no_grad()
    def encode(self, indexes, batch_size=8):
        pending = sorted(set(indexes) - self.features.keys())
        started = time.monotonic()
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            images = [read_crop(self.paths[index]) for index in batch]
            inputs = self.processor.image_processor(
                images=images, do_resize=False, return_tensors="pt"
            )
            grid = inputs["image_grid_thw"]
            if not torch.equal(grid, grid[0].expand_as(grid)):
                raise ValueError(
                    "The frozen image cache requires one fixed visual token grid"
                )
            result = self.model.get_image_features(
                inputs["pixel_values"].to(self.device),
                image_grid_thw=grid.to(self.device),
                return_dict=True,
            )
            for index, pooled, *stack in zip(
                batch, result.pooler_output, *result.deepstack_features, strict=True
            ):
                self.features[index] = (pooled, *stack)
            if self.input_ids is None:
                self.prepare_prompt(grid[:1], result.pooler_output[0].shape[0])
        if pending:
            print(
                f"Cached {len(pending)} images in {time.monotonic() - started:.1f}s",
                flush=True,
            )

    def logits(self, pairs):
        stacked = list(
            zip(*(self.features[index] for index in pairs.ravel()), strict=True)
        )
        cache = BaseModelOutputWithDeepstackFeatures(
            pooler_output=stacked[0],
            deepstack_features=stacked[1:],
        )
        hidden = self.model.model(
            input_ids=self.input_ids.expand(len(pairs), -1),
            position_ids=self.position_ids.expand(-1, len(pairs), -1),
            mm_encoder_outputs={"image": cache},
            use_cache=False,
        ).last_hidden_state[:, -1]
        return F.linear(hidden, self.score_weight).squeeze(-1).float()

    @torch.no_grad()
    def verify_native(self, pairs):
        """Replay the full processor and uncached model for the same pair."""
        self.encode(pairs.ravel())
        images = [read_crop(self.paths[index]) for index in pairs.ravel()]
        inputs = self.processor(
            text=[self.prompt],
            images=images,
            do_resize=False,
            return_tensors="pt",
        ).to(self.device)
        if not torch.equal(inputs["input_ids"], self.input_ids):
            raise ValueError("Cached prompt differs from native Qwen processing")
        native = self.model.model(**inputs, use_cache=False).last_hidden_state[:, -1]
        reference = F.linear(native, self.score_weight).squeeze(-1).float()
        cached = self.logits(pairs)
        error = (reference - cached).abs().max().item()
        if error > 0.125:
            raise ValueError(
                f"Cached logits differ from full Qwen inference by {error}"
            )
        return {
            "native_logit": reference.item(),
            "cached_logit": cached.item(),
            "absolute_difference": error,
        }

    def enable_lora(self):
        from peft import LoraConfig, get_peft_model

        blocks = len(self.model.model.language_model.layers)
        target_layers = "|".join(map(str, range(blocks - LORA_LAYERS, blocks)))
        projections = "|".join(map(re.escape, LORA_PROJECTIONS))
        self.adapter = get_peft_model(
            self.model,
            LoraConfig(
                r=LORA_RANK,
                lora_alpha=LORA_ALPHA,
                lora_dropout=0.0,
                bias="none",
                target_modules=rf"model\.language_model\.layers\.({target_layers})\.self_attn\.({projections})",
                task_type="CAUSAL_LM",
            ),
        )
        parameters = [
            (name, value)
            for name, value in self.adapter.named_parameters()
            if value.requires_grad
        ]
        if len(parameters) != 2 * LORA_LAYERS * len(LORA_PROJECTIONS):
            raise ValueError(
                "LoRA did not enable exactly the selected decoder projections"
            )
        return parameters

    @torch.no_grad()
    def score(self, pairs, batch_size, label):
        self.encode(pairs.ravel())
        started = time.monotonic()
        parts = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            parts.append(self.logits(batch).cpu().numpy())
            done = start + len(batch)
            if done % (batch_size * 48) == 0 or done == len(pairs):
                print(
                    f"{label} {done}/{len(pairs)} · {done / max(time.monotonic() - started, 1e-6):.1f} pairs/s",
                    flush=True,
                )
        result = np.concatenate(parts)
        if not np.isfinite(result).all():
            raise ValueError("Qwen returned non-finite scores")
        return result
