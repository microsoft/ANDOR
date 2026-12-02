# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Official Jina Embeddings v4 retrieval model.

Ports the text path of Jina's remote code, which does not load under
Transformers 5, onto Transformers' native Qwen2.5-VL. No Hub code is executed.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import constants, snapshot_download
from peft import LoraConfig, PeftModel
from safetensors import safe_open
from sentence_transformers import SentenceTransformer
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer


BASE_MODEL = "jinaai/jina-embeddings-v4"
REVISION = "853c867b65b749f3c3c72a06868140d842e04f06"
ADAPTER_FILE = "retrieval_adapter.pt"


@dataclass
class JinaOutput:
    single_vec_emb: torch.Tensor
    multi_vec_emb: torch.Tensor


def model_path() -> Path:
    # huggingface_hub 1.x goes online for a pinned commit unless told not to.
    return Path(snapshot_download(
        BASE_MODEL, revision=REVISION, local_files_only=constants.HF_HUB_OFFLINE
    ))


class JinaV4(torch.nn.Module):
    def __init__(self, checkpoint: str):
        super().__init__()
        path = model_path()
        # The config lacks model_type, so Transformers suspects a Mistral regex.
        self.tokenizer = Qwen2Tokenizer.from_pretrained(path, fix_mistral_regex=False)
        model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            output_loading_info=True,
        )
        assert not info["missing_keys"] and not info["mismatched_keys"], info
        model.multi_vector_projector = torch.nn.Linear(
            model.config.text_config.hidden_size,
            model.config.multi_vector_projector_dim,
            dtype=torch.bfloat16,
        )
        index = json.loads((path / "model.safetensors.index.json").read_text())
        with safe_open(path / index["weight_map"]["multi_vector_projector.weight"], "pt") as f:
            model.multi_vector_projector.load_state_dict(
                {key: f.get_tensor(f"multi_vector_projector.{key}") for key in ("weight", "bias")}
            )
        self.encoder = PeftModel(
            model, LoraConfig.from_pretrained(path / "adapters"), adapter_name="retrieval"
        )

        if checkpoint == BASE_MODEL:
            with safe_open(path / "adapters/adapter_model.safetensors", "pt") as f:
                state = {key: f.get_tensor(key) for key in f.keys() if ".retrieval." in key}
        else:
            state = torch.load(
                Path(checkpoint) / ADAPTER_FILE, map_location="cpu", weights_only=True
            )
            # Checkpoints keep the remote code's parameter names.
            state = {
                key.replace(".default.retrieval.", ".retrieval."): value
                for key, value in state.items()
            }
        parameters = dict(self.encoder.named_parameters())
        assert state.keys() == {name for name in parameters if ".retrieval." in name}
        with torch.no_grad():
            for name, value in state.items():
                parameters[name].copy_(value)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def tokenize(self, texts: list[str], prefix: str, max_length: int, padding="longest"):
        return self.tokenizer(
            [f"{prefix}: {text}" for text in texts],
            padding=padding,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )

    def embed(self, input_ids, attention_mask) -> JinaOutput:
        # Text-only rotary positions, as in the remote code.
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        model = self.encoder.get_base_model()
        hidden = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids.unsqueeze(0).expand(3, -1, -1),
            use_cache=False,
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        single = torch.sum(hidden * mask, dim=1) / torch.sum(attention_mask, dim=1, keepdim=True)
        multi = F.normalize(model.multi_vector_projector(hidden), dim=-1) * mask
        return JinaOutput(F.normalize(single, dim=-1), multi)

    @torch.no_grad()
    def encode(self, texts, *, is_query, batch_size, max_length, multivector):
        prefix = "Query" if is_query else "Passage"
        embeddings = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenize(texts[start : start + batch_size], prefix, max_length)
            batch = batch.to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                output = self.embed(**batch)
            if multivector:
                masks = batch["attention_mask"].bool()
                embeddings.extend(row[mask] for row, mask in zip(output.multi_vec_emb, masks))
            else:
                embeddings.extend(output.single_vec_emb)
        return embeddings if multivector else torch.stack(embeddings)


def load_v4(checkpoint: str, device: str | None = None) -> JinaV4:
    model = JinaV4(checkpoint)
    if device is not None:
        model.to(device)
    return model


def load_model(checkpoint: str, device: str, multivector: bool, **kwargs):
    if multivector:
        return load_v4(checkpoint, device).eval()
    return SentenceTransformer(checkpoint, device=device, **kwargs).eval()


class JinaRetrievalModel(JinaV4):
    def __init__(
        self,
        checkpoint: str,
        loss_mode: str,
        query_length: int = 320,
        document_length: int = 256,
    ):
        super().__init__(checkpoint)
        self.query_length = query_length
        self.document_length = document_length

        for name, parameter in self.encoder.named_parameters():
            parameter.requires_grad = (
                ".retrieval." in name
                and not (
                    loss_mode == "single"
                    and "multi_vector_projector" in name
                )
            )

        self.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.encoder.enable_input_require_grads()
        self.encoder.config.use_cache = False

    def _encode(self, texts: list[str], prefix: str, max_length: int):
        batch = self.tokenize(texts, prefix, max_length, padding="max_length")
        batch = batch.to(self.device)
        return self.embed(**batch), batch["attention_mask"].bool()

    def forward(self, queries: list[str], documents: list[str]):
        query_output, query_mask = self._encode(
            queries, "Query", self.query_length
        )
        document_output, document_mask = self._encode(
            documents, "Passage", self.document_length
        )
        return query_output, document_output, query_mask, document_mask

    def save(self, output: str | Path) -> None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                name.replace(".retrieval.", ".default.retrieval."): parameter.detach().cpu()
                for name, parameter in self.encoder.named_parameters()
                if ".retrieval." in name
            },
            output / ADAPTER_FILE,
        )
        (output / "config.json").write_text(
            json.dumps({"base_model": BASE_MODEL, "task": "retrieval"}, indent=2)
            + "\n"
        )
