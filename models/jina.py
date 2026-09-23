"""Official Jina Embeddings v4 retrieval model."""

import json
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel


BASE_MODEL = "jinaai/jina-embeddings-v4"
ADAPTER_FILE = "retrieval_adapter.pt"


def _use_eager_attention(model) -> None:
    layers = model.base_model.model.model.language_model.layers
    for layer in layers:
        attention = layer.self_attn
        if type(attention).__name__ == "Qwen2_5_VLSdpaAttention":
            attention.__class__ = type(attention).__bases__[0]
            attention.config._attn_implementation = "eager"


def load_v4(checkpoint: str, device: str | None = None):
    checkpoint_path = Path(checkpoint)
    adapter_path = checkpoint_path / ADAPTER_FILE
    model = AutoModel.from_pretrained(
        BASE_MODEL if adapter_path.exists() else checkpoint,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    _use_eager_attention(model)
    if adapter_path.exists():
        parameters = dict(model.named_parameters())
        state = torch.load(adapter_path, map_location="cpu", weights_only=True)
        assert state.keys() == {
            name for name in parameters if ".retrieval." in name
        }
        for name, value in state.items():
            parameters[name].data.copy_(value)
    if device is not None:
        model.to(device)
    return model


def load_model(checkpoint: str, device: str, multivector: bool, **kwargs):
    if multivector:
        return load_v4(checkpoint, device).eval()
    return SentenceTransformer(checkpoint, device=device, **kwargs).eval()


class JinaRetrievalModel(torch.nn.Module):
    def __init__(
        self,
        checkpoint: str,
        loss_mode: str,
        query_length: int = 320,
        document_length: int = 256,
    ):
        super().__init__()
        self.encoder = load_v4(checkpoint)
        self.processor = self.encoder.model.processor
        self.query_length = query_length
        self.document_length = document_length

        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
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

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    def _encode(self, texts: list[str], prefix: str, max_length: int):
        batch = self.processor.process_texts(
            texts,
            prefix=prefix,
            max_length=max_length,
            padding="max_length",
        )
        batch = {key: value.to(self.device) for key, value in batch.items()}
        return (
            self.encoder(**batch, task_label="retrieval"),
            batch["attention_mask"].bool(),
        )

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
                name: parameter.detach().cpu()
                for name, parameter in self.encoder.named_parameters()
                if ".retrieval." in name
            },
            output / ADAPTER_FILE,
        )
        (output / "config.json").write_text(
            json.dumps({"base_model": BASE_MODEL, "task": "retrieval"}, indent=2)
            + "\n"
        )
