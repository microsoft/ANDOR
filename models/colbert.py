# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""ColBERT retriever on Sentence Transformers.

Adapted from PyLate 1.4.0 (LightOn, MIT License) so ANDOR can run on current
torch, transformers, and sentence-transformers releases. It loads PyLate
checkpoints and saves the same file layout and config keys.
"""

import json
import string
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules.dense import Dense as STDense

PYLATE_DENSE = "pylate.models.Dense.Dense"
CONFIG_KEYS = (
    "query_prefix",
    "document_prefix",
    "query_length",
    "document_length",
    "attend_to_expansion_tokens",
    "skiplist_words",
    "do_query_expansion",
)


class Dense(STDense):
    """Token-level projection with PyLate's saved config."""

    config_keys = ["in_features", "out_features", "bias", "activation_function"]

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        activation_function=None,
        use_residual=False,
    ):
        assert not use_residual
        super().__init__(
            in_features,
            out_features,
            bias,
            activation_function,
            module_input_name="token_embeddings",
        )


class ColBERT(SentenceTransformer):
    model_type = "ColBERT"

    def __init__(
        self,
        model_name_or_path,
        *,
        query_length=None,
        document_length=None,
        do_query_expansion=None,
        **kwargs,
    ):
        for key in CONFIG_KEYS:
            setattr(self, key, None)
        super().__init__(model_name_or_path, **kwargs)

        self.query_prefix = self.query_prefix or "[Q] "
        self.document_prefix = self.document_prefix or "[D] "
        backbone = self[0].auto_model
        backbone.resize_token_embeddings(len(self.tokenizer))
        self.tokenizer.add_tokens([self.query_prefix, self.document_prefix])
        backbone.resize_token_embeddings(len(self.tokenizer))
        self.query_prefix_id = self.tokenizer.convert_tokens_to_ids(self.query_prefix)
        self.document_prefix_id = self.tokenizer.convert_tokens_to_ids(self.document_prefix)
        mask_id = self.tokenizer.mask_token_id
        self.tokenizer.pad_token_id = mask_id if mask_id is not None else self.tokenizer.eos_token_id

        self.query_length = query_length or self.query_length or 32
        self.document_length = document_length or self.document_length or 180
        self.skiplist_words = self.skiplist_words or list(string.punctuation)
        self.skiplist = [self.tokenizer.convert_tokens_to_ids(word) for word in self.skiplist_words]
        if do_query_expansion is not None:
            self.do_query_expansion = do_query_expansion
        elif self.do_query_expansion is None:
            self.do_query_expansion = True
        self.attend_to_expansion_tokens = bool(
            self.do_query_expansion and self.attend_to_expansion_tokens
        )

    # Sentence Transformers only knows dense similarity functions.
    @property
    def similarity_fn_name(self):
        return "MaxSim"

    @similarity_fn_name.setter
    def similarity_fn_name(self, value):
        self._similarity_fn_name = value

    def _get_model_type(self, *args, **kwargs):
        # PyLate checkpoints may omit model_type; always load their modules.json.
        return self.model_type

    def _load_module_class_from_ref(self, class_ref, *args, **kwargs):
        if class_ref == PYLATE_DENSE:
            return Dense
        return super()._load_module_class_from_ref(class_ref, *args, **kwargs)

    def _load_default_modules(self, *args, **kwargs):
        # ponytail: plain encoders get a fresh 128-d projection; Stanford
        # HF_ColBERT projection weights are not imported.
        modules, module_kwargs = super()._load_default_modules(*args, **kwargs)
        transformer = modules[0]
        return [transformer, Dense(transformer.get_embedding_dimension(), 128, bias=False)], module_kwargs

    def _parse_model_config(self, model_config):
        super()._parse_model_config(model_config)
        for key in CONFIG_KEYS:
            if key in model_config:
                setattr(self, key, model_config[key])

    def _get_model_config(self):
        return super()._get_model_config() | {key: getattr(self, key) for key in CONFIG_KEYS}

    def save(self, path, *args, **kwargs):
        super().save(path, *args, **kwargs)
        # Record PyLate's Dense path, as existing checkpoints do, not this file's.
        modules_path = Path(path) / "modules.json"
        modules = json.loads(modules_path.read_text())
        for module in modules:
            if module["type"] == f"{Dense.__module__}.{Dense.__name__}":
                module["type"] = PYLATE_DENSE
        modules_path.write_text(json.dumps(modules, indent=2))

    def tokenize(self, texts, is_query=True, pad=False):
        max_length = self.query_length if is_query else self.document_length
        outputs = self.tokenizer(
            texts,
            padding="max_length" if pad or (is_query and self.do_query_expansion) else True,
            truncation=True,
            max_length=max_length - 1,
            return_tensors="pt",
        )
        prefix_id = self.query_prefix_id if is_query else self.document_prefix_id
        for key, value in list(outputs.items()):
            fill = prefix_id if key == "input_ids" else 1 if key == "attention_mask" else 0
            prefix = torch.full_like(value[:, :1], fill)
            outputs[key] = torch.cat([value[:, :1], prefix, value[:, 1:]], dim=1)
        if is_query and self.attend_to_expansion_tokens:
            outputs["attention_mask"].fill_(1)
        return outputs

    def skiplist_mask(self, input_ids):
        return ~torch.isin(input_ids, torch.tensor(self.skiplist, device=input_ids.device))

    def encode(self, sentences, is_query=True, batch_size=32, device=None):
        """Return one normalized (tokens, dim) tensor per text, like PyLate."""
        device = device or self.device
        self.to(device)
        order = np.argsort([-len(sentence) for sentence in sentences])
        embeddings = []
        for start in range(0, len(sentences), batch_size):
            batch = [sentences[index] for index in order[start : start + batch_size]]
            features = {
                key: value.to(device)
                for key, value in self.tokenize(batch, is_query=is_query).items()
            }
            with torch.no_grad():
                tokens = self(features)["token_embeddings"]
            if not is_query:
                masks = self.skiplist_mask(features["input_ids"]) & features["attention_mask"].bool()
            elif self.do_query_expansion:
                masks = torch.ones_like(features["input_ids"], dtype=torch.bool)
            else:
                masks = features["attention_mask"].bool()
            embeddings.extend(F.normalize(token[mask], dim=1) for token, mask in zip(tokens, masks))
        return [embeddings[index] for index in np.argsort(order)]


def load_model(checkpoint: str, **kwargs) -> ColBERT:
    return ColBERT(checkpoint, **kwargs)
