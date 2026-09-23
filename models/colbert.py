"""PyLate ColBERT retriever."""

from types import MethodType

from pylate import models


def _tokenize(self, texts, is_query=True, pad=False, task=None):
    del task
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
        outputs[key] = self.insert_prefix_token(value, fill)
    if is_query and self.attend_to_expansion_tokens:
        outputs["attention_mask"].fill_(1)
    return outputs


def load_model(checkpoint: str, **kwargs) -> models.ColBERT:
    model = models.ColBERT(model_name_or_path=checkpoint, **kwargs)
    model.tokenize = MethodType(_tokenize, model)
    if not hasattr(model, "_text_length") and hasattr(model, "_input_length"):
        model._text_length = model._input_length
    return model
