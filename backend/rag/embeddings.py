from __future__ import annotations

import logging
from pathlib import Path

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType


logger = logging.getLogger("karhutla.embeddings")

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_EMBEDDING_DIM = 384
# Official intfloat ONNX export (quantized); keeps the model ~118 MB instead of ~470 MB.
_MODEL_FILE = "onnx/model_qint8_avx512_vnni.onnx"


def _register_model(model_name: str, embedding_dim: int) -> None:
    if any(m["model"] == model_name for m in TextEmbedding.list_supported_models()):
        return
    if model_name != DEFAULT_EMBEDDING_MODEL:
        raise ValueError(
            f"Unsupported embedding model {model_name!r}; add a fastembed custom "
            f"registration for it or use {DEFAULT_EMBEDDING_MODEL!r}."
        )
    TextEmbedding.add_custom_model(
        model=model_name,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf="intfloat/multilingual-e5-small"),
        dim=embedding_dim,
        model_file=_MODEL_FILE,
        additional_files=["sentencepiece.bpe.model"],
        description="Multilingual E5 small ONNX (quantized)",
        license="mit",
        size_in_gb=0.12,
    )


class LocalEmbedder:
    """Local fastembed wrapper for intfloat/multilingual-e5-small.

    E5 models require "query: " / "passage: " prefixes for asymmetric search.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        cache_dir: str | Path | None = None,
    ) -> None:
        _register_model(model_name, embedding_dim)
        self.model_name = model_name
        self.dim = embedding_dim
        kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
        self._model = TextEmbedding(model_name=model_name, **kwargs)

    def _embed(self, texts: list[str], batch_size: int) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.embed(list(texts), batch_size=batch_size)
        return [[float(value) for value in vector] for vector in vectors]

    def embed_documents(
        self, texts: list[str], batch_size: int = 64
    ) -> list[list[float]]:
        return self._embed([f"passage: {text}" for text in texts], batch_size)

    def embed_queries(
        self, texts: list[str], batch_size: int = 64
    ) -> list[list[float]]:
        return self._embed([f"query: {text}" for text in texts], batch_size)
