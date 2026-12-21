"""Local sentence-transformer embedding service with lazy load, L2 norm, and query LRU cache."""

import math
from collections.abc import Callable, Sequence
from functools import _CacheInfo, lru_cache
from typing import Any, Protocol

from ai_support.config import Settings, get_settings

DEFAULT_BATCH_SIZE = 32
DEFAULT_QUERY_CACHE_SIZE = 512


class EmbeddingProvider(Protocol):
    """Minimal protocol for local or fake embedding providers used by services."""

    expected_dim: int

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[list[float]]: ...


def _default_model_factory(model_name: str) -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    model_kwargs = {"dtype": torch.float32} if not torch.cuda.is_available() else {}
    return SentenceTransformer(model_name, model_kwargs=model_kwargs)


def _validate_and_normalize(
    raw_vector: Sequence[float],
    *,
    expected_dim: int,
    label: str,
) -> tuple[float, ...]:
    values = [float(val) for val in raw_vector]
    if len(values) != expected_dim:
        raise ValueError(f"{label} has dim {len(values)}, expected {expected_dim}")
    if not all(math.isfinite(val) for val in values):
        raise ValueError(f"{label} contains non-finite values")
    norm = math.sqrt(sum(val * val for val in values))
    if norm <= 0.0:
        raise ValueError(f"{label} has zero L2 norm and cannot be normalized")
    return tuple(val / norm for val in values)


def _to_sequence(raw: Any) -> Any:
    return raw.tolist() if hasattr(raw, "tolist") else raw


class LocalEmbeddingService:
    """Lazy local embedding wrapper with explicit L2 normalization and bounded query LRU cache."""

    def __init__(
        self,
        model_name: str,
        *,
        expected_dim: int = 1024,
        cache_size: int = DEFAULT_QUERY_CACHE_SIZE,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        cleaned_name = model_name.strip()
        if not cleaned_name:
            raise ValueError("model_name must not be empty")
        if expected_dim <= 0:
            raise ValueError("expected_dim must be positive")
        if cache_size < 0:
            raise ValueError("cache_size cannot be negative")

        self.model_name = cleaned_name
        self.expected_dim = expected_dim
        self.cache_size = cache_size
        self._model_factory = model_factory or _default_model_factory
        self._model: Any = None
        self._cached_encode_query = lru_cache(maxsize=cache_size)(self._encode_query_uncached)

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying ML model has been initialized."""
        return self._model is not None

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = self._model_factory(self.model_name)
        return self._model

    def _encode_query_uncached(self, normalized_query: str) -> tuple[float, ...]:
        model = self._get_model()
        raw = model.encode_query(
            normalized_query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _validate_and_normalize(
            _to_sequence(raw),
            expected_dim=self.expected_dim,
            label="Query embedding",
        )

    def embed_query(self, text: str) -> list[float]:
        """Compute (or retrieve from LRU cache) an L2-normalized query embedding."""
        normalized_query = text.strip()
        if not normalized_query:
            raise ValueError("Query text must not be empty")
        if self.cache_size == 0:
            return list(self._encode_query_uncached(normalized_query))
        return list(self._cached_encode_query(normalized_query))

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[list[float]]:
        """Compute L2-normalized document embeddings in fixed-size batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not texts:
            return []

        model = self._get_model()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            raw = model.encode_document(
                batch,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            batch_rows = _to_sequence(raw)
            if len(batch_rows) != len(batch):
                raise ValueError(
                    f"Batch starting at {start} returned {len(batch_rows)} vectors, "
                    f"expected {len(batch)}"
                )
            for offset, row in enumerate(batch_rows):
                normalized = _validate_and_normalize(
                    row,
                    expected_dim=self.expected_dim,
                    label=f"Document embedding #{start + offset}",
                )
                vectors.append(list(normalized))
        return vectors

    def cache_info(self) -> _CacheInfo:
        """Return query LRU cache statistics."""
        return self._cached_encode_query.cache_info()

    def clear_cache(self) -> None:
        """Clear cached query embeddings."""
        self._cached_encode_query.cache_clear()


@lru_cache(maxsize=1)
def _default_embedding_service() -> LocalEmbeddingService:
    settings = get_settings()
    return LocalEmbeddingService(
        model_name=settings.embedding_model,
        expected_dim=settings.embedding_dim,
    )


def get_embedding_service(settings: Settings | None = None) -> LocalEmbeddingService:
    """Return a shared default LocalEmbeddingService or build one for custom Settings."""
    if settings is None:
        return _default_embedding_service()
    return LocalEmbeddingService(
        model_name=settings.embedding_model,
        expected_dim=settings.embedding_dim,
    )
