"""Local-only encoders shared by service and benchmark."""
import os

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from graphiti_core.cross_encoder.bge_reranker_client import BGERerankerClient
from graphiti_core.embedder.client import EmbedderClient


def encoder_device():
    # Explicit selection only: never retry a failed graph request on a different device.
    device = os.environ.get("MIROFISH_ENCODER_DEVICE", "mps")
    if device not in {"mps", "cpu"}:
        raise ValueError("MIROFISH_ENCODER_DEVICE must be mps or cpu")
    return device


class Gemma(EmbedderClient):
    def __init__(self, path):
        self.model = SentenceTransformer(str(path), device=encoder_device(), local_files_only=True,
                                         model_kwargs={"dtype": torch.float32})
        if next(self.model.parameters()).dtype != torch.float32:
            raise ValueError("Expected FP32")

    def vectors(self, texts, query=False):
        prefix = "Retrieval-query" if query else "Retrieval-document"
        vectors = self.model.encode(texts, prompt_name=prefix, show_progress_bar=False,
                                    normalize_embeddings=True)
        if vectors.shape != (len(texts), 768) or not np.isfinite(vectors).all():
            raise ValueError("Embedding shape or values invalid")
        return vectors.tolist()

    async def create(self, input_data):
        text = input_data if isinstance(input_data, str) else input_data[0]
        return self.vectors([text])[0]

    async def create_batch(self, input_data_list):
        return self.vectors(input_data_list) if input_data_list else []


class LocalBGE(BGERerankerClient):
    def __init__(self, directory):
        self.model = CrossEncoder(str(directory / "bge"), device=encoder_device(), local_files_only=True)
        self.batches = 0

    async def rank(self, query, passages):
        self.batches += 1
        return await super().rank(query, passages)
