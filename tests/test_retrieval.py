import os
import tempfile
import unittest

import torch

from models.retrieval_adapter import RetrievalAdapter
from utils.retrieval_index import (
    RetrievalIndex,
    compute_field_stats,
    compute_geom_stat_embedding,
    load_or_build_retrieval_index,
)


class RetrievalTests(unittest.TestCase):
    def test_geom_stat_embedding_shape(self):
        pos = torch.randn(2, 10, 7)
        cond = torch.randn(2, 1, 3)
        embed = compute_geom_stat_embedding(pos, cond, pairwise_bins=8)
        self.assertEqual(embed.shape[0], 2)
        self.assertGreater(embed.shape[1], 0)

    def test_field_stats_shape(self):
        y = torch.randn(3, 20, 4)
        stats = compute_field_stats(y)
        self.assertEqual(tuple(stats.shape), (3, 16))

    def test_retrieval_index_roundtrip(self):
        pos = torch.randn(4, 8, 7)
        fx = torch.randn(4, 8, 11)
        cond = torch.randn(4, 1, 2)
        y = torch.randn(4, 8, 1)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "retrieval.pt")
            index = load_or_build_retrieval_index(
                path=path,
                pos=pos,
                fx=fx,
                cond=cond,
                y=y,
                embed_mode="geom_stat",
                model=None,
                pairwise_bins=4,
            )
            self.assertTrue(os.path.exists(path))
            self.assertIsInstance(index, RetrievalIndex)
            topk_indices, weights, _ = index.retrieve(index.embeddings[:1], topk=2, temperature=0.1)
            self.assertEqual(tuple(topk_indices.shape), (1, 2))
            self.assertEqual(tuple(weights.shape), (1, 2))

    def test_zero_init_retrieval_adapter_is_identity(self):
        adapter = RetrievalAdapter(hidden_dim=16, adapter_dim=16, num_heads=4, zero_init=True)
        query = torch.randn(2, 5, 16)
        demo = torch.randn(2, 3, 16)
        out = adapter(query, demo)
        self.assertTrue(torch.allclose(out, query))


if __name__ == "__main__":
    unittest.main()
