"""experiments/mechanism: the three model variants start from their parent's weights and do what they claim."""
import copy
import unittest

import torch

from get_shredded.robust_shred import RobustSHREDv1, RobustSHREDv2
from get_shredded.runner import load_config

COMMON = dict(num_sensors=5, output_size=7, sensor_coordinates=torch.rand(5, 2), hidden_size=8, num_heads=2,
              num_frequencies=2, l1=10, l2=9, input_channels=2, null_token=True)


def v1(**kw):
    return RobustSHREDv1(embed_dim=8, **COMMON, **kw)


def v2(**kw):
    return RobustSHREDv2(num_latents=3, latent_dim=4, hidden_layers=2, **COMMON, **kw)


class MechanismVariantsTest(unittest.TestCase):
    def test_same_initial_weights_as_parent(self):
        for build, kw in ((v2, dict(cross_norm_kv=False)), (v2, dict(cross_uniform=True)), (v1, dict(embed_norm=True))):
            torch.manual_seed(3)
            parent = build().state_dict()
            torch.manual_seed(3)
            variant = build(**kw).state_dict()
            extra = set(variant) - set(parent)
            self.assertTrue(all(k.startswith("embed_norm.") for k in extra), extra)
            self.assertEqual(set(parent) - set(variant), set())
            for k, w in parent.items():
                self.assertTrue(torch.equal(w, variant[k]), k)
            # the global RNG is left where the parent leaves it, so later draws (training) are unchanged too
            torch.manual_seed(3)
            build()
            after_parent = torch.rand(1)
            torch.manual_seed(3)
            build(**kw)
            self.assertTrue(torch.equal(after_parent, torch.rand(1)))

    def test_variants_change_the_output(self):
        x = torch.randn(3, 4, 10)
        torch.manual_seed(0)
        out = v2()(x)
        for kw in (dict(cross_norm_kv=False), dict(cross_uniform=True)):
            torch.manual_seed(0)
            self.assertFalse(torch.allclose(out, v2(**kw)(x)))
        torch.manual_seed(0)
        out1 = v1()(x)
        torch.manual_seed(0)
        self.assertFalse(torch.allclose(out1, v1(embed_norm=True)(x)))

    def test_uniform_equals_softmax_with_zero_query_projection(self):
        torch.manual_seed(1)
        block = v2().encoder.encoder_cross_attention
        zeroed = copy.deepcopy(block)
        e = zeroed.mha.embed_dim
        with torch.no_grad():  # q = 0 exactly -> all logits 0 -> softmax exactly uniform
            zeroed.mha.in_proj_weight[:e].zero_()
            zeroed.mha.in_proj_bias[:e].zero_()
        query, tokens = torch.randn(6, 3, 4), torch.randn(6, 9, 4)
        mask = torch.zeros(6, 9, dtype=torch.bool)
        mask[:3, :4] = True
        block.uniform = True
        for m in (None, mask):
            torch.testing.assert_close(block(query, tokens, m), zeroed(query, tokens, m))

    def test_uniform_ignores_masked_tokens(self):
        torch.manual_seed(2)
        block = v2(cross_uniform=True).encoder.encoder_cross_attention
        query, tokens = torch.randn(2, 3, 4), torch.randn(2, 9, 4)
        mask = torch.zeros(2, 9, dtype=torch.bool)
        mask[:, 2] = True
        changed = tokens.clone()
        changed[:, 2] = 1e3
        torch.testing.assert_close(block(query, tokens, mask), block(query, changed, mask))

    def test_nonorm_feeds_raw_tokens(self):
        torch.manual_seed(4)
        block = v2(cross_norm_kv=False).encoder.encoder_cross_attention
        query, tokens = torch.randn(2, 3, 4), torch.randn(2, 9, 4)
        # LayerNorm is scale-invariant, so only the unnormalised block sees a rescaled token set
        self.assertFalse(torch.allclose(block(query, tokens), block(query, 3 * tokens)))
        block.norm_kv = True
        torch.testing.assert_close(block(query, tokens), block(query, 3 * tokens))

    def test_method_configs(self):
        cfg = load_config()
        self.assertFalse(cfg.methods.robust_shred_v2_nonorm.cross_norm_kv)
        self.assertEqual(cfg.methods.robust_shred_v2_uniform.cross_attention, "uniform")
        self.assertTrue(cfg.methods.robust_shred_v1_norm.embed_norm)
        for parent in ("robust_shred_v1", "robust_shred_v2"):  # parents keep their keys, so their fingerprints too
            keys = set(cfg.methods[parent])
            self.assertFalse(keys & {"cross_norm_kv", "cross_attention", "embed_norm"})


if __name__ == "__main__":
    unittest.main()
