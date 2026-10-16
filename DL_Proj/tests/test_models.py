"""Tests for the translation networks, losses and model train steps (CPU, tiny)."""

from __future__ import annotations

import torch

from project4.config import load_config
from project4.models import build_model
from project4.models.losses import GANLoss, PatchNCELoss, structure_loss
from project4.models.networks import PatchDiscriminator, PatchSampleMLP, ResnetGenerator


TINY = {
    "project": {"device": "cpu"},
    "model": {
        "size": 32,
        "ngf": 8,
        "ndf": 8,
        "n_blocks": 2,
        "nce_patches": 16,
        "nce_negatives": 64,
    },
    "train": {"lr": 0.0002, "betas": [0.5, 0.999], "pool_size": 4},
}


def _cfg(name, **model_overrides):
    overrides = {k: (dict(v) if isinstance(v, dict) else v) for k, v in TINY.items()}
    overrides["model"]["name"] = name
    overrides["model"].update(model_overrides)
    return load_config(overrides=overrides)


def test_generator_encode_decode_shapes():
    model = ResnetGenerator(1, 3, ngf=8, n_blocks=2)
    x = torch.randn(2, 1, 32, 32)
    feats = model.encode(x)
    assert len(feats) == 5
    assert feats[0].shape[1] == 8 and feats[0].shape[-1] == 32
    assert feats[-1].shape[1] == 32 and feats[-1].shape[-1] == 8
    out = model.decode(feats[-1])
    assert out.shape == (2, 3, 32, 32)
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_feature_channels_match_encoder_taps():
    model = ResnetGenerator(1, 3, ngf=8, n_blocks=2)
    feats = model.encode(torch.randn(1, 1, 32, 32))
    assert model.feature_channels == [f.shape[1] for f in feats]


def test_patch_discriminator_outputs_patch_scores():
    disc = PatchDiscriminator(3, ndf=8)
    out = disc(torch.randn(2, 3, 64, 64))
    assert out.shape[0] == 2 and out.shape[1] == 1 and out.shape[2] > 1


def test_gan_loss_matches_reference_for_lsgan():
    crit = GANLoss("lsgan")
    prediction = torch.zeros(1, 1, 2, 2)
    assert float(crit(prediction, True)) == 1.0
    assert float(crit(prediction, False)) == 0.0


def test_patch_nce_rewards_an_aligned_positive():
    crit = PatchNCELoss(0.07)
    query = torch.tensor([[[1.0, 0.0]]])  # unit query, shape (B=1, N=1, C=2)
    negatives = (-query).expand(1, 32, 2).clone()  # every negative opposes the query
    aligned = float(crit(query, query.clone(), negatives))  # positive == query
    opposed = float(crit(query, -query.clone(), negatives))  # positive == negative
    assert aligned < 1e-3 < opposed


def test_patch_nce_matches_each_patch_to_its_own_positive():
    """Regression: the positive must be compared patch-by-patch, not to a single
    global positive (a ``bmm`` bug that silently freezes the NCE loss)."""
    crit = PatchNCELoss(0.07)
    query = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])  # patches e0, e1
    negatives = torch.tensor([[[0.0, 0.0, 1.0]]]).expand(1, 8, 3).clone()
    matched = query.clone()                                   # e0->e0, e1->e1
    mismatched = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])  # e1->e2
    assert float(crit(query, matched, negatives)) < float(crit(query, mismatched, negatives))


def test_structure_loss_is_zero_for_identity_gray_replication():
    gray = torch.rand(1, 1, 16, 16)
    rgb = torch.cat([gray, gray, gray], dim=1) * 2.0 - 1.0  # fake RGB in [-1, 1]
    assert float(structure_loss(gray, rgb)) < 1e-5


def test_patch_sample_mlp_returns_normalised_patches():
    generator = ResnetGenerator(1, 3, ngf=8, n_blocks=2)
    sampler = PatchSampleMLP(generator.feature_channels, nce_dim=16, hidden=16)
    feats = generator.encode(torch.randn(1, 1, 32, 32))
    sampled, ids = sampler(feats, 16)
    assert len(sampled) == 5 and len(ids) == 5
    for layer in sampled:
        assert layer.shape[1] == 16
        norms = layer.norm(dim=2)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def _batch(size=32):
    return {"A": torch.randn(1, 1, size, size), "B": torch.randn(1, 3, size, size)}


def test_cut_train_step_returns_finite_losses():
    model = build_model(_cfg("cut"))
    losses = model.train_step(_batch(), scaler=None, amp=False)
    assert {"G", "D", "gan", "nce"}.issubset(losses)
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    assert model.translate(_batch()["A"]).shape == (1, 3, 32, 32)


def test_sp_cut_reports_structure_term():
    model = build_model(_cfg("sp_cut", lambda_struct=0.5))
    assert model.name == "sp_cut"
    losses = model.train_step(_batch(), scaler=None, amp=False)
    assert losses["struct"] > 0


def test_cut_respects_nce_layers():
    model = build_model(_cfg("cut", nce_layers=3))
    assert len(model.sample.mlps) == 3
    assert model.nce_layers == 3
    # a train step still runs with fewer contrastive layers
    losses = model.train_step(_batch(), scaler=None, amp=False)
    assert torch.isfinite(torch.tensor(losses["nce"]))


def test_cyclegan_train_step_disables_identity_on_channel_change():
    model = build_model(_cfg("cyclegan", lambda_id=5.0))
    assert model.lambda_id == 0.0  # 1 -> 3 channels: identity is undefined
    losses = model.train_step(_batch(), scaler=None, amp=False)
    assert {"G", "D", "cycle"}.issubset(losses)
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())


def test_checkpoint_round_trip():
    model = build_model(_cfg("cut"))
    payload = model.checkpoint()
    clone = build_model(_cfg("cut"))
    clone.load_checkpoint(payload, load_optimizers=False)
    a = _batch()["A"]
    model.eval()
    clone.eval()
    with torch.no_grad():
        assert torch.allclose(model.translate(a), clone.translate(a), atol=1e-6)
