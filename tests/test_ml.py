import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tarang.ml.data import PoseNorm, split_by_sequence, synthetic_mmfi  # noqa: E402
from tarang.ml.metrics import pa_mpjpe, summarize  # noqa: E402
from tarang.ml.models import DiffusionPose, PoseRegressor  # noqa: E402
from tarang.ml.train import train  # noqa: E402


def test_shapes():
    x = torch.randn(4, 10, 3, 114)
    assert PoseRegressor()(x).shape == (4, 17, 3)
    m = DiffusionPose(steps=20)
    assert m.loss(x, torch.randn(4, 17, 3)).ndim == 0
    assert m.sample(x, k=3, ddim_steps=5).shape == (4, 3, 17, 3)


def test_split_is_by_sequence():
    seq = np.repeat(np.arange(20), 10)
    a, b = split_by_sequence(seq, 0.2)
    assert set(seq[a]).isdisjoint(set(seq[b])) and len(b) == 40


def test_metrics():
    g = np.random.default_rng(0).normal(size=(5, 17, 3))
    assert np.allclose(pa_mpjpe(g * 1.3 + 0.2, g), 0, atol=1e-6)
    s = summarize(g + 0.01, g, samples=np.stack([g, g + 0.02], axis=1))
    assert s["mpjpe_mm"] == pytest.approx(17.32, abs=0.1) and s["min_of_k_mpjpe_mm"] < 1e-6


def test_train_and_infer(tmp_path):
    torch.set_num_threads(2)
    d = synthetic_mmfi(14, 40, 0)
    tr = {k: v[: 10 * 40] for k, v in d.items()}
    te = {k: v[10 * 40:] for k, v in d.items()}
    out = str(tmp_path / "m.pt")
    rep = train(tr, te, kind="regressor", epochs=6, batch=64, lr=1e-3, out=out, log=lambda s: None)
    assert rep["mpjpe_mm"] < rep["mean_pose_mpjpe_mm"]
    from tarang.ml.infer import PoseEstimator
    rep2 = train(tr, te, kind="diffusion", epochs=3, batch=64, lr=1e-3, out=str(tmp_path / "d.pt"), log=lambda s: None)
    pe = PoseEstimator(str(tmp_path / "d.pt"), k=4)
    f = pe.predict(te["amp"][0].astype(np.float32), 0.0, "replay", te["pose"][0])
    assert f.joints.shape == (17, 3) and f.hypotheses.shape == (4, 17, 3) and f.spread_m > 0
    assert pe.accepts(3, 114) and not pe.accepts(1, 256)


def test_prepare_mmfi_from_zip(tmp_path):
    import io, zipfile
    import numpy as np
    import scipy.io as sio
    from tarang.ml.data import prepare_mmfi_from_zip
    zp = tmp_path / "E09.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        gt = np.random.rand(4, 17, 3).astype(np.float32)
        b = io.BytesIO(); np.save(b, gt); zf.writestr("E09/S01/A01/ground_truth.npy", b.getvalue())
        for i in range(1, 5):
            b = io.BytesIO(); sio.savemat(b, {"CSIamp": np.random.rand(3, 114, 10)})
            zf.writestr(f"E09/S01/A01/wifi-csi/frame{i:03d}.mat", b.getvalue())
    d = np.load(prepare_mmfi_from_zip(str(zp), str(tmp_path / "c"), verbose=False))
    assert d["amp"].shape == (4, 10, 3, 114) and d["pose"].shape == (4, 17, 3)
    assert np.allclose(d["pose"], gt)
