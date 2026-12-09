"""
Tests of the command line and of the two neural-network modules.

Author: Cameron Renteria

Purpose: the commands must chain (simulate, enhance, show) and refuse to overwrite; the
gain network must learn to remove noise on a small simulated problem and give the same
output after being saved and loaded; the classifier must learn a visible difference.
The network tests are skipped where PyTorch is not installed.
"""

import numpy as np
import pytest

from arcade_isar import command_line, metrics, simulate


# --- 1. Command line -------------------------------------------------------------------------------
def test_simulate_enhance_show_chain(tmp_path, capsys):
    scene, enhanced, picture = tmp_path / "scene.npz", tmp_path / "out.npz", tmp_path / "image.png"
    assert (
        command_line.main(["simulate", "--out", str(scene), "--peak-signal-to-noise", "12", "--seed", "1"])
        == 0
    )
    assert (
        command_line.main(["enhance", "--input", str(scene), "--method", "soft", "--out", str(enhanced)]) == 0
    )
    assert "gain +" in capsys.readouterr().out  # the method helped
    data = np.load(enhanced)
    assert data["estimate"].shape == data["noisy"].shape
    assert (
        command_line.main(["show", "--input", str(enhanced), "--key", "estimate", "--out", str(picture)]) == 0
    )
    assert picture.stat().st_size > 1000


def test_commands_refuse_to_overwrite(tmp_path):
    scene = tmp_path / "scene.npz"
    command_line.main(["simulate", "--out", str(scene)])
    with pytest.raises(SystemExit):
        command_line.main(["simulate", "--out", str(scene)])


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as stop:
        command_line.main(["--version"])
    assert stop.value.code == 0 and "arcade-isar" in capsys.readouterr().out


# --- 2. Gain network -------------------------------------------------------------------------------
torch = pytest.importorskip("torch")


def make_batch(rng, count=8, shape=(32, 64), peak_db=20.0):
    """`count` simulated scenes as tensors: noisy images, clean images, noise powers."""
    scenes = [
        simulate.vehicle_scene(rng, shape=shape, peak_signal_to_noise_db=peak_db, n_body=20, wheels=False)
        for _ in range(count)
    ]
    noisy = torch.from_numpy(np.stack([scene.noisy for scene in scenes])).to(torch.complex64)
    clean = torch.from_numpy(np.stack([scene.clean for scene in scenes])).to(torch.complex64)
    power = torch.tensor([scene.noise_power for scene in scenes], dtype=torch.float32)
    return scenes, noisy, clean, power


def train_small_network(rng, steps, noisy_targets):
    """Train a small gain network on simulated scenes, with clean or with independently noisy targets.

    Settings: 8 feature maps at full resolution, Adam with a learning rate of 0.005,
    batches of 8 scenes of 32 x 64 pixels. Each pass of the loop is one training step:
    new scenes, the network's gain map, the loss against the target, one step downhill.
    """
    from arcade_isar.learning import denoiser

    model = denoiser.GainUNet(width=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(steps):
        scenes, noisy, clean, power = make_batch(rng)
        target = clean
        if noisy_targets:  # a second recording: the same clean image with new noise
            second = np.stack([simulate.add_noise(scene.clean, scene.noise_power, rng) for scene in scenes])
            target = torch.from_numpy(second).to(torch.complex64)
        optimizer.zero_grad()
        gain = model(denoiser.features(noisy, power[:, None, None])[:, None])
        assert gain.min() >= 0 and gain.max() <= 1  # the network can only scale a pixel down
        loss = denoiser.gain_loss(gain, noisy, target, power)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses


def score_network(model, rng, shape=(32, 64)):
    """Mean output signal-to-error ratio and mean gain on and off the target, over ten new scenes.

    An all-zero output scores exactly 0 dB, so a network that learned to pass the
    target must score clearly above 0, with a gain near 1 on strong target pixels and
    near 0 elsewhere.
    """
    from arcade_isar.learning import denoiser

    scores, on_target, off_target = [], [], []
    for _ in range(10):
        scene = simulate.vehicle_scene(rng, shape=shape, peak_signal_to_noise_db=20, n_body=20, wheels=False)
        noisy = scene.noisy.astype(np.complex64)
        gain = denoiser.predict_gain(model, noisy, metrics.noise_power(noisy))
        strong = np.abs(scene.clean) ** 2 > 10 * scene.noise_power
        scores.append(metrics.signal_to_error_db(noisy * gain, scene.clean))
        on_target.append(gain[strong].mean())
        off_target.append(gain[~strong].mean())
    return float(np.mean(scores)), float(np.mean(on_target)), float(np.mean(off_target))


def test_gain_network_learns_and_reloads(tmp_path):
    from arcade_isar.learning import denoiser

    torch.manual_seed(0)
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    model, losses = train_small_network(rng, steps=300, noisy_targets=False)
    assert np.mean(losses[-10:]) < 0.5 * np.mean(losses[:5])  # training reduced the error
    score, on_target, off_target = score_network(model, rng)
    assert score > 4.0 and on_target > 0.7 and off_target < 0.15  # a real gain map, not the all-zero answer
    # A size that is not a multiple of 4 must still come back in its own shape.
    scene = simulate.vehicle_scene(rng, shape=(34, 66), peak_signal_to_noise_db=20, n_body=20, wheels=False)
    denoised = denoiser.denoise(model, scene.noisy.astype(np.complex64))
    assert denoised.shape == scene.noisy.shape
    denoiser.save(model, tmp_path / "model.pt", mode="supervised", iteration=300)
    reloaded, record = denoiser.load(tmp_path / "model.pt")
    assert record["mode"] == "supervised"
    assert np.allclose(denoiser.denoise(reloaded, scene.noisy.astype(np.complex64)), denoised)
    assert denoiser.count_parameters(denoiser.GainUNet(16)) == 164_161  # the size quoted in the documents


def test_noisy_targets_teach_the_same_gain():
    # With an independent noisy target the loss cannot fall below the target's own noise
    # (about 1 in these units), yet the network must learn the same kind of gain map.
    torch.manual_seed(0)
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    model, losses = train_small_network(rng, steps=300, noisy_targets=True)
    assert 0.9 < np.mean(losses[-10:]) < np.mean(losses[:5])
    score, on_target, off_target = score_network(model, rng)
    assert score > 4.0 and on_target > 0.7 and off_target < 0.15


# --- 3. Classifier ---------------------------------------------------------------------------------
def test_classifier_learns_a_visible_difference():
    from arcade_isar.learning import classifier

    rng = np.random.default_rng(2)
    # Pictures in decibels near the bottom of the stored range; class 1 carries a bright block.
    pictures = rng.uniform(18, 26, size=(120, 133, 300)).astype(np.float32)
    labels = np.arange(120) % 2
    pictures[labels == 1, 50:80, 100:200] += 20.0
    network, history = classifier.train(
        pictures[:96], labels[:96], 2, epochs=3, batch=32, threads=1, log=lambda text: None
    )
    probability = classifier.predict(network, pictures[96:])
    assert probability.shape == (24, 2) and np.allclose(probability.sum(1), 1.0, atol=1e-5)
    assert (probability.argmax(1) == labels[96:]).mean() > 0.9
    assert history[-1]["loss"] < history[0]["loss"]
