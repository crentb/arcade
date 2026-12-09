# Lesson 8: A network that learns a gain

**You will be able to:** say what the denoising network looks at, what it outputs and what it is penalized for; train a small one; and explain why it can learn from noisy targets, including the two halves of a single recording.

**Read first:** `arcade_isar/learning/denoiser.py`; `scripts/04_train_denoiser.py`.

## The idea

Lesson 5 ended with a ceiling: the best gain for each pixel is `signal / (signal + noise)`, if only the signal power were known. A classical filter guesses it from a fixed neighbourhood. A network can learn to guess it from **shape**: vehicles draw edges and wheel lines in these images, and noise does not.

**Input.** The brightness of the image in dB above its own noise level, clipped and scaled. Dividing by the noise first means the network sees "how far above the noise" and never absolute levels, so one network serves every SNR.

**Output.** One number between 0 and 1 per pixel: the gain. The denoised image is `gain x noisy image`. Multiplying by a real gain keeps each pixel's phase, so the result is still a complex radar image.

**Network.** A small U-Net: convolutions at full, half and quarter resolution, with the coarse levels fed back to the fine ones. The coarse levels let each output pixel see about 40 by 40 input pixels.

**Loss.** The squared error of `gain x noisy` against a target, in units of the noise power. A loss of 1.0 means "no better than leaving the noise in".

**What is the target?** Three choices, each needing less than the one before:

1. **Supervised:** the clean image. Only a simulation has it.
2. **Noise2Noise:** a second noisy recording of the same scene. The target's noise is independent of the input, so it cannot be predicted; it only adds a constant to the loss. The gain that minimizes the loss is the same as with a clean target.
3. **Pulse split:** nothing extra. Take *one* noisy recording, form one image from its even pulses and one from its odd pulses (Lesson 4, `split_interleaved`). Both show the same scene, each with its own noise. Use one as input and the other as target.

Mode 3 is the radar version of Noise2Inverse in tomography, where the projections of one scan are split into interleaved groups for the same reason. It is the mode a real radar could use, because it needs neither a clean image nor a second pass.

## Try it

Train a small network with **noisy targets** on simulated scenes (about 5 seconds):

```python
import numpy as np
import torch
from arcade_isar import simulate, metrics
from arcade_isar.learning import denoiser

torch.manual_seed(0)
rng = np.random.default_rng(0)
model = denoiser.GainUNet(width=8)
print(denoiser.count_parameters(model))                       # 41185
opt = torch.optim.Adam(model.parameters(), lr=5e-3)

def batch(n=8):
    scenes = [simulate.vehicle_scene(rng, shape=(32, 64), peak_signal_to_noise_db=20, n_body=20, wheels=False) for _ in range(n)]
    noisy = torch.from_numpy(np.stack([s.noisy for s in scenes])).to(torch.complex64)
    # A second noisy recording of each scene: the same clean image with new noise.
    second = torch.from_numpy(np.stack([simulate.add_noise(s.clean, s.noise_power, rng) for s in scenes])).to(torch.complex64)
    power = torch.tensor([s.noise_power for s in scenes], dtype=torch.float32)
    return noisy, second, power

for step in range(1, 301):
    noisy, second, power = batch()
    opt.zero_grad()
    gain = model(denoiser.features(noisy, power[:, None, None])[:, None])
    loss = denoiser.gain_loss(gain, noisy, second, power)     # the target is NOISY
    loss.backward()
    opt.step()
    if step in (1, 100, 300):
        print(step, round(loss.item(), 3))              # 1 1.359 | 100 1.053 | 300 1.034
```

The loss settles just above 1.0, not near 0: the 1.0 is the target's own noise, which nothing can predict. Now test on a new scene, with the clean image used only for scoring:

```python
test = simulate.vehicle_scene(rng, shape=(32, 64), peak_signal_to_noise_db=20, n_body=20, wheels=False)
x = test.noisy.astype(np.complex64)
gain = denoiser.predict_gain(model, x, metrics.noise_power(x))
strong = np.abs(test.clean) ** 2 > 10 * test.noise_power
print(gain[strong].mean(), gain[~strong].mean())        # 0.93 0.02   keeps the target, drops the rest
print(metrics.signal_to_error_db(x, test.clean))        # -6.26 dB before
print(metrics.signal_to_error_db(x * gain, test.clean)) #  8.94 dB after
```

The network never saw a clean image and still learned to pass the target and stop the noise.

**A trap worth knowing.** An all-zero image scores exactly 0 dB signal-to-error, which is already a large "gain" over a frame at -6 dB. A weak network on very noisy data can settle there: output nothing. Always check that the output scores above 0 dB, or look at the gain on target pixels as above.

## In the code

- **Block 1, `features`**: the input scaling. `1e-4` keeps the logarithm finite; the clip limits how far a single very bright or very dark pixel can push the network.
- **Block 2, `GainUNet`**: `enc1`, `enc2`, `enc3` are the three resolutions; `down1` and `down2` halve the size with a stride of 2; `F.interpolate` doubles it on the way back; `torch.cat` joins coarse and fine features; `torch.sigmoid` squeezes the output into (0, 1).
- **Block 3, `gain_loss`**: three lines. Dividing by each image's noise power makes the four noise levels count equally.
- **Block 4, `denoise`**: pads the image so its sides are multiples of 4, runs the network, crops back.
- **Block 5**: weights are saved and loaded as plain numbers (`weights_only=True`), never as executable objects.
- **`scripts/04_train_denoiser.py`**, class `PatchSampler`: how each mode builds its (input, target) pair. For `pulse_split` it splits the recording once and cuts four patches from the two halves.

Two honest limits of the pulse split, both visible in the code and the figures: each half image covers only the central half of the Doppler axis, so returns beyond it fold back in and do not cancel exactly between the halves; and each half has 3 dB less SNR than the full image, so the network trains on harder inputs than it is used on.

## Exercises

`exercises/ex08_gain_network.py`: write `features`, `gain_loss`, `training_pair` (needs PyTorch).

## Check yourself

1. Why does a noisy target not teach the network to output noise? *(The target's noise is independent of everything in the input, so no function of the input can follow it; the loss is lowest at the clean answer.)*
2. Would Noise2Noise work if both recordings carried the *same* noise? *(No. The network could then lower the loss by passing the noise through.)*
3. Why would the two halves of a recording stop being independent if the noise filled only a quarter of the Doppler axis? *(Band-limited noise is smooth from pulse to pulse, so the even and odd pulses carry almost the same noise.)*
