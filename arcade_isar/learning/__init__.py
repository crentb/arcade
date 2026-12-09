"""
arcade_isar.learning - the neural networks of the project.

Author: Cameron Renteria

These modules need PyTorch (install with `pip install "arcade-isar[ml]"`).

denoiser    a small U-Net that predicts, for every pixel, a gain between 0 and 1; it
            can be trained with clean targets, with noisy targets, or from the two
            interleaved halves of the pulses of single recordings
classifier  a small convolutional network that labels a compact radar picture
            (which vehicle, or which maneuver)
"""
