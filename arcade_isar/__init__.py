"""
ARCADE - Automotive Radar Classification And DEnoising.

Author: Cameron Renteria

Purpose
-------
Tools for radar images of road vehicles (the kind called inverse synthetic aperture
radar images, because the vehicle's own turning motion supplies the change of viewing
angle that sharpens the picture): reading the complex range-Doppler data, measuring and
raising the signal-to-noise ratio with classical and learned methods, and recognizing
the vehicle and its maneuver.

Why this exists
---------------
One tested package behind every number and figure of the project, so each analysis
script is a short, readable sequence of calls.

Contents
--------
radar                 radar parameters of the data set and the axes they imply
dataset               index and read the published zip archives without unpacking them
imaging               transforms between the image and the pulses, weights, looks
metrics               noise floor, signal-to-noise ratio and measures of image quality
enhance               classical methods that raise the signal-to-noise ratio
autofocus             phase errors across the pulses and two ways to remove them
simulate              a small point-scatterer simulator with known ground truth
features              measurements and compact pictures for recognition
drives                the time course of a drive's measurements, for maneuver recognition
self_organizing_map   a self-organizing map in NumPy
splits                training and test splits that keep whole drives together
cache                 a compact copy on disk of selected images
plotting              the figure style shared by every figure
learning              the neural networks (imported only when used; needs PyTorch)
lessons               the checker behind the exercises in docs/lessons
command_line          the `arcade-isar` command
"""

__version__ = "0.1.0"
__author__ = "Cameron Renteria"

__all__ = ["__version__", "__author__"]
