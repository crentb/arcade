# Lesson 6: Figures that follow the rules

**You will be able to:** draw a line plot and a pair of radar images that follow the project's figure rules, and say what each rule is for.

**Read first:** `arcade_isar/plotting.py`.

## The rules

1. **No text above a plot.** No titles. What a panel shows is said in the caption, where there is room to say it properly.
2. **No grid, no grey.** Every line is either data or an axis. All text is black.
3. **Type legible at the displayed size.** Figures are drawn at the width they are shown (7 inches for a full-width figure), so 9.5 point type in the script is 9.5 point type on the page.
4. **A bold letter in each panel's upper-left corner**, on a white box when the panel is an image. The caption refers to panels by letter.
5. **Colours that everyone can tell apart.** Lines use the Okabe-Ito set; images use the "magma" colour map, in which equal steps in dB look like equal steps in brightness.
6. **Axis labels carry the quantity and its unit**: "Doppler (kHz)", "Power (dBm)".
7. **Panels that are to be compared share one colour scale.**
8. **The file records its author** in its metadata.

`plotting.py` sets rules 2, 3 and 5 for every figure the moment it is imported (`plt.rcParams.update(STYLE)`), so a script cannot forget them. Rules 1, 4, 6 and 7 are choices you make in each script, with helpers.

## Try it

```python
import numpy as np
import matplotlib.pyplot as plt
from arcade_isar import plotting as ap          # importing it applies the style

fig, ax = plt.subplots(figsize=(ap.FULL_WIDTH / 2, 2.6), constrained_layout=True)
pulses = np.arange(1200)
ax.plot(pulses, np.hamming(1200), color=ap.BLUE, label="Target signal")
ax.plot(pulses, np.ones(1200), color=ap.VERMILLION, label="Noise")
ax.set_xlabel("Pulse number")
ax.set_ylabel("Relative amplitude")
ax.legend()
ap.letter(ax, "a")
ap.save(fig, "envelope.png")                    # writes the file with the author in its metadata
```

## In the code

- **Block 1, `STYLE`**: read it line by line. `axes.spines.top/right: False` removes the box so a plot keeps only its left and bottom axes. `legend.frameon: False` removes the legend's box.
- **Block 2**: the eight Okabe-Ito colours by name. Use the names, never raw colour codes, in scripts.
- **Block 3**: `letter`, `frame`, `colorbar`.
- **Block 4, `show_image`**: draws a range-Doppler image in dBm with physical axes. Two details matter: `origin="upper"` with the range extent 0 to 20 m puts row 0 (the far edge) at the top, and `vmin`/`vmax` are arguments, so the caller decides the colour scale and can keep it the same across panels.
- **`label_image`** hides the tick numbers of inner panels with `tick_params`. Clearing the tick labels themselves would blank every panel that shares the axis; that bug appeared while this project was written.

## Exercises

`exercises/ex06_figures.py`: write `envelope_figure` and `image_figure`. The checker opens the figure you return and inspects it: number of panels, labels, letters, shared colour scale, no titles, no grid.

## Check yourself

1. Why draw at the displayed size instead of drawing large and shrinking? *(Shrinking shrinks the type too; text that was readable at 14 inches is not at 7.)*
2. Two panels show the same scene before and after denoising, each with its own automatic colour scale. What is wrong? *(The eye compares colours; with different scales equal colours mean different powers.)*
3. Why is "jet" (blue to red through green and yellow) a poor colour map for these images? *(Its brightness does not rise steadily, so it draws edges where the data have none, and it fails for common forms of colour blindness.)*
