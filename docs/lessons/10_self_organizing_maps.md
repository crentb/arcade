# Lesson 10: Self-organizing maps

**You will be able to:** explain how a self-organizing map is trained, write one training step, and read the three pictures a trained map gives.

**Read first:** `arcade_isar/som.py`; `scripts/08_self_organizing_map.py`.

## The idea

Each image is described by about forty measurements (Lesson 9): a point in a forty-dimensional space that nobody can look at. A self-organizing map (SOM) lays those points out on a flat grid so that **similar images land on the same or neighbouring nodes**. It needs no labels, so what it shows is how the data organize *themselves*.

**The map.** A grid of nodes, say 14 by 20. Each node holds a **weight vector**: one value per measurement, a "typical image" for that node.

**Training**, repeated for a few dozen rounds:

1. **Find winners.** For every sample, find the node whose weight vector is closest. That node is the sample's best-matching node.
2. **Spread the pull.** A sample pulls its winning node strongly and the nodes around it more weakly: a bell-shaped **neighbourhood** on the grid, `exp(-d^2 / (2 sigma^2))`, where d is the distance on the grid.
3. **Move every node** to the weighted average of all samples, weighted by how strongly each one pulls it.

The neighbourhood is what makes the map ordered: neighbours are pulled by the same samples, so they end up similar. Its width `sigma` starts large (the whole map moves together and takes the broad shape of the data) and shrinks to under one node (each node settles on its own samples).

**Reading a trained map.**

- **Hit and class maps**: colour each node by the label most of its samples carry. If a label forms solid regions, the measurements separate it. If labels are mixed everywhere, they do not.
- **U-matrix**: for each node, the average distance in measurement space to its grid neighbours. Ridges of high values are borders between groups.
- **Component planes**: one picture per measurement, showing its value across the map. A plane that changes exactly where a class border runs tells you that measurement drives the separation.

Two quality numbers: **quantization error** (average distance from a sample to its node: how closely the map fits) and **topographic error** (how often a sample's two closest nodes are not neighbours: how well the map keeps neighbourhoods).

## Try it

```python
import numpy as np
from arcade_isar.self_organizing_map import SelfOrganizingMap, standardize

rng = np.random.default_rng(0)
centres = np.zeros((3, 6))
centres[0, 0] = centres[1, 1] = centres[2, 2] = 8.0
x = np.vstack([c + rng.normal(size=(200, 6)) for c in centres])     # three groups of 200 points
labels = np.repeat(["a", "b", "c"], 200)

z, mean, std = standardize(x)              # every measurement on the same scale first
som = SelfOrganizingMap(8, 10).fit(z, epochs=30)
print(som.history[0], som.history[-1])     # 1.613 0.856   the fit improves
print(som.topographic_error(z))            # 0.058

majority, purity, classes = som.class_map(z, labels)
for row in majority:
    print(" ".join("abc"[k] if k >= 0 else "." for k in row))
```

```
b b b b b b b a a a
b b b b b b . a a a
b b b b b . a a a a
b b b . . c a a a a
b c . c c c . a a a
c c c c c c . a a a
c c c c c c . a a a
c c c c c c . a a a
```

Three solid regions with empty nodes (dots) along the borders, found without ever showing the map a label.

## In the code

- **`standardize`**: without it the measurement with the largest numbers would dominate every distance.
- **`_initialize`**: the weights start on the plane of the data's two main directions of variation (its first two principal components). This makes training repeatable: the same data always give the same map.
- **`fit`**: the three steps above in six lines. `np.add.at(sums, best, x)` adds each sample to the running sum of its winning node; `h @ sums` then spreads those sums over the neighbourhood. This is the **batch** form of the algorithm: every node is updated once per round from all samples, with no learning rate to tune.
- **`u_matrix`**, **`class_map`**, **`topographic_error`**: the readings.

## Exercises

`exercises/ex10_self_organizing_map.py`: write `nearest_node`, `neighbourhood`, `batch_update`: one full training round.

## Check yourself

1. What would the map look like if sigma stayed large to the end? *(All nodes nearly alike, near the overall mean: ordered but unable to tell samples apart.)*
2. And if sigma were tiny from the start? *(Each node would fit its own samples with no regard for its neighbours: a good fit, but no order on the grid, so the pictures would mean nothing.)*
3. A component plane is the same colour everywhere. What does that say about its measurement? *(It does not vary across the kinds of image the map separates: it carries no information for this map.)*
