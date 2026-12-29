from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST

from digit_classifier import DigitClassifier

dataset = MNIST(
    root=Path(__file__).resolve().parent / "data",
    train=True,
    download=True,
)
rng = np.random.default_rng()
mnist_image, label = dataset[int(rng.integers(len(dataset)))]
image = np.asarray(mnist_image, dtype=np.uint8)[..., np.newaxis]

classifier = DigitClassifier("rand")

digit = classifier.predict(image)
print(f"Predicted digit: {digit}")

plt.imshow(image[:, :, 0], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
plt.title(f"MNIST sample (true: {label}, predicted: {digit})")
plt.axis("off")
plt.savefig(Path(__file__).resolve().parent / "prediction.png")
plt.close()
print("Saved prediction image: prediction.png")