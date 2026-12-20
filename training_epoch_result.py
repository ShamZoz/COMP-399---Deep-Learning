import pandas as pd
import matplotlib.pyplot as plt

results = {
    "Epoch": list(range(1, 11)),
    "Training_Loss": [
        0.6946, 0.6930, 0.6927, 0.6924, 0.6923,
        0.6918, 0.6915, 0.6914, 0.6912, 0.6908
    ],
    "Validation_Loss": [
        0.6928, 0.6922, 0.6928, 0.6923, 0.6922,
        0.6925, 0.6928, 0.6929, 0.6931, 0.6934
    ],
    "Validation_Accuracy": [
        52.03, 52.05, 51.89, 52.21, 52.46,
        51.77, 52.21, 52.10, 52.33, 51.73
    ]
}

df = pd.DataFrame(results)

df.to_csv("transformer_training_results.csv", index=False)
df = pd.read_csv("transformer_training_results.csv")

plt.plot(
    df["Epoch"],
    df["Validation_Accuracy"],
    marker="o",
    label="Transformer"
)

plt.axhline(
    y=52.0256,
    linestyle="--",
    label="Majority Class Baseline"
)

plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy (%)")
plt.title("Transformer Validation Accuracy by Epoch")
plt.xticks(range(1, 11))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("transformer_accuracy.png", dpi=300)
plt.show()