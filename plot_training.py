import sys
import csv
from pathlib import Path

import matplotlib.pyplot as plt

def main(path):
    path = Path(path)
    gen = []
    best = []
    avg = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            gen.append(int(row["gen"]))
            if row["best_fitness"] != "nan":
                best.append(float(row["best_fitness"]))
            else:
                best.append(None)
            if row["avg_fitness"] != "nan":
                avg.append(float(row["avg_fitness"]))
            else:
                avg.append(None)

    # Plot
    plt.figure()
    plt.plot(gen, best, label="Best fitness")
    plt.plot(gen, avg, label="Average fitness")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.title("NEAT training")
    plt.legend()
    plt.tight_layout()

    out_png = path.with_suffix(".png")
    plt.savefig(out_png, dpi=150)
    plt.show()
    print(f"Saved plot to: {out_png}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_training.py path/to/neat_training.csv")
        raise SystemExit(2)
    main(sys.argv[1])
