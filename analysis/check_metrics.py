"""Compare class-level tables without reading individual reflections."""
import csv
from pathlib import Path


def metric(name):
    with Path(__file__).with_name(name + "_results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {row["class"]: float(row["overall"]) for row in rows}
    if not values or len(values) != len(rows):
        raise ValueError(f"Check class labels in {name}")
    return values


mae, qwk = metric("mae"), metric("qwk")
if mae.keys() != qwk.keys():
    raise ValueError("Class sets differ")
for group in sorted(mae):
    print(f"{group}  MAE {mae[group]:.4f}  QWK {qwk[group]:.4f}")
