"""Run the experiment from the 21 saved poses and the separate audit pose."""
import subprocess
import sys

from utils.clips import ROOT


if __name__ == "__main__":
    for name in ("p1_2_post_processing", "p2_create_dataset", "p3_train_mlp",
                 "p4_predict", "focus", "compare", "visualize"):
        print(f"\n--- {name} ---", flush=True)
        subprocess.run([sys.executable, "-m", f"scripts.{name}"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                   cwd=ROOT, check=True)
