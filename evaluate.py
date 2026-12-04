"""Evaluate a trained checkpoint.

    python evaluate.py --checkpoint runs/<run>/final.pt --episodes 20 [--render]
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--render", action="store_true")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # TODO(day1): load checkpoint + its config, build env, run deterministic (argmax)
    #             episodes, print mean +/- std return
    raise NotImplementedError("TODO(day1)")


if __name__ == "__main__":
    main()
