"""Compatibility entry point for the original 2029 replay commands."""
import argparse
import _env
from run import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--summarize-only", action="store_true")
    mode.add_argument("--remaining", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        main(["smoke"])
    elif args.summarize_only:
        main(["summarize"])
    elif args.remaining:
        main(["replay", "--suites", "sensitivity", "grading"])
        main(["summarize"])
    else:
        main(["replay"])
