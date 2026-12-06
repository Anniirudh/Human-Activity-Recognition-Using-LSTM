
import argparse
import subprocess
import sys

parser = argparse.ArgumentParser(
    description="Human Activity Recognition using LSTM"
)

parser.add_argument(
    "task",
    choices=["train", "evaluate", "predict"]
)

parser.add_argument(
    "--index",
    type=int,
    default=0
)

args = parser.parse_args()

command = [
    sys.executable,
    "-m",
    f"src.{args.task}"
]

if args.task == "predict":
    command.extend(["--index", str(args.index)])

subprocess.run(command, check=True)
