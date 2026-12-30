"""Command line of the codec: ``python -m tscodec encode | decode | info``."""

import argparse
import json
import time
from pathlib import Path

from .codec import decode, encode, read_header
from .model import load_model, save_model


def main():
    parser = argparse.ArgumentParser(prog="tscodec", description="Post-training codec for Triangle Splatting")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("encode", help="compress a trained model")
    command.add_argument("model", type=Path, help="point_cloud_state_dict.pt, or the output folder of the training")
    command.add_argument("file", type=Path, help="compressed file to write")
    command.add_argument("--step", type=float, default=0.15, help="quantization step of the appearance (default: 0.15)")
    command.add_argument("--bits", type=int, default=16, help="bits per vertex coordinate (default: 16)")
    command = commands.add_parser("decode", help="write a checkpoint that the original renderer loads")
    command.add_argument("file", type=Path)
    command.add_argument("model", type=Path, help="checkpoint (.pt) or model folder to write")
    command = commands.add_parser("info", help="print the header of a compressed file")
    command.add_argument("file", type=Path)
    args = parser.parse_args()

    if args.command == "info":
        print(json.dumps(read_header(args.file.read_bytes()), indent=2))
    elif args.command == "encode":
        model = load_model(args.model)
        started = time.perf_counter()
        data = encode(model, args.step, args.bits)
        seconds = time.perf_counter() - started
        args.file.parent.mkdir(parents=True, exist_ok=True)
        args.file.write_bytes(data)
        print(f"{len(model):,} triangles, {model.nbytes / 2**20:.2f} MiB to {len(data) / 2**20:.2f} MiB ({model.nbytes / len(data):.2f}x) in {seconds:.1f} s")
    else:
        started = time.perf_counter()
        model = decode(args.file.read_bytes())
        seconds = time.perf_counter() - started
        print(f"{len(model):,} triangles decoded in {seconds:.1f} s, written to {save_model(model, args.model)}")


if __name__ == "__main__":
    main()
