"""Classify a chronological image sequence with the current manuscript prompt."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from model_api import PROVIDERS, classify, encode_image

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True, nargs='+', type=Path)
    parser.add_argument('--dates', required=True, nargs='+', help='Known capture dates, one per image')
    parser.add_argument('--phases', nargs='+', choices=['pre', 'post'])
    parser.add_argument('--provider', choices=PROVIDERS, default='qwen')
    parser.add_argument('--model', required=True, help='Exact API model identifier')
    parser.add_argument('--base-url')
    args = parser.parse_args()
    if not 2 <= len(args.images) <= 8 or len(args.dates) != len(args.images):
        parser.error('Supply two to eight images and one capture date for each image')
    phases = args.phases or (['pre', 'post'] if len(args.images) == 2 else [])
    if len(phases) != len(args.images) or set(phases) != {'pre', 'post'}:
        parser.error('Supply one --phases value per image, including both pre and post')
    if args.dates != sorted(args.dates):
        parser.error('Images and dates must be in chronological order')
    for path in args.images:
        if not path.is_file():
            raise FileNotFoundError(path)
    key = os.environ.get(PROVIDERS[args.provider][0], '')
    if args.provider != 'qwen' and not key:
        parser.error('Set ' + PROVIDERS[args.provider][0])
    rows = [{'capture_date': date, 'phase': phase} for date, phase in zip(args.dates, phases)]
    result, _ = classify(args.provider, args.model, rows, [encode_image(p) for p in args.images], key, args.base_url)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
