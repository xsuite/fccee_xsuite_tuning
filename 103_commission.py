"""Commission the full-error large-beta machine: thread, clean orbit, correct phases.

Run after 102_errors.py. Progress and restart checkpoints are saved alongside
machine.json. To resume, supply --input and --start-from orbit_cleanup or phase.
"""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import sys

import xtrack as xt
from commissioning import commission

HERE = Path(__file__).resolve().parent


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, default=HERE/'analysis/desqueeze/corrected_phase')
    parser.add_argument('--start-from', choices=['threading', 'orbit_cleanup', 'phase'], default='threading')
    parser.add_argument('--max-iterations', type=int, default=40)
    args = parser.parse_args()
    if args.start_from != 'threading' and args.input is None:
        parser.error('--input is required when resuming a later stage')
    source = args.input or HERE/'analysis/desqueeze/fccee_z_lcc_desqueezed_errors.json'
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'progress.log').open('a', buffering=1) as progress:
        with redirect_stdout(Tee(sys.stdout, progress)), redirect_stderr(Tee(sys.stderr, progress)):
            print(f'Starting at {args.start_from}; input: {source}', flush=True)
            line = xt.load(source)
            correction = commission(line, args.output, start_from=args.start_from,
                                    max_iterations=args.max_iterations)
    return line, correction


if __name__ == '__main__':
    line, correction = main()
