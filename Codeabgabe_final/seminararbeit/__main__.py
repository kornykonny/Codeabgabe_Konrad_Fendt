"""Reproduce the seminar paper from the bundled data and bootstrap checkpoints."""

import argparse
import os

from seminararbeit.ablauf import export, reproduce


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    full_run = commands.add_parser('reproduce', help='Run the offline analysis and export its outputs')
    full_run.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1),
                          help='Maximum number of worker processes')
    exports = commands.add_parser('export', help='Export tables and figures after a completed analysis')
    for command in (full_run, exports):
        command.add_argument('--figure-format', choices=('svg', 'pdf'), default='svg',
                             help='Figure file format (default: svg)')
    args = parser.parse_args(argv)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if args.command == 'reproduce':
        if args.workers < 1:
            full_run.error('--workers must be at least 1')
        reproduce(args.workers)
    export(args.figure_format)


if __name__ == '__main__':
    main()
