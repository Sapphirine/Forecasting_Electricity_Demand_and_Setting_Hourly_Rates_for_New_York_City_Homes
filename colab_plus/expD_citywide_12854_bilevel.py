"""Run the two-stage citywide Stackelberg and group tariff economics studies."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/colab_plus/expD_citywide_bilevel')
    parser.add_argument('--ramp-regularized', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    common = ['--device', args.device] + (['--check'] if args.check else [])
    def run(module, options):
        subprocess.run([sys.executable, '-m', 'src.' + module, *common, *options], cwd=ROOT, check=True)

    if args.ramp_regularized:
        run('tariff_economics', ['--ramp-regularized', '--output', str(args.output/'ramp_regularized')])
        return
    run('citywide_bilevel', ['--output', str(args.output)] + (['--smoke'] if args.smoke else []))
    if not args.smoke:
        run('tariff_economics', ['--selection-dir', str(args.output), '--output',
                                 str(args.output / 'tariff_economics')])


if __name__ == '__main__':
    main()
