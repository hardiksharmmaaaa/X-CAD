"""One entry point; load only the dependencies required by the chosen workflow."""
import argparse
from importlib import import_module
import sys

COMMANDS = {
    'prepare-stcray': ('stcray', 'Audit local STCray scans and build grouped color manifests'),
    'colorize': ('screenshots', 'Apply a chosen tint to existing 2D viewer images'),
    'project': ('ct_colorization', 'Create projections and false color from 3D CT volumes'),
    'ct': ('ct_projection', 'Inspect a CT volume or generate grayscale projections'),
    'validate': ('materials', 'Check reviewed material masks before training'),
    'train': ('materials', 'Train the material segmentation network'),
    'predict': ('materials', 'Predict region colors using a trained checkpoint'),
    'prepare-colors': ('learned_colors', 'Index original STCray/PIDray color images'),
    'validate-colors': ('learned_colors', 'Audit color targets and dataset splits'),
    'train-colors': ('learned_colors', 'Train U-Net to learn colors from RGB scans'),
    'predict-colors': ('learned_colors', 'Apply learned colors to grayscale images'),
    'evaluate-colors': ('learned_colors', 'Evaluate held-out color reconstruction'),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description='Choose one workflow. All input data lives in Data/; results go in outputs/.',
        epilog='Examples:\n  python run.py colorize\n  python run.py train --help',
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('command', choices=COMMANDS, nargs='?',
                        help='\n'.join(f'{name}: {description}' for name, (_, description) in COMMANDS.items()))
    if not argv or argv[0] in ('-h', '--help'):
        parser.print_help()
        return 0
    command = parser.parse_args(argv[:1]).command
    module_name = COMMANDS[command][0]
    try:
        module = import_module('.' + module_name, __package__)
    except ModuleNotFoundError as exc:
        hint = ('Use the PyTorch environment described in README.md.' if module_name in ('materials', 'learned_colors')
                else 'Install the packages in requirements.txt in your Python environment.')
        print(f'Missing dependency: {exc.name}. {hint}', file=sys.stderr)
        return 2
    arguments = argv if module_name in ('materials', 'learned_colors') else argv[1:]
    return module.main(arguments)
