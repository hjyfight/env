"""Standalone entry point for Environment 1: Multi-Source Perception Fusion."""
from ..core.server import run_app


def main(argv=None):
    return run_app(argv, fixed_environment='fusion')


if __name__ == '__main__':
    main()
