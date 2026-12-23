"""Standalone entry point for Environment 2: Environment Perception & Modeling."""
from ..core.server import run_app


def main(argv=None):
    return run_app(argv, fixed_environment='modeling')


if __name__ == '__main__':
    main()
