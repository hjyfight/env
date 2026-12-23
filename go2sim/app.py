"""Compatibility entry point; see go2sim.fusion_env.app and go2sim.modeling_env.app."""
from .core.server import Shared, make_handler, parse_args, run_app as main

__all__ = ['Shared', 'make_handler', 'parse_args', 'main']

if __name__ == '__main__':
    main()
