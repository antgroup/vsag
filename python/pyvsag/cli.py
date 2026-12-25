# Copyright 2024-present the vsag project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Command line entry point: ``pyvsag <command> [args]``."""

import sys

_USAGE = """usage: pyvsag <command> [args]

VSAG command line tools.

commands:
  agent     Serve personal agent memories backed by OSS
  analyze   Diagnose a serialized HGraph index
  eval      Run an eval_performance YAML job
  skill     Locate or print the bundled vsag-usage AI agent skill

options:
  -h, --help     show this help message and exit
  --version      show the pyvsag version and exit

Run 'pyvsag <command> --help' for the options of a command.
"""


def _print_usage(stream):
    stream.write(_USAGE)


def _skill_main(argv, *, prog="pyvsag skill"):
    import argparse

    from . import get_skill_path

    parser = argparse.ArgumentParser(
        prog=prog,
        description="Locate or print the bundled vsag-usage AI agent skill (SKILL.md).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--path",
        action="store_true",
        help="print the directory path containing SKILL.md (default)",
    )
    mode.add_argument(
        "--print",
        dest="print_skill",
        action="store_true",
        help="print the contents of SKILL.md to stdout",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code is None else int(exc.code)
    try:
        skill_dir = get_skill_path()
        if args.print_skill:
            sys.stdout.write((skill_dir / "SKILL.md").read_text(encoding="utf-8"))
        else:
            sys.stdout.write("%s\n" % (skill_dir,))
    except OSError as error:
        sys.stderr.write("%s: %s\n" % (prog, error))
        return 1
    return 0


def main(argv=None):
    """Run a ``pyvsag`` subcommand and return its exit status."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        _print_usage(sys.stderr)
        return 2
    command = arguments[0]
    if command in ("-h", "--help"):
        _print_usage(sys.stdout)
        return 0
    if command == "--version":
        from ._version import __version__

        sys.stdout.write("pyvsag %s\n" % (__version__,))
        return 0
    if command == "agent":
        from .agent._server import main as agent_main

        return agent_main(arguments[1:], prog="pyvsag agent")
    if command == "analyze":
        from .analyze._cli import main as analyze_main

        return analyze_main(arguments[1:], prog="pyvsag analyze", profile="modern")
    if command == "eval":
        from .eval.__main__ import main as eval_main

        return eval_main(arguments[1:], prog="pyvsag eval")
    if command == "skill":
        return _skill_main(arguments[1:], prog="pyvsag skill")
    sys.stderr.write("pyvsag: unknown command %r\n" % (command,))
    _print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
