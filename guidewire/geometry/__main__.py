"""One command for the wire-vessel geometry pipeline.

    python -m guidewire.geometry extract --split-position 0 --output-dir DIR
    python -m guidewire.geometry train --cache-dir DIR --output-dir OUT [arm options]
    python -m guidewire.geometry arms

``extract`` and ``train`` take the same options as ``guidewire.geometry.extract``
and ``guidewire.geometry.train``; add ``--help`` after either for the full list.
``arms`` prints the preset configurations and the geometry channel names.
"""

import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command, rest = (argv[0], argv[1:]) if argv else (None, [])
    if command == "extract":
        from guidewire.geometry.extract import main as run
    elif command == "train":
        from guidewire.geometry.train import main as run
    elif command == "arms":
        from guidewire.geometry.train import main as run
        rest = ["--list-arms"]
    else:
        print(__doc__.strip())
        raise SystemExit(0 if command in ("-h", "--help") else 2)
    run(rest)


if __name__ == "__main__":
    main()
