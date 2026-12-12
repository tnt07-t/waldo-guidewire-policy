"""Run the dual-detector ADVANCE/RETRACT pipeline.

    python -m guidewire.pipeline --wire-detector heuristic ...
    python -m guidewire.pipeline --wire-detector nnunet --nnunet-model PATH ...
    python -m guidewire.pipeline --compare --nnunet-model PATH ...
"""

from guidewire.pipeline.evaluate import main


if __name__ == "__main__":
    main()
