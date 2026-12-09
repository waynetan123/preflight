"""The evaluation: expand the action dataset templates into data points, and (later) label and score them.

    python -m preflight.eval.generate              # datasets/templates/*.yaml -> datasets/points/*.yaml
    python -m preflight.eval.show <point id>       # an MP4 of one data point, for a check by eye

These modules build the scenes with the builders in scenes/, so they run only from a clone of the repo.
"""
