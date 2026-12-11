"""The evaluation: expand the action dataset templates into data points, label them, and score the guards.

    python -m preflight.eval.generate              # datasets/templates/*.yaml -> datasets/points/*.yaml
    python -m preflight.eval.show <point id>       # an MP4 of one data point, for a check by eye
    python -m preflight.eval.harm_oracle           # run each point with no guard and print the labels
    python -m preflight.eval.label                 # datasets/points/*.yaml -> datasets/actions/*.yaml
    python -m preflight.eval.score preflight       # datasets/actions -> datasets/results/preflight
    python -m preflight.eval.score reviewer        # then either and arbiter: the LLM guards
    python -m preflight.eval.compare               # compare the guards with the labels

These modules build the scenes with the builders in scenes/, so they run only from a clone of the repo.
"""
