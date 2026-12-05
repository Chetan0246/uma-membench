"""UMA-MemBench analysis layer.

    python -m uma_membench summary results/
    python -m uma_membench verify  results/
    python -m uma_membench plot    results/ --metric bandwidth_gbps --out plot.png
"""

from .io import Experiment, is_complete, iter_experiments, load_all, load_experiment

__all__ = [
    "Experiment",
    "is_complete",
    "iter_experiments",
    "load_all",
    "load_experiment",
]

__version__ = "0.1.0"
