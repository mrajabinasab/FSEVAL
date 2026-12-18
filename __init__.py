from .fseval import FSEVAL
from .eval import supervised_eval_batch, unsupervised_eval_batch, clustering_accuracy
from .loader import load_dataset
from .map import MAP
from . import algs
from .algs import UNSUPERVISED_METHODS, SUPERVISED_METHODS, ALL_METHODS, RUNTIME_METHODS

__version__ = "1.4.0"

# This defines what is accessible when someone types 'from sdufseval import *'
__all__ = [
    "FSEVAL",
    "supervised_eval_batch",
    "unsupervised_eval_batch",
    "clustering_accuracy",
    "load_dataset",
    "MAP",
    "algs",
    "UNSUPERVISED_METHODS",
    "SUPERVISED_METHODS",
    "ALL_METHODS",
    "RUNTIME_METHODS",
]
