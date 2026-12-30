"""stats() of chain.py without its table."""
import numpy as np
from scipy import signal
from bright import hnr, f0_of, RATE, HOP
src = open('runs/bench/run/chain.py').read(); exec(src[src.index('SOS = {'):src.index("print(f'{\"\":36s}'")])
