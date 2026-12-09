"""Hazen quantiles and load groups with fixed cutoffs."""
import numpy as np


# Use Hazen interpolation for load cutoffs, following the original MATLAB convention (Section 4.1).
def matlab_quantile(values, probabilities, axis=None):
    """MATLAB pre-2025 exact/default: sorted positions (k-0.5)/n."""
    return np.quantile(values, probabilities, axis=axis, method='hazen')


# Assign the lower cutoff to the middle group and the upper cutoff to the high group (Section 4.1).
def load_groups(load, cuts):
    return np.searchsorted(np.asarray(cuts), np.asarray(load), side='right')
