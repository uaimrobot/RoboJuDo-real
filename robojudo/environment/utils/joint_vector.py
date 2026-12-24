"""A per-joint setting given by joint name ({joint name: value}) as a vector in the env's joint order."""

import numpy as np


def joint_vector(joint_names, values, what):
    """{joint name: value} -> float32 array in joint_names' order, 0 for the joints not named; None when values is empty or None.
    Raises on a name that is not one of joint_names (a typo must not silently do nothing)."""
    if not values:
        return None
    names = list(joint_names)
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise ValueError(f"{what}: no such joints {unknown}")
    out = np.zeros(len(names), dtype=np.float32)
    for n, v in values.items():
        out[names.index(n)] = float(v)
    return out
