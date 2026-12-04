"""Data pipeline.

    sources/  ->  store (raw)  ->  cleaning  ->  store (clean)  ->  panel
       |                                             |
    universe (point-in-time index membership) -------+--> eligibility mask

Every layer is a pure function of the layer before it plus config, so any clean
dataset can be rebuilt from the immutable raw layer.
"""
