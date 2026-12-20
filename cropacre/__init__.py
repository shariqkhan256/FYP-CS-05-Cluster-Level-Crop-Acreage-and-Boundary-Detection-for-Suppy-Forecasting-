"""cropacre - Cluster-Level Crop Acreage and Boundary Detection for Supply Forecasting.

FYP prototype (Namal University, industry partner VGreen).

Three modules:
    Module 1  cropacre.boundary  - field boundary delineation + verified area (acres)
    Module 2  cropacre.crop      - crop identification (NDVI + red-edge chlorophyll
                                   indices + optional AlphaEarth embeddings)
    Module 3  cropacre.acreage   - error-adjusted acreage with confidence interval
                                   (Olofsson et al. 2014) + supply signal
Data access lives in cropacre.data; the dashboard is app/dashboard.py.
"""

__version__ = "0.1.0"
