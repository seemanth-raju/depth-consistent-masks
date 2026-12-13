"""DC-Mask: depth-consistent object masks for box-supervised depth losses."""
from .masks import band_width, object_mask, weight_map, weighted_l1

__all__ = ["band_width", "object_mask", "weight_map", "weighted_l1"]
__version__ = "1.0.0"
