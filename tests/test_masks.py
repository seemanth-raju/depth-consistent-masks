"""Minimal tests for dcmask: run with `python -m pytest tests` from the repository root."""
import torch

from dcmask import object_mask, weight_map, weighted_l1


def scene():
    """A 10 m car (rows 40-79, cols 40-99) inside its box, a 40 m background around it, and a 6 m occluder
    covering the box's right edge (cols 90-109) with its own box."""
    d = torch.full((120, 160), 40.0)
    d[40:80, 40:100] = 10.0 + 0.05 * torch.arange(60).float()   # car surface, slight depth slope
    d[30:90, 90:110] = 6.0                                       # occluder in front
    d[:20] = 0.0                                                  # no ground truth (sky)
    car_box, occ_box = (30, 30, 109, 89), (90, 30, 109, 89)
    return d, [car_box, occ_box]


def test_mask_keeps_object_and_rejects_background():
    d, boxes = scene()
    for band in ("mad", "fixed"):
        m = object_mask(d, boxes[:1], band=band)
        assert m[50, 60] and m[70, 80], band                       # car pixels kept
        assert not m[35, 35], band                                 # background inside the car box rejected
    # the fixed band also rejects the nearby occluder; the MAD band, widened by this heavily contaminated box,
    # keeps it (as in the paper: MAD rejects fewer occluder pixels but keeps more of the object)
    assert not object_mask(d, boxes[:1], band="fixed")[50, 100]


def test_occluder_kept_through_its_own_box():
    d, boxes = scene()
    m = object_mask(d, boxes, band="mad")
    assert m[50, 100] and m[50, 60] and not m[35, 35]


def test_beta_equal_alpha_is_box_weighting():
    d, boxes = scene()
    w_box = 1.0 + 4.0 * object_mask(d, boxes, band="box").float()
    assert torch.equal(weight_map(d, boxes, alpha=5.0, beta=5.0), w_box)


def test_weighted_l1_is_normalised():
    gt = torch.tensor([[1.0, 2.0, 0.0]])
    pred = torch.tensor([[2.0, 2.0, 9.0]])
    w = torch.tensor([[5.0, 1.0, 1.0]])
    assert abs(float(weighted_l1(pred, gt, w)) - 5.0 / 6.0) < 1e-6   # invalid (gt=0) pixel ignored
