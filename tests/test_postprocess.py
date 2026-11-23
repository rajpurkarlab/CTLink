"""CPU tests: python -m pytest tests"""
import numpy as np
from ctlink.postprocess import parse_location, postprocess, remove_small


def test_parse_location():
    assert parse_location("Nodular opacities in the middle lobe of the right lung") == {"RML"}
    assert parse_location("Paraseptal emphysema in both lung apices") == {"LUL", "RUL"}
    assert parse_location("Linear atelectasis in the lingula") == {"LUL"}
    assert parse_location("Pleural effusion on the right") == {"RUL", "RML", "RLL"}
    assert parse_location("Multiple subcentimeter nodules") is None


def test_remove_small():
    m = np.zeros((20, 20, 20), np.uint8); m[1:3, 1:3, 1:3] = 1; m[10:16, 10:16, 10:16] = 1
    out = remove_small(m, 50)
    assert out[1, 1, 1] == 0 and out[12, 12, 12] == 1


def test_lobe_restriction():
    ts = np.zeros((20, 20, 20), np.uint8); ts[:, :, :10] = 12; ts[:, :, 10:] = 10     # right upper | left upper
    probs = np.full((1, 20, 20, 20), 255, np.uint8)
    out = postprocess(probs, ["Opacity in the left upper lobe"], ["2b"], ts, preset="single", dilate=0, min_size=0)
    assert out[0, :, :, 10:].all() and not out[0, :, :, :10].any()
