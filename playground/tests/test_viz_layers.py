import numpy as np
import pytest

from viz_layers import render

BOX = {"box_id": "000415_b00", "xmin": 10, "ymin": 10, "xmax": 20, "ymax": 30}


def test_fill_changes_only_pixels_inside_boxes():
    img = np.asarray(render(np.full((64, 96), 100, np.uint8), [BOX], {"fill"}))
    assert (img[0, 0] == 100).all() and not (img[15, 15] == 100).all() and img.shape == (64, 96, 3)
    assert (img[30, 15] == 100).all() and (img[15, 20] == 100).all()  # exclusive max


def test_outline_leaves_box_interior_unchanged():
    box = {"box_id": "x_b00", "xmin": 10, "ymin": 10, "xmax": 40, "ymax": 40}
    img = np.asarray(render(np.full((64, 96), 100, np.uint8), [box], {"outline"}))
    assert (img[25, 25] == 100).all() and not (img[10, 25] == 100).all()


def test_labels_draw_near_the_box():
    img = np.asarray(render(np.full((64, 96), 100, np.uint8), [{**BOX, "xmin": 30, "ymin": 30, "xmax": 50, "ymax": 50}],
                            {"labels"}))
    assert not (img[18:30, 30:60] == 100).all() and (img[55:, :] == 100).all()


def test_pred_layer_paints_predicted_pixels():
    pred = np.zeros((32, 32), np.uint8)
    pred[5:8, 5:8] = 200
    pred[20, 20] = 127  # below ceil(0.5 * 255) = 128
    img = np.asarray(render(np.full((32, 32), 100, np.uint8), [], {"pred"}, pred_u8=pred))
    assert not (img[6, 6] == 100).all() and (img[20, 20] == 100).all()


def test_pred_layer_requires_a_prediction():
    with pytest.raises(ValueError, match="--run"):
        render(np.zeros((32, 32), np.uint8), [], {"pred"})
