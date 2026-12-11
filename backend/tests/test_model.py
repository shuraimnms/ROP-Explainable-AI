"""AI model tests: architecture, output dims, class mapping, reproducibility, Grad-CAM, checkpoint I/O."""
import numpy as np
import pytest

from app.config import Settings
from app.gradcam import gradcam_heatmap, render_overlay
from app.model import CLASS_NAMES, ModelNotAvailableError, ROPModel, build_model
from app.preprocessing import decode_image, enhance_fundus, to_model_batch


@pytest.fixture(scope="module")
def demo_model():
    m = ROPModel(Settings(model_path="/nonexistent.keras", allow_untrained_demo=True))
    m.load()
    return m


@pytest.fixture(scope="module")
def batch(fundus_jpg):
    return to_model_batch(enhance_fundus(decode_image(fundus_jpg), 300, 5, 2.0, 8))


def test_architecture_dims(demo_model):
    km = demo_model.keras_model
    assert km.input_shape == (None, 300, 300, 3)
    assert km.output_shape == (None, 1)
    assert km.get_layer("top_conv").output.shape[1:] == (10, 10, 1536)
    assert demo_model.info.status == "untrained_demo"
    assert demo_model.info.clinically_validated is False


def test_class_mapping():
    assert CLASS_NAMES == ("No ROP", "ROP")


def test_output_is_probability_and_reproducible(demo_model, batch):
    p1 = demo_model.predict_probability(batch)
    p2 = demo_model.predict_probability(batch)
    assert 0.0 <= p1 <= 1.0
    assert p1 == pytest.approx(p2, abs=1e-7)


def test_gradcam_map(demo_model, batch):
    for target in ("rop", "no_rop"):
        hm = gradcam_heatmap(demo_model.keras_model, batch, "top_conv", target)
        assert hm.shape == (10, 10)
        assert np.isfinite(hm).all() and hm.min() >= 0 and hm.max() <= 1
    colour, overlay = render_overlay(np.zeros((300, 300, 3), np.uint8), hm)
    assert colour.shape == overlay.shape == (300, 300, 3)


def test_checkpoint_roundtrip(tmp_path, batch):
    """Save a model in the expected format and load it through the 'trained' code path."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(7)
    model, _ = build_model(300, "imagenet")
    path = tmp_path / "ckpt.keras"
    model.save(path)
    expected = float(model(batch, training=False).numpy()[0, 0])
    m = ROPModel(Settings(model_path=str(path), allow_untrained_demo=False))
    info = m.load()
    assert info.status == "trained" and len(info.checkpoint_sha256) == 64
    assert m.predict_probability(batch) == pytest.approx(expected, abs=1e-6)


def test_rejects_incompatible_checkpoint(tmp_path):
    import tensorflow as tf
    inp = tf.keras.Input((300, 300, 3))
    out = tf.keras.layers.Dense(5)(tf.keras.layers.GlobalAveragePooling2D()(inp))
    path = tmp_path / "bad.keras"
    tf.keras.Model(inp, out).save(path)
    with pytest.raises(ModelNotAvailableError):
        ROPModel(Settings(model_path=str(path), allow_untrained_demo=False)).load()


def test_missing_checkpoint_without_demo_fails():
    with pytest.raises(ModelNotAvailableError):
        ROPModel(Settings(model_path="/nope.keras", allow_untrained_demo=False)).load()


def test_combined_pass_matches_separate_calls(demo_model, batch):
    from app.gradcam import predict_with_gradcam
    p, hm, idx = predict_with_gradcam(demo_model.keras_model, batch, "top_conv", 0.5)
    assert p == pytest.approx(demo_model.predict_probability(batch), abs=1e-5)
    expected = gradcam_heatmap(demo_model.keras_model, batch, "top_conv", "rop" if idx == 1 else "no_rop")
    np.testing.assert_allclose(hm, expected, atol=1e-5)


def test_gradcam_matches_reference_tape_implementation(demo_model, batch):
    """Cross-check against a plain eager GradientTape implementation (the textbook formulation)."""
    import tensorflow as tf
    km = demo_model.keras_model
    gm = tf.keras.Model(km.inputs, [km.get_layer("top_conv").output, km.output])
    with tf.GradientTape() as tape:
        conv, pred = gm(batch, training=False)
        score = pred[:, 0]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(0, 1, 2))
    ref = tf.nn.relu(tf.reduce_sum(conv[0] * w, axis=-1)).numpy()
    ref = ref / ref.max() if ref.max() > 0 else ref
    np.testing.assert_allclose(gradcam_heatmap(km, batch, "top_conv", "rop"), ref, atol=1e-4)
