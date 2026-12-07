import unittest
import numpy as np
import torch
from data import stratified_split, prepare_batch, MEAN, STD
from models import build_model
from engine import confusion_metrics, evaluate


class CoreTests(unittest.TestCase):
    def test_stratified_disjoint_complete_repeatable(self):
        y = np.repeat(np.arange(10), 50)
        a, b = stratified_split(y, 7, 5)
        c, d = stratified_split(y, 7, 5)
        self.assertEqual(len(set(a) & set(b)), 0)
        np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.arange(500))
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        np.testing.assert_array_equal(np.bincount(y[b]), np.full(10, 5))

    def test_preprocessing_is_deterministic_without_augmentation(self):
        x = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
        original = x.clone()
        a = prepare_batch(x, "cpu", False)
        b = prepare_batch(x, "cpu", False)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(x, original))
        expected = (x.float() / 255 - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[None, :, None, None]
        self.assertTrue(torch.allclose(a, expected))

    def test_augmentation_shape_finite_and_no_source_mutation(self):
        x = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
        original = x.clone()
        y = prepare_batch(x, "cpu", True)
        self.assertEqual(tuple(y.shape), (4, 3, 32, 32))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.equal(x, original))

    def test_confusion_orientation_and_class_accuracy(self):
        m = confusion_metrics([0, 0, 1, 1], [0, 1, 1, 1], 2)
        self.assertEqual(m["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(m["accuracy"], 0.75)
        self.assertEqual(m["per_class_accuracy"], [0.5, 1.0])

    def test_models_forward_backward_and_checkpoint(self):
        import tempfile
        from pathlib import Path
        for name in ["baseline", "improved"]:
            model = build_model(name)
            logits = model(torch.randn(2, 3, 32, 32))
            self.assertEqual(tuple(logits.shape), (2, 10))
            torch.nn.functional.cross_entropy(logits, torch.tensor([1, 8])).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            model.eval()
            x = torch.randn(2, 3, 32, 32)
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "weights.pt"
                torch.save(model.state_dict(), path)
                restored = build_model(name).eval()
                restored.load_state_dict(torch.load(path, map_location="cpu"))
                self.assertTrue(torch.equal(model(x), restored(x)))

    def test_evaluate_counts_last_incomplete_batch(self):
        model = build_model("baseline")
        x = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8)
        y = torch.tensor([0, 1, 2, 3, 4])
        r = evaluate(model, (x, y), torch.device("cpu"), 2, True)
        self.assertEqual(r["probabilities"].shape, (5, 10))
        np.testing.assert_allclose(r["probabilities"].sum(1), np.ones(5), atol=1e-6)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
