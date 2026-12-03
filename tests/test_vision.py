import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi import FastAPI
import httpx
from PIL import Image

from api.routes.disease_vision import router
from models.disease_vision.inference import UnifiedVisionService, abstain
from models.disease_vision.local_artifact import LABELS_FILE, MANIFEST_FILE, MODEL_FILE, read_bundle, write_provenance


class ClassifierTests(unittest.TestCase):
    def test_no_selected_bundle_abstains(self):
        with patch("config.VISION_MODEL_DIR", ""):
            result = UnifiedVisionService().predict(b"image", crop="Walnut")
        self.assertEqual(result["reason"], "classifier_unavailable")

    def test_missing_model_abstains_without_a_score(self):
        service = UnifiedVisionService()
        with patch.object(service, "_init_tf", return_value=None):
            result = service.predict(b"image")
        self.assertEqual(result, abstain("classifier_unavailable"))
        self.assertEqual(result["all_probabilities"], [])
        self.assertIsNone(result["confidence_score"])

    def test_bad_model_output_abstains_and_real_candidates_remain_uncalibrated(self):
        service = UnifiedVisionService()
        model = Mock()
        candidate = {"raw_disease": "Apple___healthy", "probability": 0.88}
        with patch.object(service, "_init_tf", return_value=model):
            model.predict.return_value = {"all_probabilities": [{**candidate, "probability": float("nan")}]}
            self.assertEqual(service.predict(b"image")["reason"], "invalid_classifier_output")
            model.predict.return_value = {"all_probabilities": [candidate], "primary_diagnosis": "Healthy Apple"}
            result = service.predict(b"image")
            self.assertEqual(result["diagnostic_status"], "image_candidate")
            self.assertEqual(result["calibration_status"], "uncalibrated")

    def test_unsupported_crop_and_crop_mismatch_abstain(self):
        service = UnifiedVisionService()
        model = Mock(class_names=["Apple___healthy", "Tomato___healthy"])
        model.predict.return_value = {
            "all_probabilities": [{"raw_disease": "Tomato___healthy", "probability": 0.96}],
        }
        with patch.object(service, "_init_tf", return_value=model):
            self.assertEqual(service.predict(b"image", crop="Walnut")["reason"], "unsupported_crop")
            model.predict.assert_not_called()
            self.assertEqual(service.predict(b"image", crop="Apple")["reason"], "crop_mismatch")


class LocalArtifactTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.labels = ["Walnut___healthy", "Walnut___example_condition"]
        (self.directory / MODEL_FILE).write_bytes(b"test fixture")
        (self.directory / LABELS_FILE).write_text(
            json.dumps(dict(enumerate(self.labels))), encoding="utf-8",
        )

    def test_bundle_requires_explicit_local_provenance(self):
        with self.assertRaises(FileNotFoundError):
            read_bundle(self.directory)
        write_provenance(self.directory)
        manifest_path = self.directory / MANIFEST_FILE
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["training_origin"] = "external_pretraining"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "from-scratch provenance"):
            read_bundle(self.directory)

    def test_local_bundle_binds_both_model_and_label_files(self):
        for name in (MODEL_FILE, LABELS_FILE):
            with self.subTest(name=name):
                write_provenance(self.directory)
                path, labels, version = read_bundle(self.directory)
                self.assertEqual(path.name, MODEL_FILE)
                self.assertEqual(labels, self.labels)
                self.assertEqual(len(version), 64)
                artifact = self.directory / name
                original = artifact.read_bytes()
                artifact.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "differs from its manifest"):
                    read_bundle(self.directory)
                artifact.write_bytes(original)


class VisionRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_upload_is_validated_before_inference(self):
        app = FastAPI()
        app.include_router(router)
        path = "/api/ai/vision/disease"
        path_png = "field.png"
        with patch("api.routes.disease_vision.vision_service.predict",
                   return_value=abstain("classifier_unavailable")) as predictor:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                rejected = await client.post(path, files={"file": (path_png, b"broken", "image/png")})
                self.assertEqual(rejected.status_code, 400)
                predictor.assert_not_called()
                image = io.BytesIO()
                Image.new("RGB", (100, 100), "green").save(image, format="PNG")
                response = await client.post(path, files={"file": (path_png, image.getvalue(), "image/png")})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["status"], "abstained")
                predictor.assert_called_once()


class VisionArchitectureTests(unittest.TestCase):
    def test_from_scratch_backbones_scale_to_millions_of_parameters(self):
        from models.disease_vision.tf_cnn_model import create_model

        v2s, _ = create_model(num_classes=6, backbone="EfficientNetV2S")
        self.assertGreater(v2s.count_params(), 20_000_000)

        b0, _ = create_model(num_classes=6, backbone="EfficientNetB0")
        self.assertGreater(b0.count_params(), 4_000_000)

        with self.assertRaises(ValueError):
            create_model(num_classes=6, backbone="UnsupportedBackbone")
