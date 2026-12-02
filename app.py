"""
Heart Health DSS - Inference API
BAFI (Biometric Audio Feature Integration) + Harris Hawks Optimization (HHO)
Ensemble of SVM, Gradient Boosting, Histogram Gradient Boosting, Random Forest.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import warnings
from pathlib import Path

import cv2
import joblib
import librosa
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.exceptions import InconsistentVersionWarning
from tensorflow.keras.applications import MobileNetV2, VGG19
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_mobilenet
from tensorflow.keras.applications.vgg19 import preprocess_input as preprocess_vgg
from tensorflow.keras.models import Model

APP_BUILD_TAG = "bafi-hho-v2.0"
IMAGE_SIZE = (224, 224)
BAFI_SAMPLE_RATE = 22050
HHO_N_SELECT = 512
DEFAULT_DECISION_THRESHOLD = 0.515

MODEL_FILES = {
    "svm": "svm.pkl",
    "gradient_boosting": "gradient_boosting.pkl",
    "histogram_gradient_boosting": "histogram_gradient_boosting.pkl",
    "random_forest": "random_forest.pkl",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class PredictionResponse(BaseModel):
    label: str = Field(description="Predicted class label: Normal or Abnormal")
    probability_normal: float = Field(ge=0.0, le=1.0)
    probability_abnormal: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=0.0, le=1.0, description="Weighted ensemble score for Normal class")
    decision_threshold: float = Field(ge=0.0, le=1.0)
    decision_margin: float = Field(ge=0.0, le=1.0)
    decision_strength: str
    explanation: str
    message: str


def _normalize_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize a 2D feature map to [0, 255] uint8 matching training preprocessing."""
    norm = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX)
    return norm.astype(np.uint8)


def _load_audio_waveform(audio_bytes: bytes, filename: str = "") -> tuple[np.ndarray, int]:
    """Decode uploaded audio bytes at 22,050 Hz mono, falling back to temp file if needed."""
    try:
        waveform, sr = librosa.load(io.BytesIO(audio_bytes), sr=BAFI_SAMPLE_RATE, mono=True)
        return waveform, sr
    except Exception:
        suffix = Path(filename).suffix.lower() or ".wav"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            waveform, sr = librosa.load(tmp_path, sr=BAFI_SAMPLE_RATE, mono=True)
            return waveform, sr
        except Exception as exc:
            raise ValueError(f"Failed to load audio: {exc}") from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


class RemoteHeartDSSService:
    def __init__(self) -> None:
        self.artifacts_dir = Path(os.environ.get("HF_ARTIFACTS_DIR", "./artifacts")).resolve()
        self.models_dir = self.artifacts_dir / "saved_models"
        self.ensemble_weights_path = self.artifacts_dir / "results" / "ensemble_weights.json"
        self.prefilter_indices_path = self.artifacts_dir / "results" / "hho_prefilter_indices.npy"
        self.hho_indices_path = self.artifacts_dir / "results" / "hho_selected_indices.npy"
        self.threshold_cache_path = self.artifacts_dir / "results" / "decision_threshold_cached.json"

        self.models, self.model_order, self.weights = self._load_models_and_weights()

        self.expected_dim = getattr(self.models[self.model_order[0]], "n_features_in_", None)
        if self.expected_dim is None:
            raise ValueError("Loaded model does not expose n_features_in_.")

        if self.expected_dim != HHO_N_SELECT:
            raise ValueError(
                f"Model expects {self.expected_dim} features, but HHO selects {HHO_N_SELECT}. "
                "Ensure models were trained with matching feature selection."
            )

        for name in self.model_order[1:]:
            dim = getattr(self.models[name], "n_features_in_", None)
            if dim != self.expected_dim:
                raise ValueError(
                    f"Model feature dimension mismatch: {name} has {dim}, expected {self.expected_dim}"
                )

        self.prefilter_indices = self._load_optional_indices(self.prefilter_indices_path)
        self.hho_indices = self._load_optional_indices(self.hho_indices_path)
        if self.hho_indices is None:
            raise FileNotFoundError(f"Missing HHO indices at {self.hho_indices_path}")

        vgg_base = VGG19(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
        self.vgg_model = Model(inputs=vgg_base.input, outputs=vgg_base.output)
        self.vgg_model.trainable = False

        mobilenet_base = MobileNetV2(
            weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3)
        )
        self.mobilenet_model = Model(inputs=mobilenet_base.input, outputs=mobilenet_base.output)
        self.mobilenet_model.trainable = False

        threshold, threshold_meta = self._load_threshold_config()
        self.decision_threshold = threshold
        self.threshold_meta = threshold_meta

    def _load_models_and_weights(self) -> tuple[dict, list[str], np.ndarray]:
        models = {}
        for name, filename in MODEL_FILES.items():
            model_path = self.models_dir / filename
            if not model_path.exists():
                raise FileNotFoundError(f"Missing model file: {model_path}")

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InconsistentVersionWarning)
                models[name] = joblib.load(model_path)

        model_order = list(models.keys())
        weights = np.ones(len(model_order), dtype=np.float64)

        if self.ensemble_weights_path.exists():
            try:
                payload = json.loads(self.ensemble_weights_path.read_text(encoding="utf-8"))
                model_weights = payload.get("models", {})
                if isinstance(model_weights, dict):
                    weights = np.array(
                        [float(model_weights.get(name, 0.0)) for name in model_order], dtype=np.float64
                    )
            except Exception:
                pass

        if np.sum(weights) <= 0:
            weights = np.ones(len(model_order), dtype=np.float64)

        weights = weights / np.sum(weights)
        return models, model_order, weights

    @staticmethod
    def _load_optional_indices(path: Path) -> np.ndarray | None:
        if not path.exists():
            return None
        try:
            return np.load(path).astype(np.int32)
        except Exception:
            return None

    def _load_threshold_config(self) -> tuple[float, dict]:
        try:
            if self.threshold_cache_path.exists():
                data = json.loads(self.threshold_cache_path.read_text(encoding="utf-8"))
                val = data.get("decision_threshold", data.get("threshold"))
                if val is not None and np.isfinite(float(val)):
                    return float(val), data
        except Exception:
            pass
        return DEFAULT_DECISION_THRESHOLD, {"source": "default", "decision_threshold": DEFAULT_DECISION_THRESHOLD}

    @staticmethod
    def render_bafi_to_rgb(audio_bytes: bytes, filename: str = "") -> np.ndarray:
        """
        Convert uploaded audio bytes into the 224x224x3 BAFI stacked representation:
        (Chroma STFT, MFCC Affinity Recurrence Matrix, Chroma STFT) matching stacked-images.
        """
        waveform, sr = _load_audio_waveform(audio_bytes, filename=filename)
        if waveform.size == 0:
            raise ValueError("Audio is empty or unreadable")

        try:
            chroma = librosa.feature.chroma_stft(y=waveform, sr=sr, hop_length=512)
            chroma_resized = cv2.resize(_normalize_uint8(chroma), IMAGE_SIZE)

            mfcc = librosa.feature.mfcc(y=waveform, sr=BAFI_SAMPLE_RATE, n_mfcc=20)
            if mfcc.shape[1] < 2:
                raise ValueError("Audio recording is too short for recurrence analysis")

            recurrence = librosa.segment.recurrence_matrix(mfcc, mode="affinity", sym=True)
            recurrence_resized = cv2.resize(_normalize_uint8(recurrence), IMAGE_SIZE)

            bafi_rgb = np.stack((chroma_resized, recurrence_resized, chroma_resized), axis=-1)
            return bafi_rgb
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed to render BAFI image: {exc}") from exc

    @staticmethod
    def decode_image_to_rgb(image_bytes: bytes) -> np.ndarray:
        """Decode an uploaded BAFI image directly into 224x224x3 RGB."""
        img_arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Failed to decode uploaded image")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != IMAGE_SIZE:
            rgb = cv2.resize(rgb, IMAGE_SIZE)
        return rgb

    def extract_features_from_image(self, bafi_rgb: np.ndarray) -> np.ndarray:
        """Extract global-average-pooled VGG19 + MobileNetV2 fused features (1,792-d)."""
        if bafi_rgb.ndim == 2:
            bafi_rgb = cv2.cvtColor(bafi_rgb, cv2.COLOR_GRAY2RGB)
        elif bafi_rgb.shape[2] == 4:
            bafi_rgb = cv2.cvtColor(bafi_rgb, cv2.COLOR_RGBA2RGB)

        if bafi_rgb.shape[:2] != IMAGE_SIZE:
            bafi_rgb = cv2.resize(bafi_rgb, IMAGE_SIZE)

        batch_rgb = np.expand_dims(bafi_rgb.astype(np.float32), axis=0)
        vgg_pooled = self.vgg_model.predict(preprocess_vgg(batch_rgb.copy()), verbose=0).reshape(-1)
        mobilenet_pooled = self.mobilenet_model.predict(
            preprocess_mobilenet(batch_rgb.copy()), verbose=0
        ).reshape(-1)

        return np.concatenate([vgg_pooled, mobilenet_pooled]).astype(np.float32, copy=False)

    def select_features_with_hho(self, features: np.ndarray) -> np.ndarray:
        if self.prefilter_indices is not None:
            features = features[self.prefilter_indices]
        return features[self.hho_indices]

    def predict(self, features: np.ndarray) -> dict:
        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        if features.shape[1] != self.expected_dim:
            raise ValueError(f"Expected {self.expected_dim} features, got {features.shape[1]}")

        probabilities = {}
        for name in self.model_order:
            model = self.models[name]
            pred_proba = model.predict_proba(features)[0]

            classes = getattr(model, "classes_", np.array([0, 1]))
            if 1 in classes:
                idx_normal = int(np.where(classes == 1)[0][0])
            else:
                idx_normal = 0

            probabilities[name] = float(pred_proba[idx_normal])

        ensemble_score_normal = float(
            sum(self.weights[i] * probabilities[self.model_order[i]] for i in range(len(self.model_order)))
        )
        ensemble_score_normal = min(max(ensemble_score_normal, 0.0), 1.0)

        ensemble_prediction = 1 if ensemble_score_normal >= self.decision_threshold else 0
        label = "Normal" if ensemble_prediction == 1 else "Abnormal"

        confidence = ensemble_score_normal if label == "Normal" else (1.0 - ensemble_score_normal)
        decision_margin = abs(ensemble_score_normal - self.decision_threshold)

        if decision_margin > 0.2:
            strength = "Strong"
        elif decision_margin > 0.1:
            strength = "Moderate"
        else:
            strength = "Weak"

        explanation = (
            f"Ensemble score: {ensemble_score_normal:.2%} | "
            f"Threshold: {self.decision_threshold:.2%} | "
            f"Strength: {strength}"
        )

        return {
            "label": label,
            "probability_normal": ensemble_score_normal,
            "probability_abnormal": 1.0 - ensemble_score_normal,
            "confidence": confidence,
            "score": ensemble_score_normal,
            "decision_threshold": self.decision_threshold,
            "decision_margin": decision_margin,
            "decision_strength": strength,
            "explanation": explanation,
            "message": f"Prediction: {label} (confidence: {confidence:.2%})",
        }


service: RemoteHeartDSSService | None = None


def get_service() -> RemoteHeartDSSService:
    global service
    if service is None:
        service = RemoteHeartDSSService()
    return service


app = FastAPI(
    title="Heart Health DSS - Inference API",
    description="BAFI + Harris Hawks Optimization (HHO) Soft-Weighted Ensemble API",
    version="2.0.0",
)


FRONTEND_DIST_DIR = Path(__file__).resolve().parent / "frontend_dist"
FRONTEND_ASSETS_DIR = FRONTEND_DIST_DIR / "assets"
if FRONTEND_ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_ASSETS_DIR)), name="assets")


@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = FRONTEND_DIST_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse(f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Heart Health DSS - BAFI + HHO API</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 720px; margin: 48px auto; padding: 0 20px; color: #1e293b; line-height: 1.6; }}
    code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; }}
    .badge {{ display: inline-block; background: #dbeafe; color: #1d4ed8; padding: 2px 10px; border-radius: 999px; font-size: 0.85rem; font-weight: 600; }}
  </style>
</head>
<body>
  <span class="badge">{APP_BUILD_TAG}</span>
  <h1>Heart Health DSS — Inference API</h1>
  <p>BAFI + Dual-CNN (VGG19 + MobileNetV2) + Harris Hawks Optimization (512 features) + 4-Classifier Accuracy&#8308; Ensemble.</p>
  <ul>
    <li><code>GET /health</code> — Service readiness &amp; build tag</li>
    <li><code>GET /model-info</code> — Ensemble weights, feature count, and decision threshold</li>
    <li><code>POST /predict</code> — Upload heartbeat audio or BAFI image (<code>file</code>) for Normal/Abnormal screening</li>
    <li><a href="/docs"><code>GET /docs</code></a> — Interactive OpenAPI (Swagger) UI</li>
  </ul>
</body>
</html>""")


@app.get("/health")
@app.get("/api/health")
async def health_check():
    try:
        srv = get_service()
        return {
            "status": "ok",
            "service": "Heart Health DSS",
            "build_tag": APP_BUILD_TAG,
            "model_loaded": True,
            "decision_threshold": srv.decision_threshold,
        }
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "message": str(exc), "model_loaded": False},
        )


@app.post("/predict", response_model=PredictionResponse)
@app.post("/api/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    try:
        srv = get_service()

        contents = await file.read()
        if not contents:
            raise ValueError("Uploaded file is empty")

        ext = Path(file.filename or "").suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            bafi_rgb = RemoteHeartDSSService.decode_image_to_rgb(contents)
        else:
            bafi_rgb = RemoteHeartDSSService.render_bafi_to_rgb(contents, filename=file.filename or "")

        features = srv.extract_features_from_image(bafi_rgb)
        selected_features = srv.select_features_with_hho(features)
        result = srv.predict(selected_features)

        return PredictionResponse(**result)

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/model-info")
async def model_info():
    srv = get_service()
    return {
        "ensemble_models": srv.model_order,
        "ensemble_weights": {name: float(srv.weights[i]) for i, name in enumerate(srv.model_order)},
        "feature_count": srv.expected_dim,
        "feature_selection_method": "Harris Hawks Optimization (HHO)",
        "input_representation": "BAFI Stacked (Chroma STFT + MFCC Recurrence + Chroma STFT)",
        "decision_threshold": srv.decision_threshold,
        "threshold_calibration": srv.threshold_meta,
        "build_tag": APP_BUILD_TAG,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)
