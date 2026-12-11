"""Run a small ONNX model on the CPU; no GPU is ever needed.

OpenCV's dnn module (already a dependency) is tried first, so the learned parts add no package. onnxruntime is used
instead when OpenCV cannot load a model and onnxruntime is installed.

Main entry point: ``load(path, outputs, off_env)`` returns a cached ``Model``, or None.
"""

import os

import numpy as np


class Model:
    """An ONNX model loaded with OpenCV's dnn module, or with onnxruntime as a fallback.

    Args:
        path: Path of the ``.onnx`` file.
        outputs: Names of the outputs to return from ``run``.

    Raises:
        FileNotFoundError: The file does not exist.
    """

    def __init__(self, path: str, outputs: list[str]):
        self.outputs = outputs
        self.cv = self.ort = None
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        try:
            import cv2

            self.cv = cv2.dnn.readNetFromONNX(path)
            self.cv.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        except Exception:
            self.cv = None
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.ort = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def run(self, name: str, x: np.ndarray) -> dict[str, np.ndarray]:
        """Run the model on input ``x`` (fed to the input called ``name``); returns {output name: array}."""
        x = np.ascontiguousarray(x, np.float32)
        if self.cv is not None:
            self.cv.setInput(x)
            outs = self.cv.forward(self.outputs)
        else:
            outs = self.ort.run(self.outputs, {name: x})
        return dict(zip(self.outputs, outs))


_CACHE: dict[str, Model | None] = {}


def load(path: str, outputs: list[str], off_env: str) -> Model | None:
    """Load a model once and cache it.

    Returns None when the file is missing, the environment variable ``off_env`` is set (switched off), or the model
    cannot be loaded.
    """
    if path not in _CACHE:
        model = None
        if not os.environ.get(off_env):
            try:
                model = Model(path, outputs)
            except Exception:
                model = None
        _CACHE[path] = model
    return _CACHE[path]
