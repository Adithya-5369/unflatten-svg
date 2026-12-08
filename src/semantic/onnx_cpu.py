"""Run a small ONNX model on the CPU. OpenCV's dnn module (already a dependency) is used first, so the learned parts
add no package; onnxruntime is used instead when installed and OpenCV cannot load a model. No GPU is ever needed."""
import os
from typing import Dict, List, Optional

import numpy as np


class Model:
    def __init__(self, path: str, outputs: List[str]):
        self.outputs = outputs
        self.cv = self.ort = None
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        try:
            import cv2
            self.cv = cv2.dnn.readNetFromONNX(path)
            self.cv.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.cv.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception:
            self.cv = None
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            self.ort = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    def run(self, name: str, x: np.ndarray) -> Dict[str, np.ndarray]:
        x = np.ascontiguousarray(x, np.float32)
        if self.cv is not None:
            self.cv.setInput(x)
            outs = self.cv.forward(self.outputs)
        else:
            outs = self.ort.run(self.outputs, {name: x})
        return dict(zip(self.outputs, outs))


_CACHE: Dict[str, Optional[Model]] = {}


def load(path: str, outputs: List[str], off_env: str) -> Optional[Model]:
    """the model, or None when it is missing, switched off (env var) or cannot be loaded"""
    if path not in _CACHE:
        m = None
        if not os.environ.get(off_env):
            try:
                m = Model(path, outputs)
            except Exception:
                m = None
        _CACHE[path] = m
    return _CACHE[path]
