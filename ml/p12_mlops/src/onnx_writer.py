"""Write a logistic model as an ONNX file by hand, and nothing else.

ONNX is a file format for a model as a small graph of standard operations, readable by runtimes in many languages.
The usual converters (`skl2onnx`, the `onnx` package) are not installed here, so this module writes the file
directly: an ONNX file is a protocol-buffers message, and a logistic regression is three operations
(multiply by the weights, add the intercept, squash with a sigmoid). `onnxruntime`, which is installed, reads the
result. Only the model step is exported; the preparation of the columns stays in Python.
"""
from __future__ import annotations

import numpy as np

FLOAT = 1  # ONNX's code for 32-bit floats


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _field(number: int, payload: bytes | str) -> bytes:           # a length-delimited field: text, bytes or a nested message
    data = payload.encode() if isinstance(payload, str) else payload
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _int(number: int, value: int) -> bytes:
    return _varint(number << 3) + _varint(value)


def _tensor(name: str, values: np.ndarray) -> bytes:
    values = np.asarray(values, "<f4")
    return b"".join(_int(1, d) for d in values.shape) + _int(2, FLOAT) + _field(8, name) + _field(9, values.tobytes())


def _value(name: str, shape: tuple) -> bytes:
    dims = b"".join(_field(1, _field(2, d) if isinstance(d, str) else _int(1, d)) for d in shape)
    return _field(1, name) + _field(2, _field(1, _int(1, FLOAT) + _field(2, dims)))


def _node(op: str, inputs: list[str], outputs: list[str]) -> bytes:
    return b"".join(_field(1, i) for i in inputs) + b"".join(_field(2, o) for o in outputs) + _field(3, op.lower()) + _field(4, op)


def logistic_to_onnx(coef: np.ndarray, intercept: float) -> bytes:
    """The bytes of an ONNX model that maps a prepared matrix `x` (n rows, d columns) to the probability `p` (n rows, 1 column)."""
    coef = np.asarray(coef, float).reshape(-1, 1)
    graph = (_field(1, _node("MatMul", ["x", "weights"], ["weighted"])) + _field(1, _node("Add", ["weighted", "intercept"], ["log_odds"]))
             + _field(1, _node("Sigmoid", ["log_odds"], ["p"])) + _field(2, "logistic")
             + _field(5, _tensor("weights", coef)) + _field(5, _tensor("intercept", np.array([intercept])))
             + _field(11, _value("x", ("rows", coef.shape[0]))) + _field(12, _value("p", ("rows", 1))))
    return _int(1, 8) + _field(2, "ml12-by-hand") + _field(7, graph) + _field(8, _int(2, 13))

