# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import base64
import json
import os
import random
import socket
import time
from typing import Any, Dict

import cv2
import numpy as np
import torch
import requests
from flask import Flask, jsonify, request
from torchvision.transforms import ToTensor


class ServerMixin:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def process_payload(self, payload: dict) -> dict:
        raise NotImplementedError


def host_model(model: Any, name: str, port: int = 5000) -> None:
    """
    Hosts a model as a REST API using Flask.
    """
    app = Flask(__name__)

    @app.route(f"/{name}", methods=["POST"])
    def process_request() -> Dict[str, Any]:
        payload = request.json
        return jsonify(model.process_payload(payload))

    app.run(host="0.0.0.0", port=port)


def bool_arr_to_str(arr: np.ndarray) -> str:
    """Converts a boolean array to a string."""
    packed_str = base64.b64encode(arr.tobytes()).decode()
    return packed_str


def str_to_bool_arr(s: str, shape: tuple) -> np.ndarray:
    """Converts a string to a boolean array."""
    # Convert the string back into bytes using base64 decoding
    bytes_ = base64.b64decode(s)

    # Convert bytes to np.uint8 array
    bytes_array = np.frombuffer(bytes_, dtype=np.uint8)

    # Reshape the data back into a boolean array
    unpacked = bytes_array.reshape(shape)
    return unpacked


def image_to_str(img_np: np.ndarray, quality: float = 90.0) -> str:
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    retval, buffer = cv2.imencode(".jpg", img_np, encode_param)
    if not retval:
        raise ValueError(f"cv2.imencode failed for image shape={img_np.shape} dtype={img_np.dtype}")
    img_str = base64.b64encode(buffer).decode("utf-8")
    return img_str


def _is_arraylike(value: Any) -> bool:
    return (
        hasattr(value, "shape")
        and hasattr(value, "dtype")
        and not isinstance(value, (str, bytes))
    )


def _encode_image_array(arr: np.ndarray, quality: float) -> str:
    if arr.dtype == np.bool_:
        return bool_arr_to_str(arr)
    arr = np.ascontiguousarray(np.asarray(arr))
    if arr.dtype.kind == "f":
        if arr.size > 0 and arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return image_to_str(arr, quality=quality)


def _prepare_payload_value(key: str, value: Any, quality: float) -> Any:
    """Convert numpy/torch values to JSON-serializable forms."""
    if _is_arraylike(value):
        return _encode_image_array(np.asarray(value), quality)

    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()

    try:
        import torch

        if isinstance(value, torch.Tensor):
            return _prepare_payload_value(key, value.detach().cpu().numpy(), quality)
    except ImportError:
        pass

    if isinstance(value, (list, tuple)):
        return [
            _prepare_payload_value(key, item, quality)
            if _is_arraylike(item) or isinstance(item, (np.ndarray, np.generic))
            else int(item)
            if isinstance(item, (np.integer, int)) and not isinstance(item, bool)
            else float(item)
            if isinstance(item, (np.floating, float))
            else item
            for item in value
        ]

    return value


def _json_default(obj: Any) -> Any:
    if _is_arraylike(obj) or isinstance(obj, np.ndarray):
        return _encode_image_array(np.asarray(obj), 90.0)
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def unify_numpy_array(arr: np.ndarray) -> np.ndarray:
    """Re-materialize arrays for torch/torchvision under mixed conda+pip numpy."""
    arr = _coerce_numpy_numeric_array(arr)
    if arr.dtype.kind == "f":
        if arr.size > 0 and arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return np.frombuffer(arr.tobytes(), dtype=np.uint8).reshape(arr.shape)


def unify_numpy_identity(arr: np.ndarray) -> np.ndarray:
    """Re-materialize arrays preserving dtype for numpy ops like vstack/hstack."""
    arr = _coerce_numpy_numeric_array(arr)
    return np.frombuffer(arr.tobytes(), dtype=arr.dtype).reshape(arr.shape)


def _coerce_numpy_numeric_array(arr: Any) -> np.ndarray:
    out = np.asarray(arr)
    if out.dtype != np.object_:
        return np.ascontiguousarray(out)

    try:
        out = np.array(out.tolist())
    except Exception:
        out = np.array(list(out.flat))

    if out.dtype == np.object_:
        try:
            out = out.astype(np.float32)
        except (TypeError, ValueError):
            out = out.astype(np.uint8)
    return np.ascontiguousarray(out)


def numpy_vstack(arrays: list) -> np.ndarray:
    return np.vstack([unify_numpy_identity(arr) for arr in arrays])


def numpy_hstack(arrays: list) -> np.ndarray:
    return np.hstack([unify_numpy_identity(arr) for arr in arrays])


def numpy_to_torch(arr: np.ndarray) -> torch.Tensor:
    """Convert a contiguous numpy array to torch without dual-numpy torch.from_numpy issues."""
    arr = np.ascontiguousarray(np.asarray(arr))
    torch_dtype = {
        np.dtype(np.uint8): torch.uint8,
        np.dtype(np.int8): torch.int8,
        np.dtype(np.int16): torch.int16,
        np.dtype(np.int32): torch.int32,
        np.dtype(np.int64): torch.int64,
        np.dtype(np.float16): torch.float16,
        np.dtype(np.float32): torch.float32,
        np.dtype(np.float64): torch.float64,
        np.dtype(np.bool_): torch.bool,
    }.get(arr.dtype, torch.float32)
    if torch_dtype is torch.float32 and arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return torch.frombuffer(bytearray(arr.tobytes()), dtype=torch_dtype).reshape(arr.shape)


def numpy_image_to_torch(image: np.ndarray) -> torch.Tensor:
    """HWC image -> CHW float tensor in [0, 1], avoiding torch.from_numpy dual-numpy issues."""
    image = unify_numpy_array(image)
    h, w, c = image.shape
    return (
        torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        .reshape(h, w, c)
        .permute(2, 0, 1)
        .contiguous()
        .float()
        .div(255.0)
    )


def apply_vis_processor_eval(vis_processors: dict, image: np.ndarray) -> torch.Tensor:
    img = numpy_image_to_torch(image)
    for step in vis_processors["eval"].transform.transforms:
        if isinstance(step, ToTensor):
            continue
        img = step(img)
    return img


def str_to_image(img_str: str) -> np.ndarray:
    img_bytes = base64.b64decode(img_str)
    img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img_np = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    img_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
    return unify_numpy_array(img_np)


def send_request(url: str, **kwargs: Any) -> dict:
    response = {}
    for attempt in range(10):
        try:
            response = _send_request(url, **kwargs)
            break
        except Exception as e:
            if attempt == 9:
                print(e)
                exit()
            else:
                print(f"Error: {e}. Retrying in 20-30 seconds...")
                time.sleep(20 + random.random() * 10)

    return response


def _send_request(url: str, **kwargs: Any) -> dict:
    lockfiles_dir = os.environ.get("VLFM_LOCKFILES_DIR", "lockfiles")
    if not os.path.exists(lockfiles_dir):
        os.makedirs(lockfiles_dir)
    filename = url.replace("/", "_").replace(":", "_") + ".lock"
    filename = filename.replace("localhost", socket.gethostname())
    filename = os.path.join(lockfiles_dir, filename)
    try:
        while True:
            # Use a while loop to wait until this filename does not exist
            while os.path.exists(filename):
                # If the file exists, wait 50ms and try again
                time.sleep(0.05)

                try:
                    # If the file was last modified more than 120 seconds ago, delete it
                    if time.time() - os.path.getmtime(filename) > 120:
                        os.remove(filename)
                except FileNotFoundError:
                    pass

            rand_str = str(random.randint(0, 1000000))

            with open(filename, "w") as f:
                f.write(rand_str)
            time.sleep(0.05)
            try:
                with open(filename, "r") as f:
                    if f.read() == rand_str:
                        break
            except FileNotFoundError:
                pass

        # Create a payload dict which is a clone of kwargs but all np.array values are
        # converted to strings
        payload = {}
        quality = float(kwargs.get("quality", 90))
        for k, v in kwargs.items():
            if k == "quality":
                continue
            payload[k] = _prepare_payload_value(k, v, quality)

        # Set the headers
        headers = {"Content-Type": "application/json"}

        start_time = time.time()
        body = json.dumps(payload, default=_json_default)
        while True:
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    data=body,
                    timeout=60,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    break
                else:
                    raise Exception(f"Request failed: HTTP {resp.status_code}: {resp.text[:500]}")
            except (
                requests.exceptions.Timeout,
                requests.exceptions.RequestException,
            ) as e:
                print(e)
                if time.time() - start_time > 20:
                    raise Exception("Request timed out after 20 seconds")

        try:
            # Delete the lock file
            os.remove(filename)
        except FileNotFoundError:
            pass

    except Exception as e:
        try:
            # Delete the lock file
            os.remove(filename)
        except FileNotFoundError:
            pass
        raise e

    return result
