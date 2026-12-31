import os
import sys


def ensure_tfgpu_python():
    if os.name != "nt":
        return
    tfgpu_python = os.path.join(
        os.path.expanduser("~"),
        "anaconda3",
        "envs",
        "tfgpu",
        "python.exe",
    )
    if os.path.isfile(tfgpu_python):
        current_python = os.path.abspath(sys.executable)
        target_python = os.path.abspath(tfgpu_python)
        if current_python.lower() != target_python.lower():
            print("Switching to tfgpu Python:", target_python)
            os.execv(target_python, [target_python] + sys.argv)


ensure_tfgpu_python()

if os.name == "nt":
    candidate_dirs = [
        os.path.join(
            os.path.expanduser("~"),
            "anaconda3",
            "envs",
            "tfgpu",
            "Lib",
            "site-packages",
            "torch",
            "lib",
        ),
    ]
    for dll_dir in candidate_dirs:
        if os.path.isdir(dll_dir):
            os.add_dll_directory(dll_dir)

import tensorflow as tf
print("TF:", tf.__version__)
print("Devices:", tf.config.list_physical_devices())
print("GPU:", tf.config.list_physical_devices('GPU'))


# import torch
# print("Torch version:", torch.__version__)
# print("CUDA Available:", torch.cuda.is_available())
# print("GPU Count:", torch.cuda.device_count())
# print("GPU Name:", torch.cuda.get_device_name(0))

