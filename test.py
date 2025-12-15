import os
import pynvml

# 设置驱动库路径（根据您的实际路径调整）
os.environ["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", "")

try:
    pynvml.nvmlInit()
    print("NVML initialized successfully!")
    print("Driver version:", pynvml.nvmlSystemGetDriverVersion())
except pynvml.NVMLError as err:
    print(f"NVML initialization failed: {err}")