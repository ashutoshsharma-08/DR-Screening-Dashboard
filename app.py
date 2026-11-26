"""Launcher for Hugging Face Spaces (Gradio SDK, free tier).

Hugging Face runs `python app.py`. On ZeroGPU hardware the Space must register a
@spaces.GPU function and send a start-up report, otherwise it is stopped. We do that
here, then start the Streamlit dashboard on port 7860. The dashboard itself runs on CPU.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:
    import spaces  # available on Hugging Face Spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        """Never called: the dashboard grades images on the CPU."""
        return None

    try:
        spaces.zero.startup()  # tells ZeroGPU that start-up is complete
    except Exception as exc:  # not on ZeroGPU hardware, or already reported
        print("ZeroGPU start-up report skipped:", exc, flush=True)
except ImportError:
    print("`spaces` package not installed; starting without ZeroGPU.", flush=True)

env = dict(os.environ, CUDA_VISIBLE_DEVICES="")  # keep the dashboard on the CPU
os.execvpe(sys.executable, [sys.executable, "-m", "streamlit", "run", "dashboard.py",
                            "--server.port", "7860", "--server.address", "0.0.0.0",
                            "--server.headless", "true"], env)
