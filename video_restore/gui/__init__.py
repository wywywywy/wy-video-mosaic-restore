"""PySide6 desktop GUI for wy-video-mosaic-restore.

The GUI never runs the pipeline in its own process: every job (and every
preview / preflight check) is a child `python -m video_restore.cli` process
driven through --progress-json events. CUDA or nvvfx crashes therefore can't
take the GUI down, VRAM is fully released between queued jobs, and cancel is a
clean request (--cancel-file) with a hard process-tree kill as a fallback.
"""
