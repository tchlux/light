# Third-party source

Light's own code uses the [MIT license](LICENSE). Each dependency retains its license and source notices.

| Component | Source revision and notices |
| --- | --- |
| Qwen vision and HIP compute | llama.cpp `5a32f7b66ef6cfb3e60deea26e3454cc6ad3438c`. See `qwen/R9700/vendor/llama.cpp/LICENSE` and `licenses/` in that tree. |
| Qwen MMQ | llama.cpp at the same revision. See `qwen/R9700/llama_mmq_extract/upstream/LICENSE` and the source digest list. |
| Inkling compute | Unsloth llama.cpp `8aa2f23f6bbe0b2d23eb3ff676f318f96111d591`. See `inkling/R9700/vendor/inkling/LICENSE` and the bundled notices. |
| cpp-httplib and JSON for Modern C++ | License texts are under `server/vendor/`. Light extends cpp-httplib with a raw body reader for multipart forwarding. |
| Liquid d1-2B model and readout | LiquidAI release `8d1a2371d74692795ed438fef5c425f2978c80f0`. The model files and their license are supplied by LiquidAI. |
| Vision | SAM 2, SAM 3D Objects, MoGe, DINOv2, and PyTorch3D are installed separately. Their source and model distributions retain their respective terms. See [vision setup](docs/VISION.md) for source revisions and download locations. |
