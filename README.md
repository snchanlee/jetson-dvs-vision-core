# Jetson DVS Vision

DVS-guided RGB patches for local VLM inference on Jetson Orin Nano. Source includes the motion selector, C++ runtime, CUDA and ARM NEON kernels, and a pinned DVS driver.

```sh
git submodule update --init --recursive
git -C drivers/dvs apply ../jetson-viewer.patch
cd apps/vision && cmake --preset jetson-release && cmake --build --preset jetson-release
```
