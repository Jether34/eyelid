# Metric depth model

`Depth-Anything-V2-Metric-VKITTI-Small-fp32.tflite` is the 98,906,752-byte LiteRT/TFLite export published by the LiteRT Community:

<https://huggingface.co/litert-community/Depth-Anything-V2-Metric-VKITTI-Small>

The upstream model card documents a fixed NCHW float32 input of `[1, 3, 518, 518]`, normalized RGB, and a `[1, 518, 518]` float32 output in metres. The checkpoint is fine-tuned on Virtual KITTI 2, an outdoor simulated driving dataset, with a configured maximum depth of 80 m. It is not a universal indoor metric-depth model. Values are predictions and should be validated against a physical measurement in the intended environment.

The LiteRT export and upstream metric checkpoint are distributed under Apache-2.0. See the linked model card for source checkpoint, implementation, paper citation, and license details.
