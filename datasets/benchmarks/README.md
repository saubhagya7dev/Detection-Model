# ORQA diagnostic

The point file gives approximate visible drone centers marked by visual inspection every 30 frames on 320 × 240 previews of `examples/ORQA0005.mp4`. Frame numbers start at zero. Blank coordinates indicate no visible drone at frame 300. Review the original frames for precise localization.

Each of the 39 visible samples can earn one hit if a DRONE prediction contains the point and spans at most 15% of each image dimension. Other predictions are counted as extra boxes, including duplicates or wrong classes. This is a descriptive check on a previously inspected failure case. It does not measure standard box AP or independent generalization. The recording never enters training. Run the benchmark with `--video` to verify the recording hash and score the samples.
