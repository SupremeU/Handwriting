# Third-party notices

## LITv2

The adapted implementation in `common/litv2.py` is derived from the
official [LITv2 repository](https://github.com/ziplab/LITv2).

Copyright (c) 2022 Zhuang Intelligent Processing Lab. All rights reserved.

LITv2 is distributed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The local implementation replaces the original compiled deformable-convolution
extension with the equivalent maintained operator from Torchvision and adds
support for 64x64 and grayscale handwriting inputs.
