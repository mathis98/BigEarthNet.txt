# BigEarthNet.txt: A Large-Scale Multi-Sensor Image-Text Dataset and Benchmark for Earth Observation

<p align="center">
<img src="dataset.svg" alt="BigEarthNet.txt Overview" width="800">
</p>

This repository contains the code for the paper "BigEarthNet.txt: A Large-Scale Multi-Sensor Image-Text Dataset and Benchmark for Earth Observation", accepted at the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), Lake Buena Vista, FL, USA, 2027. 
The work has been done at the [Remote Sensing Image Analysis Group (RSiM)](https://rsim.berlin/) that is part of [BIFOLD](https://bifold.berlin/) at [TU Berlin](https://tu.berlin/) by [Johann-Ludwig Herzog](https://rsim.berlin/team/members/johann-herzog), [Mathis Jürgen Adler](https://rsim.berlin/team/members/mathis-adler), [Leonard Hackel](https://rsim.berlin/team/members/leonard-hackel), [Yan Shu](https://shuyansy.github.io/), [Angelos Zavras](https://orionlab.space.noa.gr/author/angelos-zavras/), [Ioannis Papoutsis](https://orionlab.space.noa.gr/author/ioannis-papoutsis/), [Paolo Rota](https://paolorota.eu/), and [Begüm Demir](https://rsim.berlin/team/members/begum-demir).
Johann-Ludwig Herzog and Mathis Jürgen Adler contributed equally to this work.
The dataset is available at [txt.bigearth.net](https://txt.bigearth.net/).

## Introduction

Vision-langugage models (VLMs) have shown strong performance in computer vision (CV), yet their performance on remote sensing (RS) data remains limited due to the lack of large-scale, multi-sensor RS image-text datasets with diverse textual annotations. Existing datasets predominantly include aerial Red-Green-Blue imagery, with short or weakly grounded captions, and provide limited diversity in annotation types. To address this limitation, we introduce BigEarthNet.txt, a large-scale, multi-sensor image-text dataset designed to advance instruction-driven image-text learning in Earth observation across multiple tasks. It contains 464044 co-registered Sentinel-1 synthetic aperture radar and Sentinel-2 multispectral images with 9.6M text annotations, including: i) geographically anchored captions describing land-use/land-cover (LULC) classes, their spatial relations, and environmental context; ii) visual question answering pairs relevant for different tasks; and iii) referring expression detection instructions for bounding box prediction. A comparative statistical analysis shows that BigEarthNet.txt surpasses existing RS image-text datasets in textual richness and annotation type variety. We further establish a manually-verified benchmark split and extensively evaluate existing VLMs in RS and CV. The results show the limitations of these models on tasks that involve complex LULC classes, whereas fine-tuning using BigEarthNet.txt results in consistent performance gains across all considered tasks.

## Citation

If you use this work please cite as:

> J. Herzog, M. Adler, L. Hackel, Y. Shu, A. Zavras, I. Papoutsis, P. Rota, B. Demir, "BigEarthNet.txt: A Large-Scale Multi-Sensor Image-Text Dataset and Benchmark for Earth Observation", Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), Lake Buena Vista, Florida, USA, 2027.

```bibtex
@article{Herzog2026BigEarthNetTXT,
  title={BigEarthNet.txt: A Large-Scale Multi-Sensor Image-Text Dataset and Benchmark for Earth Observation},
  author={Johann-Ludwig Herzog and Mathis Jürgen Adler and Leonard Hackel and Yan Shu and Angelos Zavras and Ioannis Papoutsis and Paolo Rota and Begüm Demir},
  journal={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2027},
}
```

## Structure

This repository contains 
1. The code for generating BigEarthNet.txt based on BigEarthNetV2 data under *Pipeline*
2. The code for benchmarking models on BigEarthNet.txt under *Bench*
3. The code for fine-tuning and inference of InternVL\* under *InternVL_Star*

See the respective subfolders for setup and usage instructions.

## Acknowledgement
This work is supported by the European Research Council Project Agent-BigEarth (No. 101292498) and the European Union Horizon Project PROTEUS (No. 101296397).

## License

```
MIT License

Copyright (c) 2026 Johann-Ludwig Herzog and Mathis Jürgen Adler

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
