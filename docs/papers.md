# Candidate papers

## 1. RF-DETR: Neural Architecture Search for Real-Time Detection Transformers
- Authors: Isaac Robinson, Peter Robicheaux, Matvei Popov, Deva Ramanan, Neehar Peri
- Venue: arXiv:2511.09554 (cs.CV), submitted 12 Nov 2025, revised 3 Feb 2026. Accepted to ICLR 2026.
- Link: https://arxiv.org/abs/2511.09554
- Code (by the authors): https://github.com/roboflow/rf-detr
- Idea: a light-weight detection transformer found with weight-sharing neural architecture search. It fine-tunes a pre-trained network on a target dataset and evaluates thousands of configurations with different accuracy-latency trade-offs without re-training. The authors report 48.0 AP on COCO for the nano model.

## 2. RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
- Authors: Zijun Liao, Yian Zhao, Xin Shan, Yu Yan, Chang Liu, Lei Lu, Xiangyang Ji, Jie Chen
- Venue: arXiv:2510.25257v1 (cs.CV), submitted 29 Oct 2025
- Link: https://arxiv.org/abs/2510.25257v1
- Code (by the authors): https://github.com/RT-DETRs/RT-DETRv4
- Idea: a distillation framework that transfers knowledge from vision foundation models into lightweight detectors, using a Deep Semantic Injector module and Gradient-guided Adaptive Modulation. The authors report AP of 49.8 / 53.7 / 55.4 / 57.0 on COCO at 273 / 169 / 124 / 78 FPS.

## 3. Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices
- Authors: Mortda A. A. Adam, Jules R. Tapamo
- Venue: Journal of Imaging 2025, 11(8), 263. DOI: 10.3390/jimaging11080263
- Link: https://www.mdpi.com/2313-433X/11/8/263
- Idea: lightweight YOLOv5s variants (BaseECA, BaseECAx2, BaseSE-ECA) that add ECA and SE channel attention. Trained on KITTI (best variant reports 98.4% mAP@50 for vehicles), with reduced performance on BDD-100K in low light and motion blur.