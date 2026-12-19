# Real Time Detection Showdown

Computer Vision course final project, [University / course name].

## Team
| Pair | Members | GitHub | Paper |
|---|---|---|---|
| 1 | Loai Nour, Mohamed Ibrahem | @Loai-Nour, @username | Enhancing YOLOv5 for Autonomous Driving |
| 2 | Youssef Mohamed Nasser, Amr Faker | @username, @username | RT-DETRv4 |
| 3 | Yousef Mohamed Ibrahim, Yousef Hossam | @username, @username | RF-DETR |

## Papers
We are a team of six working in three pairs, one paper per pair:

1. **Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices** (Adam and Tapamo, Journal of Imaging, 2025). https://www.mdpi.com/2313-433X/11/8/263
2. **RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models** (Liao et al., arXiv 2025). https://arxiv.org/abs/2510.25257v1
3. **RF-DETR: Neural Architecture Search for Real-Time Detection Transformers** (Robinson et al., arXiv 2025, ICLR 2026). https://arxiv.org/abs/2511.09554

Summaries and links are in [docs/papers.md](docs/papers.md).

## Goal
We will review each paper and reproduce part of its method.
- Paper 1 adds ECA and SE channel attention to YOLOv5s; we will implement the variants and compare them with the baseline.
- Paper 2 distills vision foundation model knowledge into a lightweight real-time detector; we will run the authors' code and reproduce a reported result.
- Paper 3 uses neural architecture search to build an efficient detection transformer; we will fine-tune the authors' model and compare its accuracy and speed.

## Plan
1. Read and summarise each paper.
2. Implement or run the method.
3. Run experiments and compare with the paper's results.
4. Write the report and prepare the presentation.

## Repository layout
- `docs/` : paper summaries, report, slides
- `src/` : implementation (one folder per pair)
- `notebooks/` : experiments
- `results/` : figures and tables

## Results
To be added.

## References
- Adam, M. A. A., and Tapamo, J. R. Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices. Journal of Imaging 11(8), 263, 2025. https://doi.org/10.3390/jimaging11080263
- Liao, Z., et al. RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models. arXiv:2510.25257, 2025.
- Robinson, I., et al. RF-DETR: Neural Architecture Search for Real-Time Detection Transformers. arXiv:2511.09554, 2025.