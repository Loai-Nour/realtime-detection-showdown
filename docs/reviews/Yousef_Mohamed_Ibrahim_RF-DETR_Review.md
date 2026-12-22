# Scholarly Review: RF-DETR — Neural Architecture Search for Real-Time Detection Transformers

**Student:** Yousef Mohamed Ibrahim  
**Pair:** Pair 3  
**Paper:** Isaac Robinson, Peter Robicheaux, Matvei Popov, Deva Ramanan, and Neehar Peri, “RF-DETR: Neural Architecture Search for Real-Time Detection Transformers,” ICLR 2026.  
**Paper:** https://www.neeharperi.com/files/RFDETR.pdf  
**Code:** https://github.com/roboflow/rf-detr

## 1. Problem and main contribution

Object detection systems must identify the objects in an image, predict their classes, and locate them with bounding boxes. In practical applications, a detector should also run quickly. These goals can conflict: a highly accurate model may require too much computation, while a very fast model may miss objects or produce less accurate boxes.

The paper focuses on a second difficulty: a detector that performs well on a popular benchmark such as COCO may not transfer equally well to a different real-world dataset. The authors argue that many specialist detectors and their training choices have become strongly optimized for COCO. At the same time, large vision-language detectors can be expensive to fine-tune and run.

The authors introduce RF-DETR, a real-time specialist detection transformer designed to be adapted to a target dataset and then configured for different accuracy and latency requirements. Its main contribution is not simply a new detector architecture. It combines a pretrained detection model with weight-sharing neural architecture search (NAS), allowing many model configurations to be evaluated without training each configuration separately. The paper also studies how to measure inference latency more consistently.

## 2. Method in simple terms

RF-DETR starts from a pretrained visual backbone and an end-to-end transformer detector. The backbone extracts visual information from an image. The detector then uses learned object queries to predict object classes and bounding boxes. As with DETR-style models, predictions are matched with the labeled objects during training so that the model learns which predictions correspond to the ground truth.

The central idea is weight-sharing NAS. Instead of building and training a completely separate network for every desired model size or speed, the authors train a shared model that supports multiple configurations. They vary several design choices, including image patch size, input resolution, the number of windowed-attention windows, the number of decoder layers, and the number of object queries. These choices affect how much computation the model uses and how much visual detail or detection capacity it can retain.

After the base model has been trained on the target dataset, the authors evaluate many configurations on a validation set using a grid search. They can then select a configuration that suits a particular hardware or latency budget. This is useful because a deployment on a small device may need a faster configuration, while a more powerful GPU may allow a more accurate one. The search can be performed without retraining every candidate configuration.

The paper also discusses windowed attention. Rather than allowing every image token to interact with every other token in every attention block, windowed attention limits some interactions to local groups. This can reduce computation. The model's configuration can change the balance between local processing, global information, accuracy, and speed.

## 3. Experiments and results

The authors evaluate RF-DETR on two benchmarks. The first is Microsoft COCO, a widely used object-detection dataset that allows comparison with earlier detectors. The second is Roboflow100-VL (RF100-VL), a benchmark containing 100 datasets with different domains and data distributions. The second benchmark is important because it tests whether a detector can work beyond the familiar COCO setting.

The paper reports standard detection metrics using `pycocotools`, including mean Average Precision (mAP), AP at IoU 0.50 and 0.75, and performance for small, medium, and large objects. It also evaluates computational efficiency through measures such as parameter count, GFLOPs, and inference latency. For latency measurements, the authors use an NVIDIA T4 GPU with TensorRT 10.4 and CUDA 12.4.

One headline result is that RF-DETR Nano achieves 48.0 AP on COCO. The authors report that this is 5.3 AP higher than D-FINE Nano at a similar latency. They also report that RF-DETR 2X-Large exceeds 60 AP on COCO. On RF100-VL, RF-DETR 2X-Large is reported to outperform GroundingDINO Tiny by 1.2 AP while running about 20 times faster. These results support the paper's argument that the method can offer useful accuracy-speed choices and can transfer to a more varied benchmark.

For our course reproduction, the 48.0 COCO AP figure is the reference result for RF-DETR Nano. A fair comparison requires matching the model variant, dataset split, evaluation code, image size, and metric. AP (usually COCO AP averaged over IoU thresholds from 0.50 to 0.95) must not be confused with AP50, which uses only an IoU threshold of 0.50.

## 4. Strengths

A major strength is the practical focus on the accuracy-latency trade-off. The paper recognizes that there is no single best model size for every device or application. Its weight-sharing search offers a way to explore multiple configurations without paying the full cost of training each one independently.

Another strength is that the evaluation goes beyond COCO. Including RF100-VL makes the generalization claim more meaningful because the benchmark contains datasets with different domains and distributions. The paper also examines a problem that is sometimes overlooked: latency measurements from different papers may not be directly comparable if their hardware and benchmarking procedures differ.

Finally, the authors provide an implementation, which gives other researchers and developers a starting point for testing the approach.

## 5. Weaknesses and limitations

The method still depends on a pretrained base model and on training it for the target dataset. Weight-sharing NAS reduces the cost of searching configurations, but it does not make data preparation, fine-tuning, or evaluation free. The best configuration is also selected using validation data, so its performance may not transfer perfectly to a separate test set or to a different deployment environment.

The paper's latency results are hardware- and software-dependent. The authors themselves report that TensorRT compilation and GPU power behavior can cause latency variation of up to about 0.1 ms. Therefore, a speed result should not be treated as a universal property of the model. It should be reported together with the GPU, inference precision, runtime, image size, and measurement procedure.

The evaluation benchmarks are useful, but they cannot represent every possible real-world domain, camera, or operating condition. In addition, the paper's strongest results depend on particular model configurations and benchmark settings; users should not assume that every RF-DETR size will achieve the same accuracy or speed on a new dataset.

## 6. Are the results reproducible?

The work is reasonably reproducible in principle because the authors publish the paper and an implementation repository, and they describe their datasets, metrics, and latency setup. The released code and pretrained checkpoints make it possible to run inference and attempt to reproduce the reported COCO result.

However, exact numerical reproduction is not guaranteed. Results can change with the checkpoint version, package versions, preprocessing, image resolution, evaluation split, hardware, and inference settings. Latency is particularly sensitive to the GPU and runtime configuration. For our project, we should record the exact checkpoint, commands, software versions, GPU, and evaluation settings. If our measured result differs from 48.0 AP, we should report the difference honestly and investigate whether the evaluation setup matches the paper before attributing the gap to model performance.

## 7. Personal opinion

In my opinion, the most valuable idea in RF-DETR is the use of weight-sharing NAS to provide different accuracy and speed options from a shared trained model. This makes the research relevant to real applications, where hardware limitations are different from one deployment to another. I also consider the evaluation on RF100-VL a useful part of the work because performance on one benchmark alone is not enough to demonstrate generalization.

At the same time, I would not describe the results as automatically reproducible on every machine. The paper's own discussion of latency variation shows why experiments need carefully controlled settings. Overall, RF-DETR is a strong and practical contribution to real-time object detection, especially for users who need to adapt a detector to a new dataset and choose a configuration that fits their hardware.

## References

1. Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. International Conference on Learning Representations (ICLR 2026). https://www.neeharperi.com/files/RFDETR.pdf
2. Official implementation: https://github.com/roboflow/rf-detr
