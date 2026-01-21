# [Cross-dimension Feature Fusion For Real-Time Object Detection]


Official PyTorch implementation of **CDFF+YOLO**.


<details>
  <summary>
  <font size="+1">Abstract</font>
  </summary>
Object detection requires careful handling of two types of features: multi-scale features and multi-task features, referred to as scale-dimension features and task-dimension features in this paper. While numerous studies have focused on enhancing detection performance by fusing features within a single dimension, such as the classic multi-scale fusion pyramid employed by FPN in the scale dimension, limited attention has been given to cross-dimension feature fusion. This paper introduces a comprehensive feature fusion framework, termed Cross-Dimension Feature Fusion (CDFF), which simultaneously fuses features from both scale and task dimensions. Considering the optimal balance between computational efficiency and detection accuracy offered by YOLO models, we implement CDFF based on the latest YOLOv10 detector. CDFF incorporates two key components: (1) an alternate and serial fusion path that spans both the scale and task dimensions, and (2) an efficient multi-path feature fusion module. Within the multi-path fusion module, we introduce adaptive spatial aggregation with cross-attention mechanisms to further improve feature synergy. Extensive experiments on the COCO benchmark demonstrate the effectiveness of the proposed method. Comparisons with state-of-the-art real-time detectors, including YOLOv10, YOLOv11 and RT-DETR, confirm that CDFF achieves the highest AP and AP$_{75}$ scores and offers a competitive balance between accuracy and efficiency. In addition, fair comparisons demonstrate the generalization of CDFF with various advances in object detection, including YOLO detectors, non-real-time detectors, and transformer backbone.
</details>

<!-- ## Notes -->

## Updates
- 2026/01/03: The source code for CDFF+YOLO has been officially released.
- 2026/01/21: Pretrained weights have been uploaded.

## Performance (COCO benchmark)

| Model | #Params(M) | FLOPs(G) | AP | AP50 | AP75 | Latency(ms)|
|:---------------|:----:|:---:|:--:|:--:|:--:|:--:|
| [CDFF + YOLOv10-N](https://pan.baidu.com/s/1nsgb49UsEIx5K3sbjOVUbw?pwd=rbau)  |     2.3  |	6.7 	| 41.4 |	57.3 |	45.0 	|	16.3 |
| [CDFF + YOLOv10-S](https://pan.baidu.com/s/1H4_HGHJMVnCyBWL9sVYdVQ?pwd=a32m)  |     7.4  |	22.6 	| 48.2 |	65.0 |	52.3 	|	38.1 |
| [CDFF + YOLOv10-M](https://pan.baidu.com/s/1p1QfFTFyG3XvPV3n5kotYA?pwd=i2tk)  |     15.7 |	62.2 	| 52.5 |	69.6 |	57.4 	|	79.8 |
| [CDFF + YOLOv10-L](https://pan.baidu.com/s/1hNzPTzLb1KjpbGJIyNTUPA?pwd=mqa6)  |     24.8 |	126.3 |	54.0 |	71.0 |	59.0 	|	151.3 |
| [CDFF + YOLOv10-X](https://pan.baidu.com/s/1zhY7MC755RWgwYnlziV04Q?pwd=8st4)  |     30.5 |	169.6 |	54.6 |	71.6 |	59.6 	|	199.8 |

## Installation
`conda` virtual environment is recommended. 
```
conda create -n yolo python=3.9
conda activate yolo
pip install -r requirements.txt
pip install -e .
```

## Validation (CDFF+YOLOv10)
```
yolo val model=jameslahm/yolov10{n/s/m/b/l/x} data=coco.yaml batch=256
```

## Training (CDFF+YOLOv10)
```
yolo detect train data=coco.yaml model=yolov10n/s/m/b/l/x.yaml epochs=500 batch=256 imgsz=640 device=0,1,2,3,4,5,6,7
```

## Acknowledgement

This project is developed based on the official implementations of [YOLOv10](https://github.com/THU-MIG/yolov10) and [Ultralytics](https://github.com/ultralytics/ultralytics). We gratefully acknowledge the authors for providing their excellent open-source frameworks, which have facilitated our research and development.

<!-- ## Citation -->
