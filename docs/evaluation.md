# Evaluation

Counts compared with hand-annotated ground truth (`data/ground_truth`).

| Clip | Model | Stride | GT crossings | Abs. error | Count accuracy | Alert events | FPS | x real time |
|---|---|---:|---:|---:|---:|---|---:|---:|
| overhead_cars | yolo11n | 1 | 4 | 4 | 0% | - | 13.2 | 1.05 |
| overhead_cars | yolo11s | 1 | 4 | 4 | 0% | - | 5.3 | 0.43 |
| overhead_cars | yolo11s | 2 | 4 | 4 | 0% | - | 11.2 | 0.90 |
| overhead_cars | yolo11s | 3 | 4 | 4 | 0% | - | 17.4 | 1.39 |
| parking_lot_demo | yolo11n | 1 | 3 | 1 | 67% | overspeed 1, wrong_way 1, zone_intrusion 2 | 14.5 | 1.21 |
| parking_lot_demo | yolo11s | 1 | 3 | 0 | 100% | overspeed 2, wrong_way 2, zone_intrusion 2 | 5.9 | 0.49 |
| parking_lot_demo | yolo11s | 2 | 3 | 0 | 100% | overspeed 2, wrong_way 2, zone_intrusion 2 | 10.8 | 0.90 |
| parking_lot_demo | yolo11s | 3 | 3 | 0 | 100% | overspeed 1, wrong_way 2, zone_intrusion 2 | 15.8 | 1.32 |

Hardware: 2 vCPU cloud VM, no GPU, ONNX Runtime CPU. `x real time` > 1 means faster than the video.

Per line, direction and class:

- **overhead_cars / yolo11n / stride 1**: midline/northbound/car: gt 2, predicted 0; midline/southbound/car: gt 2, predicted 0
- **overhead_cars / yolo11s / stride 1**: midline/northbound/car: gt 2, predicted 0; midline/southbound/car: gt 2, predicted 0
- **overhead_cars / yolo11s / stride 2**: midline/northbound/car: gt 2, predicted 0; midline/southbound/car: gt 2, predicted 0
- **overhead_cars / yolo11s / stride 3**: midline/northbound/car: gt 2, predicted 0; midline/southbound/car: gt 2, predicted 0
- **parking_lot_demo / yolo11n / stride 1**: gate/entering/car: gt 2, predicted 1; gate/entering/person: gt 1, predicted 1
- **parking_lot_demo / yolo11s / stride 1**: gate/entering/car: gt 2, predicted 2; gate/entering/person: gt 1, predicted 1
- **parking_lot_demo / yolo11s / stride 2**: gate/entering/car: gt 2, predicted 2; gate/entering/person: gt 1, predicted 1
- **parking_lot_demo / yolo11s / stride 3**: gate/entering/car: gt 2, predicted 2; gate/entering/person: gt 1, predicted 1

## Domain shift: cars seen from directly above

Frames of `overhead_cars` where a car is visible, and how often the model labels one as `car`
(confidence >= 0.35). The most frequent labels show what it predicts instead.

| Model | Frames with a car | Car recall | Most frequent labels |
|---|---:|---:|---|
| yolo11n | 136 | 11% | cell phone (96), car (15), cup (3) |
| yolo11s | 136 | 20% | cell phone (88), car (31), boat (13) |
