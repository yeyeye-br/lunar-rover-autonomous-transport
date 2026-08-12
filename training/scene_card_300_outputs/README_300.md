# scene_card 300 epoch training output

Base model: C:\scene_card_train_work\scene_card_base.pt
Dataset: C:\scene_card_train_work\scene_card_yolo_dataset
Epochs: 300
Image size: 640
Batch size: 32
Output run: C:\scene_card_train_work\runs\scene_card_finetune_300_c

Files:
- scene_card.pt: YOLOv5 PyTorch best checkpoint, copied from weights/best.pt
- scene_card.wts: TensorRTx YOLOv5 v7 compatible weights; includes model.24.strides
- scene_card.onnx: ONNX export of best checkpoint
- classes.names: class order used by ROS node
- training_results_300.csv: full training metrics

Final best.pt validation from training log:
all: P=0.613, R=0.775, mAP50=0.721, mAP50-95=0.570

Jetson engine build reminder:
copy scene_card.wts and classes.names into the Jetson engine builder, then build/install scene_card.engine and matching scene_card_libmyplugins.so together.
