from ultralytics import YOLO

# 1. Load your best-trained model
# This path comes directly from the folder in your screenshot
model = YOLO(r'D:\fire\fire\runs\detect\yolov8_fire_model15\weights\best.pt')


metrics = model.val(data='data.yaml', split='val', imgsz=640)


print(f"mAP50-95: {metrics.box.map}")  
print(f"mAP50: {metrics.box.map50}")  
print(f"Precision: {metrics.box.p[0]}")
print(f"Recall: {metrics.box.r[0]}")   
print(f"F1-Score: {metrics.box.f1[0]}") 