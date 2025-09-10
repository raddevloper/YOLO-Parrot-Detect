# YOLO-Parrot-Detect

Real-time object detection using **YOLOv8** on webcam, images, or videos.  
> Note: COCO models label parrots as **`bird`** (there is no `parrot` class by default).

## Install (no virtualenv)
```bash
pip install -r requirements.txt
#How to Run
1️⃣ Webcam Detection

Run YOLO on your webcam in real time:
python detect_webcam.py
#Optional arguments:
--model yolov8s.pt (default: yolov8s.pt, use yolov8n.pt for faster/smaller)

--conf 0.25 (confidence threshold)

--iou 0.5 (IoU threshold)

--imgsz 640 (input image size)

--cam 0 (camera index, default webcam is 0)
#Example:
python detect_webcam.py --model yolov8s.pt --conf 0.20 --cam 0
##Press q to quit.
------
##2️⃣-Image Detection

Detect objects in a single image:
python detect_image.py --source parrot.png --save outputs/parrot_result.jpg

-----
#3️⃣ Video Detection
Run YOLO on a video file and save the annotated output:
python detect_video.py --source input.mp4 --save outputs/output.mp4

##Preview window shows live detection; press q to stop early.
##Annotated video is always saved to the --save path.
## 📹 Video Source Attribution
The sample video `video.mp4` used in this repository was downloaded from the **@parrotMedia** YouTube channel.  

This content is included **for educational and demonstration purposes only** (object detection with YOLO).  
I do not claim ownership of the original video. All rights remain with the original creator.# YOLO-Parrot-Detect
