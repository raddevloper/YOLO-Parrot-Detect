import argparse
import cv2
from ultralytics import YOLO

def parse_args():
    p = argparse.ArgumentParser(description="YOLO Webcam Detector")
    p.add_argument("--model", type=str, default="yolov8s.pt", help="YOLO model path/name")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    p.add_argument("--cam", type=int, default=0, help="Camera index (0 = default webcam)")
    return p.parse_args()

def main():
    args = parse_args()
    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("❌ Cannot access webcam (try --cam 1 or 2)")
        return

    # Try higher resolution for better accuracy
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("[i] Press 'q' to quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("❌ Failed to read frame from webcam")
            break

        results = model(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, stream=True)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                label = model.names.get(cls, str(cls))
                conf = float(box.conf[0])

                if conf >= 0.10:  # draw low conf for debugging; raise after you’re happy
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(20, y1-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("YOLO-Parrot-Detect — Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


