import cv2
import os
from ultralytics import YOLO

def main():
    model = YOLO("yolov8s.pt")  # use yolov8s for better accuracy than yolov8n

    # Default source = parrot.png in the project folder
    src = "parrot.png"
    out = "outputs/parrot_result.jpg"

    # Make sure output folder exists
    os.makedirs(os.path.dirname(out), exist_ok=True)

    if not os.path.isfile(src):
        print(f"❌ Image not found: {src}")
        return

    results = model(src, imgsz=640, conf=0.25, iou=0.5)
    if not results:
        print("❌ No results returned by YOLO")
        return

    plotted = results[0].plot()
    cv2.imwrite(out, plotted)
    print(f"✅ Saved result to: {out}")

    # Show the detection result
    cv2.imshow("YOLO-Parrot-Detect — Image", plotted)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
