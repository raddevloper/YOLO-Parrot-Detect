import argparse
import os
import cv2
from ultralytics import YOLO

def parse_args():
    p = argparse.ArgumentParser(description="YOLO Video Detector")
    p.add_argument("--model", type=str, default="yolov8s.pt", help="YOLO model path/name")
    p.add_argument("--source", type=str, required=True, help="Path to input video (use quotes if it has spaces)")
    p.add_argument("--save", type=str, default="outputs/output.mp4", help="Path to save annotated video")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    return p.parse_args()

def main():
    args = parse_args()
    model = YOLO(args.model)

    src = os.path.expanduser(args.source)
    out = os.path.expanduser(args.save)
    out_dir = os.path.dirname(out) or "."
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isfile(src):
        print(f"❌ Video not found: {src}")
        print("[i] Tips:")
        print("   • If the filename has spaces, wrap it in quotes.")
        print('     Example: --source "Indian Ringneck-video.mp4"')
        print("   • Or use an absolute path.")
        print("     Example: --source \"/Users/yourname/Downloads/Indian_Ringneck-video.mp4\"")
        return

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {src}")
        print("[i] Try re-encoding the video to mp4/h264 if format is unsupported.")
        return

    fps   = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 25.0  # fallback if metadata is missing
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)  or 1280)
    height= int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(out, fourcc, fps, (width, height))

    frame_idx = 0
    print("[i] Processing video... Press 'q' to stop preview early.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
        plotted = results[0].plot()

        # Ensure size matches writer (some videos change size mid-stream)
        if plotted.shape[1] != width or plotted.shape[0] != height:
            plotted = cv2.resize(plotted, (width, height))

        out_writer.write(plotted)

        # Optional live preview
        cv2.imshow("YOLO-Parrot-Detect — Video", plotted)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[i] Stopped by user")
            break

        frame_idx += 1

    cap.release()
    out_writer.release()
    cv2.destroyAllWindows()
    print(f"✅ Saved video: {out}")

if __name__ == "__main__":
    main()
