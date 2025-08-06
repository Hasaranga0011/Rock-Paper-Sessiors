# collect_images.py
import cv2, os, time, argparse

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def collect(label, target_count=300, save_root="data", box_size=300, cam=0, delay=0.2):
    save_dir = os.path.join(save_root, label)
    ensure_dir(save_dir)
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    count = len([f for f in os.listdir(save_dir) if f.endswith('.jpg')])
    print(f"Starting for label '{label}'. Already have {count} images. Need {target_count} total.")
    capturing = False
    last_save = 0

    while count < target_count:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # mirror
        h, w = frame.shape[:2]
        x1 = w // 2 - box_size // 2
        y1 = h // 2 - box_size // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f"Label: {label}  Count: {count}/{target_count}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, "Press 's' to start/stop capture, 'q' to quit", (10,h-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        cv2.imshow("Capture", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            capturing = not capturing
            print("Capturing:", capturing)
            time.sleep(0.3)
        elif key == ord('q'):
            break

        if capturing and (time.time() - last_save) > delay:
            roi = frame[y1:y2, x1:x2]
            filename = os.path.join(save_dir, f"{label}_{count:04d}.jpg")
            cv2.imwrite(filename, roi)
            count += 1
            last_save = time.time()

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="rock/paper/scissors")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--save_root", default="data")
    args = parser.parse_args()
    collect(args.label, target_count=args.count, save_root=args.save_root)
