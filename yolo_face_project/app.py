import os
import cv2
from ultralytics import YOLO, settings

def main():
    settings.update({'weights_dir': os.getcwd()})

    model = YOLO('yolov8n.pt') 

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Kamera tidak dapat diakses!")
        return

    print("[SUKSES] Deteksi berjalan aktif!")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.2, classes=0, verbose=False)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
                label = f"Manusia: {conf*100:.0f}%"
              
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                            0.6, (0, 255, 0), 2)

        cv2.imshow('Deteksi Manusia Real-Time YOLOv8', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()