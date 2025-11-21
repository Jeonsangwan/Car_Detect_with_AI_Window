from ultralytics import YOLO

def main():
    model = YOLO(r"C:\Users\wjstk\PycharmProjects\Car_Detect_with_AI\runs\detect\car-only\weights\best.pt")

    model.train(
        data=r"C:\Users\wjstk\PycharmProjects\Car_Detect_with_AI\data.yaml",  # 절대경로면 더 안전
        epochs=50,
        imgsz=1280,
        batch=8,
        device=0,          # 0번 GPU 사용
        workers=0,         # 🔸 윈도우 에러 피하려면 처음엔 0으로 (멀티프로세싱 끔)
        degrees=10,
        translate=0.2,
        scale=0.5,
        shear=5.0,
        perspective=0.001,
        flipud=0.1,
        mosaic=1.0,
        mixup=0.1
    )

if __name__ == "__main__":
    main()
