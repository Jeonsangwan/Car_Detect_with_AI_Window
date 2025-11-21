from ultralytics import YOLO
import cv2, time

# --- YOLO 모델 불러오기 ---
# ★ 여기 경로를 네가 학습한 best.pt로 바꿔줘 (윈도우/맥 경로)
model = YOLO("C:/Users/wjstk/PycharmProjects/Car_Detect_with_AI/runs/detect/train5/weights/best.pt")

# --- 동영상 열기 ---
# ★ 여기 경로를 네가 테스트할 동영상 파일 경로로 바꿔줘
# 예: "C:/Users/xxx/Videos/sample_road.mp4" 또는 "/Users/.../road.mp4"
video_path = "C:/Users/wjstk/PycharmProjects/Car_Detect_with_AI/SampleVideo_LowQuality.mp4"
cap = cv2.VideoCapture(video_path)

# --- 실제 거리 (선 사이 10m) ---
REAL_DIST_M = 1.0
LINE_TOP = 500      # 프레임에서 첫 번째 선 y좌표
LINE_BOTTOM = 550   # 두 번째 선 y좌표 (위와 실제로 10m 차이라고 가정)

# 차량별 시간/속도 저장용
last_cross_time = {}    # 차량별 첫 번째 선 통과 시간
last_speed_per_car = {} # 차량별 마지막 속도
last_speed_global = None  # 화면 왼쪽 위에 보여줄 전체 최근 속도

# --- 차량 속도 계산 함수 ---
def check_and_measure(car_id, cy):
    """
    car_id: 차량을 구분하는 ID (여기서는 단순히 for문의 i 사용)
    cy: 차량 중심의 y좌표
    """
    now = time.time()

    # 첫 번째 선(LINE_TOP ~ LINE_BOTTOM 사이)을 지날 때 시간 저장
    if LINE_TOP < cy < LINE_BOTTOM:
        if car_id not in last_cross_time:
            last_cross_time[car_id] = now

    # 두 번째 선을 완전히 지나가면 속도 계산
    if cy >= LINE_BOTTOM and car_id in last_cross_time:
        t1 = last_cross_time.pop(car_id)
        dt = now - t1
        if dt > 0:
            speed_kmh = (REAL_DIST_M / dt) * 3.6
            return speed_kmh
    return None

# --- 바닥 신호 제어 ---
def decide_signal(ped_signal, speed):
    if ped_signal != "GREEN":
        return "OFF"
    if speed is None:
        return "GREEN"
    if speed <= 30:
        return "GREEN"
    elif speed <= 50:
        return "YELLOW_BLINK_FAST"
    else:
        return "RED_BLINK_FAST"

# --- 시각화용 함수 ---
def draw_floor_signal(frame, mode):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = 10, h - 70, 200, h - 10

    color = (0, 255, 0)
    text = "GREEN"

    if mode == "YELLOW_BLINK_FAST":
        color, text = (0, 255, 255), "YELLOW BLINK"
    elif mode == "RED_BLINK_FAST":
        color, text = (0, 0, 255), "RED BLINK"
    elif mode == "OFF":
        color, text = (50, 50, 50), "OFF"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
    cv2.putText(frame, text, (x1 + 10, y1 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

# --- 메인 루프 ---
while True:
    ret, frame = cap.read()
    if not ret:
        # 동영상 끝나면 종료
        break

    h, w = frame.shape[:2]

    # YOLO 추론
    results = model(frame)
    boxes = results[0].boxes.xyxy
    classes = results[0].boxes.cls

    for i, box in enumerate(boxes):
        cls_id = int(classes[i])

        # car 클래스만 사용 (class id 0이 car라고 가정)
        # car 클래스만
        if cls_id == 0:
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            # ROI: 선 근처가 아니면 아예 무시
            if cy < LINE_TOP - 100 or cy > LINE_BOTTOM + 200:
                continue

            car_id = i  # 간단히 for문의 index로 차량 구분

            # 속도 계산
            speed = check_and_measure(car_id, cy)

            # 이번 프레임에 속도가 계산되면 저장
            if speed is not None:
                last_speed_per_car[car_id] = speed
                last_speed_global = speed
                print(f"[car {car_id}] speed = {speed:.2f} km/h")

            # 차량 바운딩 박스 그리기
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # 이 차량에 대해 마지막 속도 표시
            if car_id in last_speed_per_car:
                s = last_speed_per_car[car_id]
                cv2.putText(frame, f"{s:.1f} km/h", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # 보행자 신호는 일단 항상 GREEN 가정
    mode = decide_signal("GREEN", last_speed_global)
    draw_floor_signal(frame, mode)

    # 기준선 시각화 (프레임 너비 w 사용)
    cv2.line(frame, (0, LINE_TOP), (w, LINE_TOP), (255, 0, 255), 2)
    cv2.line(frame, (0, LINE_BOTTOM), (w, LINE_BOTTOM), (255, 0, 255), 2)

    # 화면 왼쪽 위에 전체 최근 속도 표시
    if last_speed_global is not None:
        txt = f"speed: {last_speed_global:.1f} km/h"
    else:
        txt = "speed: -- km/h"
    cv2.putText(frame, txt, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Speed Detection (Video)", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
