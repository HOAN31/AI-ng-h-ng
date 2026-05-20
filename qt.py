import cv2
import mediapipe as mp
import face_recognition
import numpy as np
import os
import time
import sqlite3
from datetime import datetime

# ==========================================
# CONFIG & DATABASE
# ==========================================
KNOWN_FACES_DIR = "known_faces"
VIDEO_DIR = "videos"
os.makedirs(VIDEO_DIR, exist_ok=True)

conn = sqlite3.connect("packing_history.db")
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS packing_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee TEXT,
    order_code TEXT,
    start_time TEXT,
    end_time TEXT,
    video_path TEXT
)
""")
conn.commit()

# ==========================================
# LOAD FACE
# ==========================================
known_face_encodings = []
known_face_names = []

for file in os.listdir(KNOWN_FACES_DIR):
    if file.endswith(".jpg") or file.endswith(".png"):
        path = os.path.join(KNOWN_FACES_DIR, file)
        image = face_recognition.load_image_file(path)
        encodings = face_recognition.face_encodings(image)
        if len(encodings) > 0:
            known_face_encodings.append(encodings[0])
            known_face_names.append(os.path.splitext(file)[0])
print("Loaded faces:", known_face_names)

# ==========================================
# MEDIAPIPE HAND & CAMERA & QR
# ==========================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

qr_detector = cv2.QRCodeDetector()

# ==========================================
# STATES & SYSTEM VARIABLES
# ==========================================
WAIT_FACE = "WAIT_FACE"
WAIT_START = "WAIT_START"
WAIT_QR = "WAIT_QR"        # Đã bắt đầu ghi hình tạm, đang chờ quét mã QR
RECORDING = "RECORDING"    # Đã quét xong mã QR, đang đóng gói hàng

state = WAIT_FACE

employee_name = None
order_code = None
video_writer = None
temp_video_path = None

start_detect_time = None
end_detect_time = None
start_time_text = None
end_time_text = None

START_HOLD = 1.5
END_HOLD = 1.5

# ==========================================
# FINGER COUNT & RECOGNITION FUNCTIONS
# ==========================================
def count_fingers(hand_landmarks):
    tips = [4, 8, 12, 16, 20]
    fingers = []
    if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[tips[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)
    for tip in tips[1:]:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers.count(1)

def recognize_face(frame):
    small = cv2.resize(frame, (0,0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb_small)
    encodings = face_recognition.face_encodings(rgb_small, locations)
    for encoding in encodings:
        matches = face_recognition.compare_faces(known_face_encodings, encoding)
        face_distances = face_recognition.face_distance(known_face_encodings, encoding)
        best_match_index = np.argmin(face_distances)
        if matches[best_match_index]:
            return known_face_names[best_match_index]
    return None

def scan_qr(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    data, bbox, _ = qr_detector.detectAndDecode(gray)
    if bbox is not None:
        bbox = bbox.astype(int)
        for i in range(len(bbox[0])):
            pt1 = tuple(bbox[0][i])
            pt2 = tuple(bbox[0][(i + 1) % len(bbox[0])])
            cv2.line(frame, pt1, pt2, (0,255,0), 3)
    return data if data else None

def upload_to_drive(video_path):
    print(f"[UPLOAD GOOGLE DRIVE]: {video_path}")
    return "https://drive.google.com/fake_link_processed"

# ==========================================
# FUNCTION: HẬU XỬ LÝ VIDEO CHÈN METADATA TĨNH
# ==========================================
def process_final_video(input_path, output_path, emp, qr, start_t, end_t):
    """
    Hàm đọc lại file video tạm thời, chèn toàn bộ thông tin hoàn chỉnh lên màn hình
    từ khung hình đầu tiên đến khung hình cuối cùng trước khi lưu chính thức.
    """
    print("-> Đang tiến hành xử lý chèn Metadata cố định vào video...")
    cap_temp = cv2.VideoCapture(input_path)
    
    fps = cap_temp.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps): fps = 20.0
        
    width = int(cap_temp.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_temp.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    while cap_temp.isOpened():
        ret, frame = cap_temp.read()
        if not ret: break
        
        # Tạo khối nền đen mờ góc trên bên trái để chữ hiển thị rõ ràng không bị lóa hình
        cv2.rectangle(frame, (10, 10), (620, 190), (0, 0, 0), -1)
        
        # Ghi đè toàn bộ thông tin hoàn chỉnh (Không còn tình trạng hiện trạng thái đang quét)
        cv2.putText(frame, f"EMPLOYEE : {emp}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"ORDER QR : {qr}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"START    : {start_t}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"END      : {end_t}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "STATUS   : COMPLETED & VERIFIED", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        out.write(frame)
        
    cap_temp.release()
    out.release()
    
    # Xóa video tạm thô sau khi xử lý thành công
    if os.path.exists(input_path):
        os.remove(input_path)
    print("-> Hoàn tất xử lý video QC thành phẩm!")

# ==========================================
# INTERACTIVE LIVE-VIEW OVERLAY (Dành cho màn hình tại bàn làm việc)
# ==========================================
def draw_live_overlay(frame):
    """Hiển thị động trạng thái trực tiếp cho nhân viên đóng hàng quan sát"""
    cv2.rectangle(frame, (10, 10), (500, 210), (50, 50, 50), -1)
    cv2.putText(frame, f"EMPLOYEE : {employee_name if employee_name else 'SCANNING...'}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"ORDER QR : {order_code if order_code else 'WAITING FOR QR...'}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"START    : {start_time_text if start_time_text else '-'}", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"SYS STATE: {state}", (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

# ==========================================
# MAIN LOOP
# ==========================================
while True:
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    # Tạo một bản sao frame thô hoàn toàn sạch để lưu vào video_writer (Tránh lưu các nét vẽ xương tay của MediaPipe)
    pure_frame = frame.copy()

    # 1. NHẬN DIỆN KHUÔN MẶT
    if state == WAIT_FACE:
        name = recognize_face(frame)
        if name:
            employee_name = name
            print("Nhân viên xác thực:", employee_name)
            state = WAIT_START

    # 2. NHẬN DIỆN TAY
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    finger_count = -1

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            finger_count = count_fingers(hand_landmarks)

    # 3. XỬ LÝ KHỞI ĐỘNG (Ra hiệu giơ 5 ngón tay)
    if state == WAIT_START:
        if finger_count == 5:
            if start_detect_time is None:
                start_detect_time = time.time()
            elapsed = time.time() - start_detect_time
            cv2.putText(frame, f"HOLD START: {max(0.0, START_HOLD - elapsed):.1f}s", (850, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

            if elapsed >= START_HOLD:
                # BẮT ĐẦU KÍCH HOẠT QUAY VIDEO TẠM NGAY LÚC NÀY
                start_time_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                temp_video_path = os.path.join(VIDEO_DIR, f"RAW_TEMP_{timestamp}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(temp_video_path, fourcc, 20, (w, h))
                
                state = WAIT_QR
                print("Bắt đầu quy trình ghi hình thô...")
        else:
            start_detect_time = None

    # 4. GHI HÌNH GIAI ĐOẠN QUÉT MÃ QR (Video thô bắt đầu lưu từ đây)
    elif state == WAIT_QR:
        video_writer.write(pure_frame) # Lưu frame sạch vào tệp tạm
        qr_data = scan_qr(frame)
        cv2.putText(frame, "DUA MA QR LEN CAMERA", (800, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

        if qr_data:
            order_code = qr_data
            state = RECORDING
            print("Đã nhận diện đơn hàng:", order_code)

    # 5. GHI HÌNH GIAI ĐOẠN ĐÓNG GÓI CHÍNH THỨC & CHỜ KẾT THÚC (Ra hiệu nắm đấm 0 ngón)
    elif state == RECORDING:
        video_writer.write(pure_frame) # Tiếp tục lưu dữ liệu đóng gói thô
        cv2.putText(frame, "DANG HIEN THI QC RECORDING", (800, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        if finger_count == 0:
            if end_detect_time is None:
                end_detect_time = time.time()
            elapsed = time.time() - end_detect_time
            cv2.putText(frame, f"HOLD END: {max(0.0, END_HOLD - elapsed):.1f}s", (850, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

            if elapsed >= END_HOLD:
                end_time_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                video_writer.release() # Đóng luồng file video thô tạm thời
                
                # Cấu trúc tên tệp chuẩn hóa: [Mã_QR]_[Tên_Nhân_Viên]_[Ngày_Giờ].mp4
                final_qr = order_code if order_code else "UNKNOWN_QR"
                final_name = f"{final_qr}_{employee_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                final_path = os.path.join(VIDEO_DIR, final_name)
                
                # CHẠY HÀM HẬU XỬ LÝ - ĐÓNG DẤU CHỮ LÊN VIDEO
                process_final_video(
                    input_path=temp_video_path,
                    output_path=final_path,
                    emp=employee_name,
                    qr=final_qr,
                    start_t=start_time_text,
                    end_t=end_time_text
                )

                # ĐỒNG BỘ ĐÁM MÂY (GOOGLE DRIVE)
                drive_link = upload_to_drive(final_path)

                # LƯU TRỮ METADATA VÀO SQLITE3
                cursor.execute("""
                INSERT INTO packing_history (employee, order_code, start_time, end_time, video_path)
                VALUES (?, ?, ?, ?, ?)
                """, (employee_name, final_qr, start_time_text, end_time_text, drive_link))
                conn.commit()
                print("Đã đồng bộ cơ sở dữ liệu hệ thống.")

                # RESET TOÀN BỘ TRẠNG THÁI HỆ THỐNG
                employee_name = None
                order_code = None
                start_time_text = None
                end_time_text = None
                start_detect_time = None
                end_detect_time = None
                temp_video_path = None
                state = WAIT_FACE
        else:
            end_detect_time = None

    # Hiển thị giao diện điều khiển nội bộ tại bàn làm việc
    draw_live_overlay(frame)
    cv2.putText(frame, "ESC = EXIT SYSTEM", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.imshow("AI PACKING QC SYSTEM", frame)

    if cv2.waitKey(1) == 27: break

# ==========================================
# CLEAN RELEASES
# ==========================================
cap.release()
if video_writer: video_writer.release()
conn.close()
cv2.destroyAllWindows()