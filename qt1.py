import cv2
import mediapipe as mp
import face_recognition
import numpy as np
import os
import time
import sqlite3
import math
import threading
from datetime import datetime

# ==========================================
# QUẢN LÝ THƯ VIỆN QUÉT QR
# ==========================================
try:
    from pyzbar.pyzbar import decode
    HAS_PYZBAR = True
except Exception as e: 
    print(f"⚠️ Lỗi khởi tạo pyzbar: {e}")
    print("-> Tự động lùi về sử dụng bộ quét QR mặc định của OpenCV.")
    HAS_PYZBAR = False

# ==========================================
# CONFIG & DATABASE (Chạy lần đầu)
# ==========================================
KNOWN_FACES_DIR = "known_faces"
VIDEO_DIR = "videos"
os.makedirs(VIDEO_DIR, exist_ok=True)

def init_db():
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
    conn.close()

init_db()

# ==========================================
# LOAD FACE
# ==========================================
known_face_encodings = []
known_face_names = []

if os.path.exists(KNOWN_FACES_DIR):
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
# MEDIAPIPE HAND & CAMERA & QR (OPENCV)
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
# Đã xóa trạng thái WAIT_QR để gộp chung vào RECORDING
RECORDING = "RECORDING"    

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

face_bottom_y = None 

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def get_distance(pt1, pt2):
    return math.sqrt((pt1.x - pt2.x)**2 + (pt1.y - pt2.y)**2)

def check_hand_pose(hand_landmarks):
    wrist = hand_landmarks.landmark[0]
    
    tips = [8, 12, 16, 20]
    mcps = [5, 9, 13, 17] 
    
    fingers_folded = []
    for tip, mcp in zip(tips, mcps):
        tip_dist = get_distance(hand_landmarks.landmark[tip], wrist)
        mcp_dist = get_distance(hand_landmarks.landmark[mcp], wrist)
        fingers_folded.append(tip_dist < mcp_dist)
        
    thumb_tip = hand_landmarks.landmark[4]
    index_mcp = hand_landmarks.landmark[5]
    pinky_mcp = hand_landmarks.landmark[17]
    
    dist_thumb_to_index = get_distance(thumb_tip, index_mcp)
    dist_thumb_to_pinky = get_distance(thumb_tip, pinky_mcp)
    
    if not any(fingers_folded) and dist_thumb_to_pinky > 0.15:
        return "OPEN_5"
        
    if all(fingers_folded) and dist_thumb_to_index < 0.12: 
        return "FIST"
        
    return "UNKNOWN"

def recognize_and_get_shoulder_line(frame):
    global face_bottom_y
    small = cv2.resize(frame, (0,0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb_small)
    
    if len(locations) > 0:
        top, right, bottom, left = locations[0]
        face_bottom_y = bottom * 4 
        
        encodings = face_recognition.face_encodings(rgb_small, locations)
        if len(encodings) > 0:
            matches = face_recognition.compare_faces(known_face_encodings, encodings[0])
            face_distances = face_recognition.face_distance(known_face_encodings, encodings[0])
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    return known_face_names[best_match_index]
    return None

def scan_qr(frame):
    if HAS_PYZBAR:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        decoded_objs = decode(gray)
        for obj in decoded_objs:
            data = obj.data.decode('utf-8')
            points = obj.polygon
            if len(points) == 4:
                pts = np.array(points, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], True, (0, 255, 0), 3)
            return data
        return None
    else:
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
    print(f"[THREAD] Đang upload: {video_path}")
    time.sleep(2) # Giả lập độ trễ mạng
    return "https://drive.google.com/fake_link_processed"

# ==========================================
# THREADING BACKGROUND TASK (ĐA LUỒNG)
# ==========================================
def process_final_video(input_path, output_path, emp, qr, start_t, end_t):
    print(f"[THREAD] Đang chèn Metadata vào: {output_path}...")
    cap_temp = cv2.VideoCapture(input_path)
    fps = cap_temp.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps): fps = 20.0
        
    width = int(cap_temp.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_temp.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Dùng chuẩn XVID (.avi) để đảm bảo tương thích 100% với Windows
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    while cap_temp.isOpened():
        ret, frame = cap_temp.read()
        if not ret: break
        
        cv2.rectangle(frame, (10, 10), (620, 190), (0, 0, 0), -1)
        cv2.putText(frame, f"EMPLOYEE : {emp}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"ORDER QR : {qr}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"START    : {start_t}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"END      : {end_t}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "STATUS   : COMPLETED & VERIFIED", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        out.write(frame)
        
    cap_temp.release()
    out.release()
    if os.path.exists(input_path):
        os.remove(input_path)
    print(f"[THREAD] Hoàn tất Render!")

def background_post_processing(temp_vid, final_vid, emp, qr_code, start_t, end_t):
    try:
        process_final_video(temp_vid, final_vid, emp, qr_code, start_t, end_t)
        drive_link = upload_to_drive(final_vid)
        
        local_conn = sqlite3.connect("packing_history.db")
        local_cursor = local_conn.cursor()
        local_cursor.execute("""
        INSERT INTO packing_history (employee, order_code, start_time, end_time, video_path)
        VALUES (?, ?, ?, ?, ?)
        """, (emp, qr_code, start_t, end_t, drive_link))
        local_conn.commit()
        local_conn.close()
        
        print(f"[THREAD-SUCCESS] Đã lưu thành công dữ liệu đơn {qr_code} lên Server!")
    except Exception as e:
        print(f"[THREAD-ERROR] Lỗi trong quá trình xử lý ngầm: {e}")

# ==========================================
# DRAW LIVE OVERLAY
# ==========================================
def draw_live_overlay(frame):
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
    pure_frame = frame.copy()

    # 1. KHUÔN MẶT & ĐƯỜNG MỐC VAI
    if state == WAIT_FACE:
        name = recognize_and_get_shoulder_line(frame)
        if name:
            employee_name = name
            print("Nhân viên xác thực:", employee_name)
            state = WAIT_START

    if face_bottom_y is not None:
        cv2.line(frame, (0, face_bottom_y), (w, face_bottom_y), (0, 165, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "SHOULDER LINE REF", (10, face_bottom_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

    # 2. XỬ LÝ NHẬN DIỆN TAY VIA MEDIAPIPE
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    
    hand_pose = "UNKNOWN"
    is_above_shoulder = False
    
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            hand_pose = check_hand_pose(hand_landmarks)
            
            wrist_y = hand_landmarks.landmark[0].y * h
            if face_bottom_y is not None and wrist_y < face_bottom_y:
                is_above_shoulder = True

    # 3. KÍCH HOẠT QUY TRÌNH (XÒE 5 NGÓN + CAO HƠN VAI) -> CHUYỂN THẲNG SANG RECORDING
    if state == WAIT_START:
        if hand_pose == "OPEN_5" and is_above_shoulder:
            if start_detect_time is None:
                start_detect_time = time.time()
            elapsed = time.time() - start_detect_time
            cv2.putText(frame, f"HOLD START: {max(0.0, START_HOLD - elapsed):.1f}s", (850, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

            if elapsed >= START_HOLD:
                start_time_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # Lưu file .avi để Windows tự đọc được mượt mà
                temp_video_path = os.path.join(VIDEO_DIR, f"RAW_TEMP_{timestamp}.avi")
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                video_writer = cv2.VideoWriter(temp_video_path, fourcc, 20, (w, h))
                
                state = RECORDING
                print("Bắt đầu quy trình ghi hình & quét QR liên tục...")
        else:
            start_detect_time = None

    # 4 & 5. GHI HÌNH ĐÓNG GÓI + QUÉT QR LIÊN TỤC + ĐỢI NẮM TAY KẾT THÚC
    elif state == RECORDING:
        video_writer.write(pure_frame) 
        
        # --- LOGIC MỚI: QUÉT QR LIÊN TỤC TRONG LÚC QUAY ---
        qr_data = scan_qr(frame)
        if qr_data:
            # Hễ có mã mới xuất hiện là ghi đè lên biến order_code
            order_code = qr_data
            cv2.putText(frame, "NEW QR DETECTED!", (800, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        # Hiển thị UI hướng dẫn
        if order_code is None:
            cv2.putText(frame, "PLEASE SHOW QR CODE", (800, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        else:
            cv2.putText(frame, "QC RECORDING...", (800, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)
            cv2.putText(frame, f"CURRENT QR: {order_code}", (800, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # --- LOGIC KẾT THÚC BẰNG NẮM ĐẤM ---
        if hand_pose == "FIST" and is_above_shoulder:
            if end_detect_time is None:
                end_detect_time = time.time()
            elapsed = time.time() - end_detect_time
            cv2.putText(frame, f"HOLD END: {max(0.0, END_HOLD - elapsed):.1f}s", (850, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

            if elapsed >= END_HOLD:
                end_time_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                video_writer.release() 
                
                # Tại thời điểm chốt sổ, order_code chính là mã cuối cùng camera nhìn thấy!
                final_qr = order_code if order_code else "UNKNOWN_QR"
                final_name = f"{final_qr}_{employee_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
                final_path = os.path.join(VIDEO_DIR, final_name)
                
                print(f"Đã chốt mã QR cuối cùng: {final_qr}")
                print("Đẩy tác vụ xuất video vào luồng xử lý ngầm (Background Thread)...")
                threading.Thread(
                    target=background_post_processing, 
                    args=(temp_video_path, final_path, employee_name, final_qr, start_time_text, end_time_text),
                    daemon=True
                ).start()

                employee_name = None
                order_code = None
                start_time_text = None
                end_time_text = None
                start_detect_time = None
                end_detect_time = None
                temp_video_path = None
                face_bottom_y = None
                state = WAIT_FACE
        else:
            end_detect_time = None

    draw_live_overlay(frame)
    cv2.putText(frame, "ESC = EXIT SYSTEM", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.imshow("AI PACKING QC SYSTEM", frame)

    if cv2.waitKey(1) == 27: break

cap.release()
if video_writer: video_writer.release()
cv2.destroyAllWindows()