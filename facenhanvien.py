import cv2
import os
import face_recognition
import time

# --- CẤU HÌNH THƯ MỤC ---
FOLDER_FACES = "known_faces"

if not os.path.exists(FOLDER_FACES):
    os.makedirs(FOLDER_FACES)

def main():
    print("="*40)
    print("   CHƯƠNG TRÌNH ĐĂNG KÝ TỰ ĐỘNG (ANTI-DUPLICATE)")
    print("="*40)
    
    # 1. Nhập mã nhân viên từ bàn phím
    emp_id = input("Nhập mã nhân viên (VD: NV01): ").strip()
    
    if not emp_id:
        print("[LỖI] Mã nhân viên không được để trống!")
        return

    save_path = os.path.join(FOLDER_FACES, f"{emp_id}.jpg")
    
    if os.path.exists(save_path):
        print(f"\n[CẢNH BÁO] Mã '{emp_id}' đã có dữ liệu. Tiếp tục sẽ ghi đè ảnh cũ.")
        confirm = input("Bạn có muốn tiếp tục không? (y/n): ").strip().lower()
        if confirm != 'y':
            print("Đã hủy quá trình.")
            return

    # ==========================================
    # BƯỚC BẢO MẬT: TẢI TRƯỚC DỮ LIỆU ĐỂ CHỐNG TRÙNG LẶP
    # ==========================================
    print("\n[INFO] Đang tải cơ sở dữ liệu để kiểm tra trùng lặp...")
    existing_encodings = []
    existing_names = []
    
    for filename in os.listdir(FOLDER_FACES):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            filepath = os.path.join(FOLDER_FACES, filename)
            try:
                img = face_recognition.load_image_file(filepath)
                encs = face_recognition.face_encodings(img)
                if len(encs) > 0:
                    existing_encodings.append(encs[0])
                    existing_names.append(os.path.splitext(filename)[0])
            except:
                pass
    print(f"[INFO] Đã tải {len(existing_names)} khuôn mặt có sẵn.")

    # 2. Mở Camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n[HƯỚNG DẪN TRÊN CAMERA]")
    print("- Vui lòng giữ khuôn mặt trong khung hình.")
    print("- Hệ thống sẽ tự động quét và lưu khi đủ điều kiện.")
    print("- Nhấn phím 'q' để hủy và thoát.")

    last_check_time = time.time()
    check_interval = 1.0  
    status_text = "DANG QUET TU DONG..."
    status_color = (0, 255, 255) 

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[LỖI] Không thể đọc luồng camera.")
            break

        display_frame = frame.copy()
        current_time = time.time()
        
        height, width, _ = display_frame.shape
        cv2.rectangle(display_frame, (width//4, height//6), (width*3//4, height*5//6), status_color, 2)
        cv2.putText(display_frame, f"ID: {emp_id} | {status_text}", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        # 3. LOGIC TỰ ĐỘNG QUÉT
        if current_time - last_check_time > check_interval:
            last_check_time = current_time
            
            temp_path = "temp_check.jpg"
            cv2.imwrite(temp_path, frame) 
            
            try:
                check_image = face_recognition.load_image_file(temp_path)
                face_locations = face_recognition.face_locations(check_image)
                
                # QUY TẮC 1: CHỈ NHẬN DIỆN KHI CÓ DUY NHẤT 1 NGƯỜI
                if len(face_locations) == 0:
                    status_text = "KHONG THAY MAT! Nhin thang vao camera."
                    status_color = (0, 0, 255) 
                    os.remove(temp_path)
                    
                elif len(face_locations) > 1:
                    status_text = "QUA NHIEU NGUOI! Vui long dung 1 minh."
                    status_color = (0, 0, 255) 
                    os.remove(temp_path)
                    
                else:
                    # QUY TẮC 2: KHÔNG NHẬN DIỆN 1 NGƯỜI 2 LẦN (CHỐNG TRÙNG ID)
                    new_encoding = face_recognition.face_encodings(check_image, face_locations)[0]
                    
                    if len(existing_encodings) > 0:
                        matches = face_recognition.compare_faces(existing_encodings, new_encoding, tolerance=0.5)
                        
                        if True in matches:
                            matched_index = matches.index(True)
                            matched_id = existing_names[matched_index]
                            
                            # Nếu mặt này đã đăng ký cho người khác -> Từ chối
                            if matched_id != emp_id:
                                status_text = f"LOI: Mat da dang ky cho ID '{matched_id}'!"
                                status_color = (0, 0, 255)
                                os.remove(temp_path)
                                continue # Bỏ qua bước lưu ảnh bên dưới

                    # ĐÃ ĐỦ ĐIỀU KIỆN (1 người & Chưa từng bị trùng)
                    status_text = "DA THU THAP THANH CONG!"
                    status_color = (0, 255, 0) 
                    cv2.putText(display_frame, status_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
                    cv2.imshow("Dang ky khuon mat tu dong", display_frame)
                    cv2.waitKey(500) 
                    
                    if os.path.exists(save_path):
                        os.remove(save_path)
                        
                    os.rename(temp_path, save_path)
                    print(f"\n ✅ [THÀNH CÔNG] Đã lưu dữ liệu khuôn mặt cho: {emp_id}")
                    break 
                    
            except Exception as e:
                print(f" ❌ [LỖI HỆ THỐNG] {e}")
                if os.path.exists(temp_path):
                    os.remove(temp_path)

        cv2.imshow("Dang ky khuon mat tu dong", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[HỆ THỐNG] Đã hủy đăng ký.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()