import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
from sklearn.metrics import classification_report
import shutil

def evaluate_and_find_errors(test_base_path, model_path="vgg16_garbage_best.h5"):
    model = load_model(model_path)
    
    y_true = []
    y_pred = []
    errors = [] # 오답 정보를 담을 리스트
    
    classes = {"O": 0, "R": 1}
    inv_classes = {0: "Organic", 1: "Recycle"} # 파일명 생성용
    
    print("🔍 추론 및 오답 분석을 시작합니다...")
    
    for class_name, class_idx in classes.items():
        folder_path = os.path.join(test_base_path, class_name)
        if not os.path.exists(folder_path):
            print(f"⚠️ 경고: {folder_path} 경로를 찾을 수 없습니다.")
            continue
            
        file_list = [f for f in os.listdir(folder_path) if f.endswith((".jpg", ".png", ".jpeg"))]
        print(f"[{class_name}] 폴더 분석 중: {len(file_list)}장")
        
        for file_name in file_list:
            img_path = os.path.join(folder_path, file_name)
            
            # 1. 이미지 전처리
            img = image.load_img(img_path, target_size=(224, 224))
            x = image.img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)
            
            # 2. 예측
            preds = model.predict(x, verbose=0)
            pred_idx = 1 if preds[0][0] > 0.5 else 0
            
            # 3. 데이터 저장
            y_true.append(class_idx)
            y_pred.append(pred_idx)
            
            # 🌟 오답 발생 시 정보 저장
            if pred_idx != class_idx:
                errors.append({
                    "filename": file_name,
                    "actual": inv_classes[class_idx],
                    "predicted": inv_classes[pred_idx],
                    "path": img_path
                })
            
    # 4. 성능 보고서 출력
    print("\n" + "="*50)
    print("📊 [최종 성능 보고서]")
    print(classification_report(y_true, y_pred, target_names=["Organic (O)", "Recycle (R)"]))
    print("="*50)
    
    return errors, y_true, y_pred

# --- 메인 실행부 ---
if __name__ == "__main__":
    test_image_path = "DATASET/TEST" # 테스트 데이터 경로 확인 필요
    
    # 1. 추론 실행 및 오답 리스트 획득
    errors, y_true, y_pred = evaluate_and_find_errors(test_image_path)

    # 2. 🌟 [질문하신 오답 이미지 복사 로직] 🌟
    if errors:
        # 오답 이미지를 모을 폴더 생성 (이미 있으면 덮어쓰지 않음)
        output_folder = "error_analysis"
        os.makedirs(output_folder, exist_ok=True)
        
        print(f"\n📂 오답 이미지 정리 중... ({output_folder} 폴더)")
        
        for i, err in enumerate(errors):
            # 파일명 형식: "정답_to_예측_기존파일명.jpg"
            # 예: Organic_to_Recycle_photo123.jpg
            new_name = f"{err['actual']}_to_{err['predicted']}_{err['filename']}"
            destination = os.path.join(output_folder, new_name)
            
            # 파일 복사 수행
            shutil.copy(err['path'], destination)

        print(f"✅ 완료! 총 {len(errors)}장의 오답 이미지가 '{output_folder}'에 저장되었습니다.")
    else:
        print("\n🎉 모든 문제를 맞췄습니다! 오답이 없습니다.")