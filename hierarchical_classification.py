import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input

# --- 1. 모델 로드 ---
print("모델 로딩 중...")
model_1 = load_model('vgg16_garbage_best.h5')   # 1차 모델 (O vs R)
model_2 = load_model('vgg16_detailed_best.h5')  # 2차 모델 (Food vs Egg vs Coffee)

# 클래스 이름 정의 (학습 시 인덱스 순서와 일치해야 함)
class_names_2 = ["Pure Food", "Eggshells", "Coffee Grounds"]

def predict_waste(img_path):
    # 이미지 전처리
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    # --- Step 1: 1차 모델 추론 ---
    pred_1 = model_1.predict(x, verbose=0)
    
    # 1차 모델 결과 판단 (예: 0이 Organic, 1이 Recycle인 경우)
    if pred_1[0][0] > 0.5:
        return "♻️ [결과] 재활용 쓰레기 (Recycle)"
    
    else:
        # --- Step 2: 2차 모델 추론 (유기물일 때만 실행) ---
        print("-> 유기물 감지됨. 정밀 분석 진행 중...")
        pred_2 = model_2.predict(x, verbose=0)
        res_idx = np.argmax(pred_2[0]) # 확률이 가장 높은 인덱스 선택
        
        final_result = class_names_2[res_idx]
        
        if final_result == "Pure Food":
            return "🍎 [결과] 음식물 쓰레기 (사료/퇴비 활용 가능)"
        elif final_result == "Eggshells":
            return "🥚 [결과] 일반 폐기물 (인천/서울 기준: 달걀 껍데기는 일반 쓰레기)"
        else:
            return "☕ [결과] 일반 폐기물 (인천/서울 기준: 커피 가루는 일반 쓰레기)"

# --- 실행 예시 ---
test_img = "test_image.jpg" # 테스트할 이미지 경로
result = predict_waste(test_img)
print("-" * 30)
print(result)