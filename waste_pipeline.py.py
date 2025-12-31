import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input

class WasteClassifierPipeline:
    def __init__(self, model1_path, model2_path):
        print("🚀 모델 로딩 중...")
        # 각 모델을 독립적으로 로드
        self.model_main = load_model(model1_path)
        self.model_detail = load_model(model2_path)
        
        # 클래스 매핑 정의
        self.class_map_main = {0: "Organic", 1: "Recycle"}
        self.class_map_detail = {0: "Coffee Grounds", 1: "Eggshells", 2: "Pure Food"}

    def _preprocess(self, img_path):
        """이미지 전처리 (공통)"""
        img = image.load_img(img_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        return preprocess_input(x)

    def run_stage1(self, img_array):
        """1단계: 유기물 vs 재활용 분류"""
        pred = self.model_main.predict(img_array, verbose=0)
        # 0.5보다 크면 Recycle(1), 작으면 Organic(0)
        result_idx = 1 if pred[0][0] > 0.5 else 0
        confidence = pred[0][0] if result_idx == 1 else 1 - pred[0][0]
        return self.class_map_main[result_idx], confidence

    def run_stage2(self, img_array):
        """2단계: 음식물 상세 분류 (유기물일 때만 호출)"""
        pred = self.model_detail.predict(img_array, verbose=0)
        result_idx = np.argmax(pred[0])
        confidence = np.max(pred[0])
        return self.class_map_detail[result_idx], confidence

    def predict(self, img_path):
        """최종 추론 파이프라인 실행"""
        img_array = self._preprocess(img_path)
        
        # --- Stage 1 ---
        label_1, conf_1 = self.run_stage1(img_array)
        print(f"[Stage 1] 분류: {label_1} (확신도: {conf_1:.2%})")

        if label_1 == "Recycle":
            return {
                "final_label": "재활용 쓰레기",
                "is_food_waste": False,
                "guide": "분리배출함에 넣어주세요."
            }

        # --- Stage 2 (Stage 1 결과가 Organic일 때만 실행) ---
        label_2, conf_2 = self.run_stage2(img_array)
        print(f"[Stage 2] 상세 분류: {label_2} (확신도: {conf_2:.2%})")

        if label_2 == "Pure Food":
            return {
                "final_label": "음식물 쓰레기",
                "is_food_waste": True,
                "guide": "음식물 쓰레기 전용 봉투에 배출하세요."
            }
        else:
            # 달걀껍데기(Eggshells)나 커피가루(Coffee Grounds)인 경우
            guide_msg = f"{label_2}은(는) 유기물이지만 일반 쓰레기로 배출해야 합니다."
            return {
                "final_label": "일반 폐기물",
                "is_food_waste": False,
                "sub_type": label_2,
                "guide": guide_msg
            }

# --- 실전 사용 예시 ---
if __name__ == "__main__":
    # 모델 파일 경로 설정
    pipeline = WasteClassifierPipeline(
        model1_path='vgg16_garbage_best.h5', 
        model2_path='vgg16_detailed_best.h5'
    )

    # 테스트 이미지 경로
    test_image = "DATASET_SECONDARY/COFFEE_GROUNDS/000009.jpg" 
    
    final_report = pipeline.predict(test_image)
    
    print("\n" + "="*40)
    print(f"최종 분류 결과: {final_report['final_label']}")
    print(f"배출 안내: {final_report['guide']}")
    print("="*40)