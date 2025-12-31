import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input

def save_error_visual_reports(test_base_path, model_path="vgg16_garbage_best.h5", num_batches=5, items_per_batch=20):
    model = load_model(model_path)
    
    all_errors = []
    classes = {"O": 0, "R": 1}
    inv_classes = {0: "Organic", 1: "Recycle"}
    
    # 1. 오답 리포트를 저장할 폴더 생성
    output_folder = "error_visual_reports"
    os.makedirs(output_folder, exist_ok=True)
    
    print("🔍 전체 데이터에서 오답 이미지 수집 중...")
    max_needed = num_batches * items_per_batch
    
    # 데이터 수집 로직
    for class_name, class_idx in classes.items():
        folder_path = os.path.join(test_base_path, class_name)
        if not os.path.exists(folder_path): continue
        
        file_list = [f for f in os.listdir(folder_path) if f.endswith((".jpg", ".png", ".jpeg"))]
        
        for file_name in file_list:
            img_path = os.path.join(folder_path, file_name)
            img = image.load_img(img_path, target_size=(224, 224))
            x = image.img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)
            
            preds = model.predict(x, verbose=0)
            pred_idx = 1 if preds[0][0] > 0.5 else 0
            
            if pred_idx != class_idx:
                all_errors.append({
                    "path": img_path,
                    "actual": inv_classes[class_idx],
                    "predicted": inv_classes[pred_idx]
                })
            
            if len(all_errors) >= max_needed: break
        if len(all_errors) >= max_needed: break

    # 2. 20개씩 묶어서 이미지 파일로 저장
    if not all_errors:
        print("✅ 발견된 오답이 없습니다.")
        return

    print(f"📸 총 {len(all_errors)}개의 오답을 발견했습니다. 리포트 생성 중...")

    for b in range(num_batches):
        start_idx = b * items_per_batch
        end_idx = (b + 1) * items_per_batch
        batch_errors = all_errors[start_idx:end_idx]
        
        if not batch_errors: break

        # 4행 5열 그리드 설정
        fig, axes = plt.subplots(4, 5, figsize=(20, 18))
        fig.suptitle(f"Error Analysis Report - Batch {b+1}", fontsize=30, fontweight='bold', color='darkred')
        axes = axes.flatten()

        for i, err in enumerate(batch_errors):
            img = image.load_img(err['path'], target_size=(224, 224))
            axes[i].imshow(img)
            
            # 요청하신 위치(상단 여백)에 빨간색 텍스트 표시
            axes[i].text(0, -10, f"Actual: {err['actual']}\nPred: {err['predicted']}", 
                         color='red', fontsize=12, fontweight='bold', ha='left', va='bottom')
            
            axes[i].axis('off')

        # 빈 칸 숨기기
        for j in range(len(batch_errors), len(axes)):
            axes[j].axis('off')

        # 이미지 파일로 저장
        save_path = os.path.join(output_folder, f"error_report_batch_{b+1}.png")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(save_path, dpi=200) # 고화질 저장
        plt.close(fig) # 메모리 효율을 위해 창 닫기
        print(f"📄 '{save_path}' 저장 완료")

    print(f"\n✅ 모든 리포트가 '{output_folder}' 폴더에 저장되었습니다.")

if __name__ == "__main__":
    test_path = "DATASET/TEST" # 실제 테스트 폴더 경로
    save_error_visual_reports(test_path, num_batches=5, items_per_batch=20)