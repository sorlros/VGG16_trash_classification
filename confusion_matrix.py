import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
# 1. 이전 파일에서 함수 불러오기 (파일명에서 .py는 뺍니다)
from vgg16_prediction import evaluate_model 

def plot_confusion_matrix(y_true, y_pred):
    # 혼동 행렬 계산
    cm = confusion_matrix(y_true, y_pred)
    class_names = ["Organic (O)", "Recycle (R)"]

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title('Waste Classification Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

# --- 메인 실행 흐름 ---
if __name__ == "__main__":
    # 2. 추론 수행하여 결과 데이터(y_true, y_pred) 가져오기
    test_path = "DATASET/TEST"
    true_labels, pred_labels = evaluate_model(test_path)
    
    # 3. 데이터가 성공적으로 왔다면 시각화 실행
    if true_labels:
        plot_confusion_matrix(true_labels, pred_labels)
    else:
        print("시각화할 데이터가 없습니다.")