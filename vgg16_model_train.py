import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from processing_images import get_garbage_generators
from sklearn.metrics import classification_report
import numpy as np

# --- 1. 환경 설정 및 데이터 준비 ---
train_dir = "DATASET/SPLIT_DATA/train"
val_dir = "DATASET/SPLIT_DATA/val"
train_gen, val_gen = get_garbage_generators(train_dir, val_dir)

# --- 2. 모델 생성 함수 (매번 초기화된 모델을 사용하기 위함) ---
def create_new_vgg_model():
    base_model = VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False 
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid") 
    ])
    return model

# --- 3. 비교할 옵티마이저 리스트 (M1/M2 맥북용 legacy 사용 추천) ---
optimizers_dict = {
    "SGD": optimizers.legacy.SGD(learning_rate=0.01),
    "Momentum": optimizers.legacy.SGD(learning_rate=0.01, momentum=0.9),
    "RMSprop": optimizers.legacy.RMSprop(learning_rate=0.0001),
    "Adam": optimizers.legacy.Adam(learning_rate=0.0001),
    "Nadam": optimizers.Nadam(learning_rate=0.0001)
}

# 최종 결과를 저장할 딕셔너리
final_metrics = {}
class_weight = {0: 1.0, 1: 1.25}

# --- 4. 반복문 시작 ---
for name, opt in optimizers_dict.items():
    print(f"\n" + "="*50)
    print(f"📡 현재 실험 중인 옵티마이저: {name}")
    print("="*50)
    
    # 세션 초기화 및 모델 생성
    tf.keras.backend.clear_session()
    model = create_new_vgg_model()
    
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    
    # 학습 진행
    early_stop = EarlyStopping(monitor="val_loss", patience=5, verbose=1)
    
    model.fit(
        train_gen,
        steps_per_epoch=train_gen.samples // train_gen.batch_size,
        validation_data=val_gen,
        validation_steps=val_gen.samples // val_gen.batch_size,
        epochs=20, # 실험을 위해 에폭 수 조정 가능
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=1
    )
    
    print(f"📊 {name} 옵티마이저 상세 성능 평가 중...")
    
    # 검증 데이터 제너레이터 초기화 (순서 보장을 위해 중요)
    val_gen.reset() 
    
    # 추론(Inference) 실행
    y_pred_prob = model.predict(val_gen, steps=len(val_gen))
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    y_true = val_gen.classes
    
    # 상세 지표 산출 (sklearn)
    # Organic: 0, Recycle: 1 기준으로 지표 추출
    report = classification_report(y_true, y_pred, target_names=['Organic', 'Recycle'], output_dict=True)
    
    # 필요한 지표(Organic 기준) 저장
    final_metrics[name] = {
        "Accuracy": report['accuracy'],
        "Precision": report['Organic']['precision'],
        "Recall": report['Organic']['recall'],
        "F1-Score": report['Organic']['f1-score']
    }
    # ---------------------------------------------------------

# --- 5. 모든 학습이 끝난 후 최종 표 출력 ---
print("\n" + "="*65)
print(f"{'Optimizer':<12} | {'Acc':<8} | {'Prec':<8} | {'Rec':<8} | {'F1':<8}")
print("-" * 65)
for name, m in final_metrics.items():
    print(f"{name:<12} | {m['Accuracy']:.4f} | {m['Precision']:.4f} | {m['Recall']:.4f} | {m['F1-Score']:.4f}")
print("="*65)