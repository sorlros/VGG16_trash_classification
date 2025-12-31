import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.applications.vgg16 import preprocess_input
import os
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt

# --- 1. 맥북 GPU(MPS) 가속 확인 ---
gpu_devices = tf.config.list_physical_devices('GPU')
if gpu_devices:
    print(f"✅ Apple Silicon GPU 가속 활성화: {gpu_devices}")
    # M1/M2 맥북 성능 최적화 설정
    tf.keras.backend.clear_session()
else:
    print("⚠️ GPU를 찾을 수 없습니다. CPU로 진행합니다.")

# --- 2. 데이터 경로 및 설정 ---
base_dir = "DATASET_SECONDARY"
img_size = (224, 224)
batch_size = 16 

# --- 3. 데이터 로더 (강화된 실시간 데이터 확대) ---
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

train_gen = datagen.flow_from_directory(
    base_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='sparse',
    subset='training',
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    base_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='sparse',
    subset='validation',
    shuffle=False
)

# --- 4. 클래스 가중치 자동 계산 ---
# 수동 입력 대신 실제 로드된 이미지 개수를 기준으로 계산합니다.
counter = Counter(train_gen.classes)
total = sum(counter.values())
num_classes = len(counter)

# 공식: W = total / (classes * class_count)
class_weights = {i: total / (num_classes * count) for i, count in counter.items()}
print(f"📌 클래스 인덱스: {train_gen.class_indices}")
print(f"⚖️ 계산된 가중치: {class_weights}")

# --- 5. 2차 모델 구축 및 Fine-tuning 설정 ---
with tf.device('/GPU:0'):
    # 사전 학습된 VGG16 로드
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # [핵심] Fine-tuning: 마지막 컨볼루션 블록(Block 5)만 학습 허용
    base_model.trainable = True
    for layer in base_model.layers[:-4]: # 마지막 4개 레이어를 제외하고 모두 고정
        layer.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(), # 학습 안정화를 위한 배치 정규화 추가
        layers.Dropout(0.5),
        layers.Dense(3, activation='softmax') 
    ])

    # [중요] 미세 조정 시에는 학습률을 매우 낮게(1e-5) 설정합니다.
    model.compile(
        optimizer=optimizers.legacy.Adam(learning_rate=1e-5), # M1 맥북용 레거시 옵티마이저
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

# --- 6. 콜백 및 학습 진행 ---
checkpoint = ModelCheckpoint(
    "vgg16_detailed_best.h5", 
    monitor="val_accuracy", 
    save_best_only=True, 
    verbose=1
)
early_stop = EarlyStopping(monitor="val_loss", patience=10, verbose=1, restore_best_weights=True)

print("🚀 학습 시작...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=50, # Fine-tuning은 수렴이 느릴 수 있어 epoch를 넉넉히 설정
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop]
)

# --- 7. 학습 결과 시각화 ---
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(len(acc))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.title('Loss')
plt.legend()
plt.show()

print("✅ 모든 프로세스가 완료되었습니다.")