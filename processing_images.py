from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import preprocess_input

def get_garbage_generators(train_path, val_path, batch_size=32):
    """
    이미지 경로를 받아 VGG16 전용 전처리가 적용된 
    학습 및 검증 제너레이터를 반환하는 함수
    """
    
    # 1. 전처리 및 증강 설정 (Train용)
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # 2. 전처리 설정 (Validation용)
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    # 3. 이미지 로드 및 제너레이터 생성
    train_generator = train_datagen.flow_from_directory(
        train_path,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        val_path,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )

    # 두 제너레이터를 튜플 형태로 반환
    return train_generator, val_generator

# --- 함수 사용 예시 ---
# 다른 조원이 이 코드를 가져다 쓸 때:
# t_gen, v_gen = get_garbage_generators('DATASET/SPLIT_DATA/train', 'DATASET/SPLIT_DATA/val')