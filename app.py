import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
import time

# --- [1] 파이프라인 클래스 ---
class WasteClassifierPipeline:
    def __init__(self, model1_path, model2_path):
        self.model_main = load_model(model1_path)
        self.model_detail = load_model(model2_path)
        self.class_map_main = {0: "유기물(Organic)", 1: "재활용(Recycle)"}
        self.class_map_detail = {0: "커피 가루", 1: "달걀 껍데기", 2: "음식물 쓰래기"}

    def predict(self, img_path):
        img = image.load_img(img_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        pred1 = self.model_main.predict(x, verbose=0)
        idx1 = 1 if pred1[0][0] > 0.5 else 0
        conf1 = pred1[0][0] if idx1 == 1 else 1 - pred1[0][0]
        label1 = self.class_map_main[idx1]

        label2, conf2 = None, None
        if idx1 == 0:
            pred2 = self.model_detail.predict(x, verbose=0)
            idx2 = np.argmax(pred2[0])
            label2 = self.class_map_detail[idx2]
            conf2 = np.max(pred2[0])

        return label1, conf1, label2, conf2

# --- [2] 웹 페이지 설정 ---
st.set_page_config(page_title="Smart Waste Classifier", layout="wide")

@st.cache_resource
def load_pipeline():
    return WasteClassifierPipeline('vgg16_garbage_best.h5', 'vgg16_detailed_best.h5')

pipeline = load_pipeline()

# --- [3] 메인 화면 구성 ---
st.title("♻️ AI 기반 계층적 쓰레기 분류 시스템")
st.markdown("---")

# 탭 생성: 1. 시스템 구조, 2. 실시간 시연
tab1, tab2 = st.tabs(["🏗️ 시스템 아키텍처", "📸 실시간 분류 시연"])

# --- 탭 1: 시스템 구조도 ---
with tab1:
    st.subheader("계층적 분류(Hierarchical Classification) 흐름도")
    st.info("본 시스템은 1차 대분류 후, 유기물에 대해 2차 정밀 분류를 수행하는 캐스케이딩 구조입니다.")
    
    # Graphviz를 이용한 로직 순서도 시각화
    st.graphviz_chart('''
    digraph G {
        rankdir=LR;
        node [shape=box, style=filled, color="#E1F5FE", fontname="NanumGothic"];
        
        Input [label="이미지 입력", shape=ellipse, color="#FFF9C4"];
        Model1 [label="1차 모델 (VGG16)\\n유기물 vs 재활용", color="#B3E5FC"];
        Recycle [label="재활용 쓰레기\\n(분리배출)", color="#C8E6C9"];
        Model2 [label="2차 모델 (VGG16)\\n유기물 상세 분류", color="#FFE0B2"];
        
        Food [label="순수 음식물\\n(자원화 가능)", color="#FFCCBC"];
        Egg [label="달걀 껍데기\\n(일반 쓰레기)", color="#F5F5F5"];
        Coffee [label="커피 가루\\n(일반 쓰레기)", color="#F5F5F5"];

        Input -> Model1;
        Model1 -> Recycle [label="재활용 판정"];
        Model1 -> Model2 [label="유기물 판정"];
        Model2 -> Food;
        Model2 -> Egg;
        Model2 -> Coffee;
    }
    ''')
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **1단계: Binary Classification**
        - 목적: 재활용 가능 자원 선별
        - 모델: VGG16 (Fine-tuned)
        - 클래스: Organic / Recycle
        """)
    with col2:
        st.markdown("""
        **2단계: Fine-grained Classification**
        - 목적: 배출 규정 미준수 품목(달걀, 커피) 선별
        - 모델: VGG16 (Texture Analysis 강화)
        - 클래스: Coffee / Eggshells / Pure Food
        """)

# --- 탭 2: 실시간 시연 ---
with tab2:
    st.subheader("이미지 업로드 및 분석")
    uploaded_file = st.file_uploader("이미지를 드래그하여 올려주세요...", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(uploaded_file, caption="입력 데이터", use_container_width=True)
            
        with c2:
            st.write("### 🤖 실시간 추론 결과")
            with st.status("분석 파이프라인 가동 중...", expanded=True) as status:
                with open("temp.jpg", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # 1단계
                st.write("Step 1: 1차 모델(대분류) 추론 중...")
                time.sleep(1)
                label1, conf1, label2, conf2 = pipeline.predict("temp.jpg")
                st.write(f"✅ 결과: **{label1}** (확신도: {conf1:.2%})")
                
                # 2단계
                if label2:
                    st.write("Step 2: 2차 모델(정밀분류) 추론 중...")
                    time.sleep(1.2)
                    st.write(f"🎯 상세 결과: **{label2}** (확신도: {conf2:.2%})")
                
                status.update(label="추론 완료!", state="complete")

            # 최종 가이드박스
            st.divider()
            if label2 == "음식물 쓰래기":
                st.success("🍎 **음식물 쓰레기**로 배출하세요.")
            elif label2 in ["달걀 껍데기", "커피 가루"]:
                st.warning(f"🗑️ **일반 쓰레기**로 배출하세요. ({label2}은(는) 음식물이 아닙니다.)")
            else:
                st.info("♻️ **재활용함**에 올바르게 분리배출 하세요.")