import os
from icrawler.builtin import BingImageCrawler

def collect_secondary_data():
    # 키워드 변주: 기존과 다른 결과를 얻기 위해 더 구체적인 단어 추가
    search_targets = {
        "EGGSHELLS": { 
            "crushed eggshells in trash": 100,  # 'waste' 대신 'trash'
            "peeled eggshells organic": 100,     # 'photo' 대신 'organic'
            "eggshells waste texture": 100,      # 'texture' 추가로 질감 강조
            "leftover eggshells bin": 100
        },
        "COFFEE_GROUNDS": {
            "espresso grounds waste closeup": 100, # 'closeup'으로 질감 강조
            "coffee grounds after brewing": 100,   # 상황 구체화
            "drip coffee waste filter": 100,
            "wet coffee grounds bin": 100
        },
    }

    base_dir = "DATASET_SECONDARY"

    for category, keywords in search_targets.items():
        save_path = os.path.join(base_dir, category)
        
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        # 🌟 핵심: 현재 폴더에 있는 파일 개수를 파악하여 시작 번호 설정
        existing_files = [f for f in os.listdir(save_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        current_offset = len(existing_files)
        
        print(f"\n=== {category} 카테고리 추가 수집 시작 (기존: {current_offset}장) ===")
        
        for keyword, count in keywords.items():
            print(f"[{keyword}] {count}장 추가 다운로드 중...")
            
            # 크롤러 설정
            crawler = BingImageCrawler(
                storage={'root_dir': save_path},
                downloader_threads=4 
            )
            
            # 🌟 file_idx_offset을 사용하여 기존 파일 이름(000001.jpg 등)과 겹치지 않게 함
            crawler.crawl(
                keyword=keyword, 
                max_num=count, 
                file_idx_offset=current_offset
            )
            
            # 다음 키워드 수집 시 번호가 이어지도록 오프셋 업데이트
            current_offset += count

    print("\n" + "="*50)
    print("이미지 추가 수집 완료!")
    print("="*50)

if __name__ == "__main__":
    collect_secondary_data()