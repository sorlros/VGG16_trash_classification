import splitfolders

# input: 원본 폴더 (Organic/ Recycle/ 폴더가 들어있는 곳)
# output: 나눠진 결과가 저장될 폴더
# ratio: (학습, 검증, 테스트) 비율

import splitfolders

# 원본 데이터 경로
input_folder = 'DATASET/TRAIN' 

# 결과가 저장될 경로
output_folder = 'DATASET/SPLIT_DATA'

# 8:2 비율로 나눔 (Train: 0.8, Val: 0.2)
# seed=42를 설정해야 4명의 조원이 실행해도 모두 똑같은 이미지로 나뉩니다.
splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(.8, .2))

print("데이터 분리가 완료되었습니다!")