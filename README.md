# Riser 모바일 측정 (AI v3.1 + 파손)

폰 브라우저로 계단을 찍으면 단마다 **단높이**(① 아래서 정면)와 **디딤폭**(② 위에서 내려다봄)을 **정상 / 이상 / 확인 안 됨**으로 판정하고, 두 장을 합친 표를 보여 줍니다. 사진은 폰 밖으로 나가지 않습니다.

- 페이지: https://gkrqntjdgus1234.github.io/riser-mobile/
- 선 찾기: line_cnn v3 (`model/line_cnn_v3.onnx`, 팀 Riser 학습) — onnxruntime-web 1.20.1 (`ort/`)
- 판정: `riser_v3.js` = PC 파이프라인 `riser_ai/pipeline/v3/riser_v31.py`(v3.1) 를 그대로 옮긴 것. 줄자 계단 사진 4장(정면 2·위 2)에서 PC 와 선 좌표·칸별 비율·판정이 같음
- 단높이: 챌판 높이·디딤판 띠로 맞춘 원근 식 대비 ±9% (160mm 면 약 14mm). 챌판이 사진 높이 3% 미만인 칸은 판정 안 함
- 디딤폭: 이웃 앞 모서리 간격의 원근 추세 대비 비율 ÷ 1.3, ±7% (280mm 면 약 20mm). 간격이 사진 높이 3% 미만인 칸은 판정 안 함
- 파손(박락, 참고): damage_v1 (`model/damage_v1.onnx`, resnet18). PC `damage.py` 와 같은 계산 — 사진 전체를 512×512로 늘림(PIL BILINEAR) → 128px 4×4칸 → 칸마다 박락 확률, 0.99 이상인 칸을 주황 상자로 표시. 예시 사진 3장에서 PC 와 칸별 확률이 같음. 실제 사진 오탐이 있어(줄자 1.5층 정면 0.995) 종합 판정에는 넣지 않음
- 두 사진의 단 번호 잇기는 사람이 −/+ 로 맞춤
- `coi-serviceworker.js`: 여러 스레드 계산(SharedArrayBuffer)을 켜기 위한 교차 출처 격리 (MIT, Guido Zuidhof)
- 시험용 주소 옵션: `?threads=2`(스레드 수), `?gpu=0`(GPU 끄기)
