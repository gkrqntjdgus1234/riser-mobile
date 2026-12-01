# Riser 모바일 측정 (AI v3)

폰 브라우저로 계단을 찍으면 단마다 단높이를 **정상 / 이상 / 확인 안 됨**으로 판정합니다. 사진은 폰 밖으로 나가지 않습니다.

- 페이지: https://gkrqntjdgus1234.github.io/riser-mobile/
- 선 찾기: line_cnn v3 (`model/line_cnn_v3.onnx`, 팀 Riser 학습) — onnxruntime-web 1.20.1 (`ort/`)
- 판정: `riser_v3.js` = PC 파이프라인 `riser_ai/pipeline/v3/riser_v3.py` 를 그대로 옮긴 것. 줄자 계단 정면 2장에서 PC 와 선 좌표·칸별 비율·판정이 같음
- 기준: 같은 계단 다른 단의 원근 추세 대비 ±9% (단높이 160mm 면 14.4mm). 사진 높이 3% 보다 작게 찍힌 칸은 판정 안 함
- 디딤폭(② 위 사진)은 참고값만 보여 주고 판정하지 않음
- `coi-serviceworker.js`: 여러 스레드 계산(SharedArrayBuffer)을 켜기 위한 교차 출처 격리 (MIT, Guido Zuidhof)
- 시험용 주소 옵션: `?threads=2`(스레드 수), `?gpu=0`(GPU 끄기)
