# HepTh·HepPh 인용 surprise 실험

이 폴더에는 HepTh·HepPh의 **LOCAL QUICK / PILOT** 재현 설정과 보고 당시의 결과가 있다. 비교군은 Historical Mean, Linear Trend, GraphSAGE, TGN, Preferential Attachment, PageRank, Ours(R002_C03)다. [최종 보고서와 모델 명세](reference/final_report_ko.md) · [BibTeX](reference/references.bib)

## 실행

저장소 루트에서 실행한다. Linux / Python 3.10에서 검증했다.

```bash
python -m pip install -r requirements-surprise.txt
python experiments/hep_surprise/prepare.py
python -u -m temporal_surprise run --config experiments/hep_surprise/experiment.json --output .runs/hep/full --device cpu
python -m temporal_surprise report --output .runs/hep/full
python experiments/hep_surprise/verify_reference.py --run .runs/hep/full
```

- 준비 스크립트는 Stanford SNAP 원본 2개의 SHA-256을 검증한다. 이어서 설정에 지정된 두 코호트를 생성하고 정제한 CSV의 SHA-256과 논문 수·간선 수·시간 분할을 [입력 매니페스트](input_manifest.json)와 대조한다. 이미 준비된 입력도 검사한다.
- 원본을 보관하고 있다면 `prepare.py --raw-dir /path/to/raw`로 사용한다. 파일 이름은 `cit-HepTh.txt.gz`와 `cit-HepPh.txt.gz`이고, 같은 이름의 데이터셋 하위 디렉터리 구조도 지원한다.
- CUDA Torch 환경에서는 `--device cuda:0`을 사용한다. 보고 당시 신경망은 RTX 4090, PyTorch 2.5.1+cu124, CPU 4스레드에서 seed 0으로 실행했다. 다른 환경에서도 같은 프로토콜을 실행할 수 있고, 라이브러리나 장치가 달라지면 부동소수점 수치가 달라질 수 있다.
- 기준 설정만 학습할 때는 `--base-only --output .runs/hep/default`로 실행한다. 시간 제한 뒤에는 같은 실행 명령을 반복해 체크포인트에서 재개한다. 저장된 원시 예측만으로 표를 만들 때는 `report`를 사용한다.

## 데이터와 분할

각 간선은 인용하는 논문에서 피인용 논문으로 향한다. 7자리 arXiv ID로 복원한 accession 월을 사용한다. 각 데이터셋에서 원 그래프의 관측 논문 수가 5,000편에 처음 도달한 월 전체를 포함한다. 동일 월·시간 역행·자기 인용·중복 간선을 제외하고 고립된 논문은 포함한다. [SNAP HepTh](https://snap.stanford.edu/data/cit-HepTh.html) · [SNAP HepPh](https://snap.stanford.edu/data/cit-HepPh.html) · [arXiv 식별자 명세](https://info.arxiv.org/help/arxiv_identifier.html)

| 데이터셋 | 논문 / 간선 | 전체 관측 월 | 기본 학습 기준월 | 기본 검증 기준월 | 기본 테스트 기준월 |
| --- | ---: | --- | --- | --- | --- |
| HepTh | 5,057 / 13,391 | 1992-01~1995-01 | 1992-07~1993-07 | 1993-10~1994-02 | 1994-05~1994-10 |
| HepPh | 5,114 / 15,054 | 1992-03~1995-03 | 1992-09~1993-09 | 1993-12~1994-04 | 1994-07~1994-12 |

두 데이터셋에서 월 인덱스 0~36을 사용하며, 학습·검증 종료점은 각각 21, 28이다. 기본 설정은 학습 기준월 6~18, 검증 21~25, 테스트 28~33이다. 기준월에 존재한 논문만 평가하고, 미래 H개월이 같은 분할에 들어오는 월만 사용한다. 설정별 실제 학습·검증·테스트 날짜와 신경망 선택 epoch는 [훈련 기록](reference/training_overview.csv)에 있다.

## 기본 설정과 스윕

| 항목 | 기본 | 어블레이션 |
| --- | ---: | --- |
| 이력 L | 6개월 | 3·12개월 |
| 예측 기간 H | 3개월 | 1·6개월 |
| 최단 경로 감쇠 γ | 0.5 | 0·0.25·0.75·1 |
| 모델 seed | 0 | 0 |
| 평가 | MSE, 상향 SCR@25·50·100 | 동일 |

각 스윕에서는 한 변수만 바꾼다. 모든 K는 같은 원시 예측의 상위 목록에서 집계한다. 두 데이터셋마다 기본 1개와 변경 설정 8개를 실행한다. 수치는 **재사용 테스트**에서 최종 비교군을 평가한 결과다. 모델 구현, 지표, 월간 표준편차와 쌍별 블록 재표집의 상세한 근거는 [최종 보고서](reference/final_report_ko.md)에 있다.

## 저장된 기본 결과

MSE는 낮을수록, 상향 SCR은 높을수록 좋다. 행은 해당 지표의 Ours 값과 가장 강한 외부 결과다. 전체 모델의 평균±SD 및 L·H·γ별 표는 보고서와 CSV에 있다.

| 데이터셋 | 지표 | Ours | 외부 최고 |
| --- | --- | ---: | --- |
| HepTh | MSE | **0.170966** | 0.193692 · Historical Mean |
| HepTh | SCR@25+ | 0.207152 | **0.217048 · Preferential Attachment** |
| HepTh | SCR@50+ | **0.226916** | 0.209633 · Preferential Attachment |
| HepTh | SCR@100+ | **0.263167** | 0.224123 · Preferential Attachment |
| HepPh | MSE | **0.202827** | 0.216534 · Historical Mean |
| HepPh | SCR@25+ | **0.279224** | 0.256086 · Preferential Attachment |
| HepPh | SCR@50+ | **0.253682** | 0.242778 · Preferential Attachment |
| HepPh | SCR@100+ | **0.270805** | 0.261815 · Preferential Attachment |

Ours는 기본 코호트의 18개 데이터셋·설정 조합에서 MSE 점추정이 가장 낮았다. 기본 설정의 두 MSE와 HepPh SCR@25·100은 여섯 상대 모두에 대한 Bonferroni 보정 탐색적 95% 구간 하한이 양수였다. H=6의 테스트 기준월은 3개로, 결과에 표준편차를 표시하고 블록 구간은 산출을 보류했다.

- **보관 결과.** [모델별 평균·SD](reference/means_and_sd.csv) · [모든 짝지은 95% 구간](reference/paired_intervals.csv) · [월별 지표](reference/monthly_metrics.csv) · [실제 학습 기록](reference/training_provenance.csv)
- **새 실행 결과.** `.runs/hep/full/report.md`에 데이터셋·설정별 MSE·SCR 평균±SD와 최상위 벤치마크 대비 95% 구간이 생성된다. `tables/`의 개별 CSV, `paired_intervals.csv`, `ablation_summary.csv`와 설정별 원시 예측·체크포인트도 같은 실행 디렉터리에 생성된다.

## 재실행 확인

이 설정으로 두 데이터셋의 9개 설정과 7개 모델을 새로 학습·평가했다. 보관 수치와 대조한 504개 평균·표준편차가 정확히 일치했고, 432개 짝지은 비교의 최대 절대 오차는 `2.78e-17`이었다. [재실행 검증 기록](reference/replay_validation.json)
