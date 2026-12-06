# 시계열 참조 그래프 실험 재현

## 입력 자료와 설정

`temporal_surprise`는 아래 두 UTF-8 CSV를 읽는다. gzip CSV도 지원한다.

```text
# nodes.csv
node_id,period
lemma/A,0
lemma-B,1
proof-C,2

# edges.csv
source,target
lemma-B,lemma/A
proof-C,lemma-B
```

- `node_id`는 고유 문자열이다. `period`는 0부터 시작하는 균등 길이 관측 구간이다. 사건이 없던 구간도 시간축에 남긴다.
- `source`는 새로 등장한 논문이나 증명, `target`은 source가 참조하는 기존 노드다. 참조는 source가 처음 관측된 시점에 함께 관측된 것으로 해석한다. 스냅샷을 변환할 때는 최초 관측 증명이나 참조 목록을 고정해야 한다. 나중에 추가된 참조를 과거로 소급하면 미래 정보가 입력에 섞인다.
- 중복 간선, 자기 간선, 알 수 없는 노드, 미래 구간 참조를 검사한다. `allow_same_period: true`를 쓰면 동일 구간 안의 의존성도 보존하고 전체 DAG를 검사한다. 고립 노드도 후보에 남는다.
- 관측 종료점은 완전히 관측된 마지막 구간이다. 이미 존재했지만 최초 시점이 알려지지 않은 노드는 관측 시작 구간에 놓고, 연령은 관측 기간에서의 연령으로 해석한다.

경로는 설정 JSON 기준이다. 여러 데이터셋은 `datasets`에 항목을 추가한다.

```json
{
  "seed": 0,
  "k_values": [25, 50, 100],
  "default": {"L": 6, "H": 3, "gamma": 0.5},
  "sweep": {"L": [3, 12], "H": [1, 6], "gamma": [0, 0.25, 0.75, 1]},
  "datasets": [
    {
      "name": "custom-graph",
      "nodes": "nodes.csv",
      "edges": "edges.csv",
      "period_unit": "month",
      "train_cutoff": 21,
      "validation_cutoff": 28,
      "observation_end": 36,
      "allow_same_period": false
    }
  ]
}
```

학습·검증·테스트는 각각 `L`, `train_cutoff`, `validation_cutoff` 이후의 기준 구간을 사용한다. 마지막 기준 구간은 분할 종료점에서 `H`를 뺀 시점이다. 목표 기간이 다음 분할로 넘어가는 기준 구간은 제외한다. 최대 K보다 후보가 적은 기준 구간도 공통으로 제외한다. 학습·검증·테스트를 모두 구성하기 어려운 설정은 `INELIGIBLE` 사유를 저장한다. 관측이 짧은 자료에서는 K, 이력 길이, 예측 기간, 분할을 자료에 맞춘다.

## 실행, 재개, 표 재생성

```bash
python -m pip install -r requirements-surprise.txt
python -m temporal_surprise run --config path/to/experiment.json --output .runs/custom
python -m temporal_surprise report --output .runs/custom
```

- `--base-only`는 기준 설정만 실행한다. 스윕은 한 번에 L, H, γ 중 하나만 바꿔 다시 적합한다. 기본 H=3을 기준으로 H=1·6을 비교한다.
- 기본은 CPU 스레드 4개, 순차 실행, 60분이다. CUDA Torch 환경에서는 `--device cuda:0`, 추가 예산은 `--budget-minutes`를 사용한다. 검증 환경은 Linux/Python 3.10이다.
- 같은 설정 및 결과 경로로 다시 실행하면 체크포인트와 완료 예측을 검증해 재개한다. 입력·환경·코드·설정이 다른 실험은 새 출력 경로를 사용한다. 예산이 끝나면 완료 패널을 집계하고 종료 코드 124를 반환한다.
- `report`는 저장된 예측, 매니페스트, 평가 구간 기록으로만 표를 생성한다. 데이터 CSV를 옮긴 후에도 사용할 수 있다.

| 출력 | 주요 내용 |
| --- | --- |
| `report.md` | 데이터·설정별 모델의 평균 ± SD와 외부 최고값 대비 짝지은 95% 구간 |
| `tables/<dataset>_<setting>.csv` | MSE·SCR별 mean, sd, origins 열 |
| `all_model_metrics.csv` | 전체 모델·설정·데이터셋의 평균과 SD |
| `monthly_metrics.csv` | 각 기준 구간의 후보 수, MSE, 상향 SCR |
| `ablation_summary.csv` | 설정·지표별 외부 최고 모델과 Ours의 차이 및 구간 판정 |
| `paired_intervals.csv` | 각 벤치마크 대비 평균 차이, 원 95% 구간, 다중 비교 보정 구간 |
| `case_status.csv`, `execution.json`, `run_manifest.json` | 평가 가능 여부, 실행 시간, 입력·코드 해시 |
| `<dataset>/<setting>/predictions/` | 기준 구간·노드별 정답과 예측 |
| `<dataset>/<setting>/models/` | 체크포인트, 검증 선택 epoch, 회귀 계수, 총량 배율, 모델 실행 시간 |

## 모델과 지표

새 노드가 유향 참조 그래프에서 도달한 노드마다 최단 거리 \(d\)로부터 가중치 \(\gamma^{d-1}\)을 새 노드의 등장 구간에 한 번 더한다. \(\gamma=0\)은 직접 사용, \(\gamma=1\)은 도달 가능한 고유 노드의 단위 가중치다. 미래 \(H\)구간 합을 \(Y\), 과거 가용 최대 \(L\)구간 평균을 \(H\)배 한 값을 \(B\)로 둔다. 실제와 예측 모두 같은 \(B\)에서 \(S=\log(1+Y)-\log(1+B)\)를 계산한다.

| 방법 | 관측 입력과 적합 규칙 |
| --- | --- |
| Historical Mean | 최근 가용 관측 평균을 H배 해 \(\widehat Y=B\)로 둔다. 예측 surprise는 정확히 0이다. |
| Linear Trend | 노드별 최근 가용 이력에 OLS 직선을 맞춘다. 미래 H구간 평균을 0 이상으로 자른 뒤 H를 곱한다. 관측이 하나면 기울기는 0이다. |
| GraphSAGE | 관측 스냅샷의 자기 특성과 들어오는·나가는 이웃의 방향별 평균을 두 층으로 집계한다. |
| TGN | 관측 참조 이벤트를 순서대로 재생한다. 구간 평균 메시지로 GRU 메모리를 갱신하고 최근 관계 최대 10개를 시간 인코딩과 attention으로 읽는다. |
| Preferential Attachment | 현재 인용 차수에 1을 더한 가중치로 총량을 배분한다. 총량은 최근 L구간 전체 관측량 평균 × H × 학습 전용 배율이다. |
| PageRank | 같은 총량을 시점별 유향 그래프의 PageRank로 배분한다. damping 0.85, 균등 teleport·dangling 처리, L1 허용오차 \(10^{-12}\), 최대 200회다. |
| Ours · R002_C03 | 연령, 관측 이력, 현재 중요도·직접 인용 충격, 인용 이웃의 충격과 연령 상호작용의 14개 입력을 사용한다. 학습 구간을 균등 가중해 표준화하고 상수 열을 제외한다. 절편이 있는 float64 SVD 최소제곱으로 \(\log(1+Y)\)를 맞추고 음수 로그 예측을 0으로 투영한다. |

GraphSAGE와 TGN은 같은 인과적 특성과 예산으로 학습한다. 너비 32, Adam 0.001, 최대 30 epoch, patience 5로 미래 값의 `log1p(Y)` MSE를 적합한다. 기준 구간 내 후보를 균등 가중하고, 학습 기준 구간도 균등 가중한다. 최저 검증 MSE의 epoch를 선택한다. PA와 PageRank의 배율 및 Ours의 회귀 계수는 학습 구간만 이용한다.

MSE는 전체 기존 노드의 실제·예측 surprise 차이의 제곱 평균이다. 상향 SCR은 예측 상위 \(K\)에서 얻은 실제 양의 surprise gain을 실제 상위 \(K\)의 최대 gain으로 나눈다. 분모가 0인 구간은 SCR 집계에서 제외한다. 동률은 고정 SHA-256으로 해소하고 실제·예측 해시 namespace를 분리한다.

SD는 평가 구간 간 변동이다. 95% 구간은 같은 평가 구간의 Ours–벤치마크 차이를 원형 블록으로 재표집한다. 블록 길이는 \(\max(2,H)\)다. 적은 조합은 전수 열거하고, 큰 조합은 고정 seed 0으로 20,000회 재표집한다. 설정마다 데이터셋·지표·벤치마크 전체에 Bonferroni를 적용한다. 양의 차이는 Ours 우세 방향이고, 보정 하한이 양수일 때 우세로 판정한다. 평가 구간이 연속하지 않거나 완전한 블록이 둘 미만이면 구간을 `N/A`로 표시한다. 이러한 구간은 서로 겹치는 예측 기간을 가진 파일럿에서 탐색적으로 해석한다.

구현 근거는 [GraphSAGE](https://arxiv.org/abs/1706.02216), [TGN](https://arxiv.org/abs/2006.10637v3), [누적 우위](https://doi.org/10.1002/asi.4630270505), [인용 PageRank](https://arxiv.org/abs/physics/0604130), [원형 블록 재표집](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)에 있다.

## 입력 어댑터와 검증

| 입력 | 명령과 변환 |
| --- | --- |
| 동봉 Metamath 날짜별 파일럿 | `python -m temporal_surprise prepare-metamath --source data --output .runs/metamath_input --period-days 5`. 최초 증명의 `prerequisite → theorem`을 `theorem → prerequisite`로 뒤집고 5일 단위의 완전 관측 구간을 사용한다. 기준일의 기존 정리는 구간 0에 포함한다. |
| 로컬 SNAP HepTh/HepPh edge list | `python -m temporal_surprise prepare-snap-hep --edges /path/to/cit-HepTh.txt.gz --name cit-HepTh --output .runs/hepth_input`. 구형 accession ID로 월을 복원하고 동일 월·시간 역행 참조를 제외한다. 5,000노드에 처음 도달한 월 전체를 사용한다. |

각 변환은 실행할 `experiment.json`과 변환 사유를 기록한 `provenance.json`을 생성한다.

```bash
python -m unittest discover -s tests -v
```

동봉 Metamath 증명 그래프에서 9개 설정의 7개 모델을 모두 평가했다. HepTh 5,057편과 HepPh 5,114편을 원본 SNAP edge list에서 구성하고, 두 기본 설정에서 7개 모델의 MSE와 상향 SCR 3개를 합한 평균 56개가 이전 저장 수치와 일치함을 확인했다.
