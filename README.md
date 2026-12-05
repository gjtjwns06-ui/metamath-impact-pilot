# Metamath 정리 영향력 파일럿

Metamath `set.mm`에서 기존 정리가 향후 30일 동안 새 증명에 얼마나 활용되는지 측정하고 예측했다. 표본은 정리 3,214개와 증명 의존 관계 28,894개로 구성된다.

[실험·알고리즘·모델 보고서 PDF](output/pdf/metamath_impact_report_ko.pdf) · [전체 평가 결과와 모델 설정](results/summary.json)

## 실험 진행 방식

1. **기존 정리 표본 선정.** 2024년 8월 31일 기준으로 직접 사용 수가 가장 높았던 정리 600개와, 나머지 정리 가운데 라벨 해시로 고른 1,200개를 남겼다. 이후 관측된 고유 신규 정리 1,414개를 추가했다.
2. **최초 등록 증명 추적.** 2025년 2월 28일까지 `set.mm`의 메인라인 변경본 390개를 재생하고 소스의 Git blob 해시를 대조했다. 압축 증명에서 실제 사용된 참조를 해독해 전제 정리에서 그 정리를 사용한 정리로 향하는 간선을 만들었다. 기준일 증명과 신규 정리의 최초 증명을 고정해 기존 증명 수정이 새 사용으로 집계되지 않게 했다.
3. **세 지표 산출.** Direct는 직접 참조한 신규 증명의 수다. Cascade는 너비 우선 탐색(BFS)으로 도달한 고유 신규 정리의 수이며, 최단 거리에 따른 감쇠값도 저장했다. Unexpected는 미래 직접 사용 수와 Poisson 회귀 기대값을 각각 `log(1 + 값)`으로 바꾼 뒤 관측값에서 기대값을 뺀 점수다.
4. **날짜순 평가.** 앞선 30일 구간 3개에서 모델을 학습하고, 뒤의 2개 구간에서 평가했다. 모델은 기준일까지의 사용 수, 최근 사용 변화, 등록 후 경과 시간, 증명 그래프 구조, 분야를 사용했다. 직접·연쇄 사용에 Random Forest 회귀를 적용하고 과거 사용 수와 과거 연쇄 도달 수 등과 비교했다. 기대 초과는 관측 결과와 사전에 계산할 수 있는 예측 순위를 각각 저장했다.

## 지표별 결과

| 지표 | 마지막 30일 평가 구간의 관측 1위 | 정리별 결과 |
| --- | --- | --- |
| Direct Impact | `syl`을 신규 정리 145개의 증명이 직접 참조 | [CSV](results/direct.csv) |
| Cascade Impact | `a1i`에서 신규 정리 380개로 도달 | [CSV](results/cascade.csv) |
| Unexpected Impact | `naddcl`의 기대 사용 0.48건, 실제 14건, 기대 초과 점수 2.316 | [CSV](results/unexpected.csv) |

전체 후보의 두 평가 구간 평균 NDCG@10에서 직접 영향력은 과거 직접 사용 수가 0.985, Random Forest가 0.940이었다. 연쇄 파급력은 과거 연쇄 도달 수가 0.996, Random Forest가 0.971이었다. 기대 초과는 Random Forest의 직접 사용 예측을 Poisson 기대값으로 보정한 순위가 0.438이었다.

신규 정리 중 81.3%가 사용자 기여 Mathbox에 속한다. 수치는 이 표본의 증명 의존 관계를 기준으로 하며, 표본 밖에서 이어지는 연쇄 경로는 측정 범위에서 빠진다. 등록일은 UTC 기준으로 Metamath에 처음 기록된 날짜다.

## 제공한 표본으로 결과 재현

```powershell
python -m pip install -r requirements.txt
python run_experiment.py
```

- `data/theorems.csv`는 정리 라벨, UTC 최초 등록일, 분야를 담는다. 2024년 8월 31일 기준으로 이미 존재했던 정리의 날짜는 비어 있다.
- `data/edges.csv`의 방향은 전제 정리에서 그 정리를 사용한 정리로 향한다. 신규 정리의 참조는 최초 등록 증명에 고정된다.
- `data/introductions.csv`는 신규 정리별 실제 최초 등록 커밋을, `data/config.json`은 원본 커밋과 학습·평가 날짜를 담는다.
- `results/`의 CSV에는 평가 기준일과 정리별 관측 점수 및 사전 예측값이 들어 있다.

## 원본 Git 이력에서 표본 다시 생성

기존 `metamath/set.mm` Git 저장소가 있다면 고정 종료 커밋과 2024년 8월까지의 이력을 이용해 `python prepare_metamath.py --repo <저장소>`를 실행한다. 아래 방법은 전체 Git 저장소 없이 얕은 Git 메타데이터와 해당 기간의 공개 증명 변경분으로 표본을 다시 만든다.

```powershell
git init --bare metamath-history.git
git -C metamath-history.git fetch --filter=blob:none --shallow-since=2024-08-29 --no-tags https://github.com/metamath/set.mm.git a5c3929d02dcd7c8fa2ec7541ec8de7b3835e38c:refs/heads/pilot-end
python prepare_metamath.py --repo metamath-history.git --cache metamath-patches --download-only
python prepare_metamath.py --repo metamath-history.git --cache metamath-patches
```

원본은 [공식 Metamath set.mm 저장소](https://github.com/metamath/set.mm)에서 가져왔다.
