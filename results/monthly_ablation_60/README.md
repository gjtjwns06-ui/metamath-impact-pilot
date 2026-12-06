# Metamath·Gene Ontology 60개월 실험

Doyoung의 코드(기준 커밋 `aa2c24d`)로 두 데이터셋을 비교했다. 기본 설정은 최근 6개월로 다음 3개월을 예측하며, 간접 연결 가중치 γ는 0.5다. L·H·γ 중 하나씩 바꾼 8개 설정을 포함해 각 데이터셋에서 7개 모델을 평가했다.

## 결과

- **Metamath**는 기본 설정에서 TGN이 네 지표 모두 평균 1위였다. 최근 3개월을 보는 설정에서는 Ours가 네 지표 모두 평균 1위였고, 이때 전체 오차는 2위 PA보다 뚜렷하게 낮았다.
- **Gene Ontology**는 Ours가 9개 설정 중 7개에서 전체 오차(MSE) 평균 1위였다. PageRank는 급상승 찾기(SCR) 비교 27개 중 18개에서 평균 1위였다.
- 평균 순위는 시험 월의 평균이다. 모델 간 차이의 불확실성은 같은 시험 월을 짝지은 95% 보정 신뢰구간으로 평가했다.

[결론과 표별 해석을 담은 PDF](../../output/pdf/monthly_ablation_60_appendix_ko.pdf) · [Ours의 순위를 설명한 A4 PDF](../../output/pdf/metamath_gene_ours_why_ko.pdf) · [전체 표의 Markdown](reports/monthly_ablation_60_appendix_ko.md) · [순위 분석 Markdown](reports/metamath_gene_ours_why_ko.md)

## 결과 파일

- [설정별 CSV 표 18개](reports/tables)
- [평균·표준편차·95% 신뢰구간](reports/all_metric_intervals.csv) 및 [같은 시험 월을 짝지은 모델 간 비교](reports/paired_model_differences.csv)
- [Metamath 시험 월별 점수](monthly_metrics/metamath.csv) · [Gene Ontology 시험 월별 점수](monthly_metrics/gene_ontology.csv)
- [기본 설정의 추가 분석](diagnostics)에는 오차를 용어 그룹별로 나눈 결과, TGN의 월별 기억을 비운 실험, Gene에서 급상승 사례의 학습 가중치를 바꾼 실험을 담았다. CSV에서 Ours는 ACIR로 표시되기도 한다.

## 실험 다시 실행하기

저장소 루트에서 실행한다. 아래 입력은 실험에 사용한 정리·용어 ID와 연결을 월별 그래프로 변환한 것이다. 두 명령 모두 기본 설정과 추가 8개 설정을 실행한다.

```sh
python -m pip install -r requirements-surprise.txt
python -m temporal_surprise run --config results/monthly_ablation_60/input/metamath/experiment.json --output .runs/monthly_ablation_60/runs/metamath --budget-minutes 240
python -m temporal_surprise run --config results/monthly_ablation_60/input/gene_ontology/experiment.json --output .runs/monthly_ablation_60/runs/gene_ontology --budget-minutes 240
```

같은 출력 경로에서 재실행하면 완료된 작업을 재사용한다. 기본 설정만 먼저 보려면 명령에 `--base-only`를 추가한다. 학습에 쓰는 시드는 0이다. 수치 재현성은 라이브러리 버전과 실행 환경의 영향을 받을 수 있다. [실험 코드와 지표 명세](../../docs/temporal-surprise.md)

기본 설정을 실행한 뒤 `python results/monthly_ablation_60/diagnostics/analyze_monthly_predictions.py`로 그룹별 예측 오차를 다시 집계할 수 있다. 같은 폴더의 `check_tgn_memory_monthly.py`, `check_gene_ranking.py`, `check_gene_quiet_top100.py`가 추가 분석을 실행한다. 출력 위치는 `.runs/monthly_ablation_60/diagnostics/`다.

## 입력 데이터 출처

- **Metamath (2015년 5월–2020년 4월)**는 월말까지 관측된 `set.mm`의 증명 의존 관계를 사용했다. 첫 달의 기존 정리는 표본을 뽑고, 이후 처음 관측된 완성 증명을 추가해 월별 그래프를 만들었다. [원본 저장소](https://github.com/metamath/set.mm) · [Metamath의 CC0 데이터 안내](https://us.metamath.org/copyright.html) · [60개 스냅샷과 커밋 기록](input/metamath/provenance.json)
- **Gene Ontology (2014년 1월–2018년 12월)**는 Gene Ontology Consortium의 월별 릴리스에서 용어가 처음 등장했을 때의 `is_a` 관계를 추출했다. 원자료 저작권은 Gene Ontology Consortium에 있다. 변환 입력은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 조건으로 제공되며, 원자료는 해당 라이선스의 무보증 조건을 따른다. [GO 인용·라이선스 정책](https://geneontology.org/docs/go-citation-policy/) · [60개 원본 릴리스 날짜와 URL](input/gene_ontology/provenance.json) · [Ashburner 외, 2000](https://doi.org/10.1038/75556) · [Gene Ontology Consortium, 2026](https://doi.org/10.1093/nar/gkaf1292)
