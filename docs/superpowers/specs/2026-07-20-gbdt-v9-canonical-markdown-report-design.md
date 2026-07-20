# GBDT V9 Canonical Markdown Report Design

## Goal

V9의 상세 결과를 Python/HTML 내부 문자열이 아니라 독립적인 Markdown 산출물로 보존하고, 정적·서버 대시보드가 동일한 파일 내용을 표시한다.

## Architecture

- `reports/gbdt_v9_fusion_report_ko.md`가 reader-facing 상세 보고서의 유일한 본문이다.
- `reports/analysis_runs/gbdt_v9_closeout.md`는 기존 서명과 해시를 유지하는 terminal evidence이므로 수정하지 않는다.
- `report_results.py`는 V9 closeout 검증이 끝난 뒤 상세 MD 파일을 읽어 `report_path`, `report_ko_path`, `report_markdown_ko`에 연결한다.
- 상세 MD가 없거나 읽을 수 없으면 기존 signed closeout Markdown으로 fail-safe 표시한다.
- 대시보드 차트는 기존 canonical JSON/CSV 수치를 계속 사용하며 Markdown 파일을 수치 증거의 원천으로 사용하지 않는다.

## Report Structure

1. 결론을 먼저 제시하는 기술 요약
2. 평가 범위와 metric 정의
3. C0/C1 surface, C5 standalone, C6 fixed-slot 단계별 결과
4. target 및 hard-cohort guard 결과
5. FiCR migration 해석
6. 무결성·예산·provenance 제한
7. 최종 판단과 후속 실험 방향
8. canonical source artifact 목록

## Acceptance Criteria

- 상세 MD 파일이 Git에 추적된다.
- V9 dashboard run의 report 경로가 상세 MD 파일을 가리킨다.
- manifest에 포함된 `report_markdown_ko`가 상세 MD 파일과 byte-for-byte 동일하다.
- Python이 상세 보고서 문장이나 표를 동적으로 조립하지 않는다.
- gitless HTTP 배포에서도 차트 4개와 상세 보고서가 유지된다.
- 기존 signed closeout manifest 검증과 terminal state는 변하지 않는다.
