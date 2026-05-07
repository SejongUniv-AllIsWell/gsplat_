# 작업 규칙 (필독)

이 저장소는 업스트림 gsplat 라이브러리입니다. **gsplat 본체는 절대 수정하지 않고**,
gsplat을 import해서 쓰는 실험 코드만 신규 추가합니다.

## 수정 가능한 경로 (화이트리스트)

다음 경로의 파일만 Edit/Write 가능합니다. 그 외는 **read-only**.

- `examples/cuboid_trainer_soft.py` (신규)
- `examples/cuboid_trainer_hard.py` (신규)
- `examples/cuboid/**` (신규 디렉토리, cuboid 제약 관련 모듈)
- `claude.md` (이 파일)
- `.claude/**` (Claude 설정/플랜)
- `memo.md` (작업 메모, 사용자 자유 사용)

## 절대 수정 금지

- `gsplat/**` (라이브러리 본체)
- `examples/` 내 기존 파일:
  - `simple_trainer.py`, `simple_trainer_2dgs.py`
  - `gsplat_viewer.py`, `gsplat_viewer_2dgs.py`
  - `datasets/**`, `utils.py`, 등 모든 기존 파일
- `pyproject.toml`, `setup.py`, requirements 파일류
- `docs/**`, `tests/**`

기존 파일에 버그나 개선점이 보여도 **수정하지 말고** cuboid 쪽 코드에서 우회하거나
사용자에게 질문하세요. 시그니처 변경, 인자 추가, 동작 변경 모두 금지.

## 패턴

- gsplat 라이브러리 함수는 `from gsplat import ...` 로 import해서 사용.
- `examples/simple_trainer.py`의 함수/클래스가 필요하면 직접 import 또는 통째로 복사
  (gsplat 자체 패턴: `simple_trainer_2dgs.py`가 `simple_trainer.py`를 통째 복사한 형태).
- 새 trainer 변형은 simple_trainer.py를 통째 복사 후 cuboid 부분만 수정한다.
- 새 모듈/유틸은 `examples/cuboid/` 안에 두어 일괄 관리.

## cuboid 관련 설계 참고

cuboid 관련 작업(질문, 수정, 디버깅 등)을 시작할 때는 먼저 다음 문서를
**Read 도구로 읽고** 진행하세요:

- **`examples/cuboid/DESIGN.md`** — 전체 설계 문서. Context, 결정 사항,
  핵심 수식, init 파이프라인, soft vs hard trainer 차이, CLI 인자,
  검증 방법, v2 메모 등 포함.

요약:
- 두 종류 trainer (soft/hard) 비교 실험 구조.
- cuboid.json은 외부 프론트엔드에서 생성 (또는 디버그용 region_picker).
  trainer는 파일 경로만 받음.
- v1 = AABB(축 정렬 박스). 비-직육면체는 v2.
