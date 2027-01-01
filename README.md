# VisiVital

rPPG 기반 비접촉 건강 모니터링(혈압/혈당 참고값) 웹앱입니다.

## 1) 구현 범위 요약

- 측정 페이지
	- 카메라 기반 10초 측정, MediaPipe 얼굴 감지 오버레이
	- 프레임 압축/다운스케일 전송, 대용량 업로드 대응
	- 실시간 측정 품질 체크리스트(조명/움직임/얼굴정렬)
- 요약 페이지
	- 카드 순서: 혈압 → 혈당 → 신뢰도 추이 → 통합 추이 → 품질 체크리스트
	- 신뢰도 추이 미니차트
	- 혈압/혈당 통합 주간 추이(동시 비교)
	- 체크리스트 출처/점수 표시(실측 우선, 없으면 규칙기반 fallback)
- 생활관리 페이지
	- 오늘 vs 최근 7일 평균 (혈압/혈당)
	- 오늘 한 줄 코멘트
	- 추천 실천률 체크/개인 루틴 목표
	- 주간 변화 전/후 비교
	- 알림 설정
	- 습관 제안 카드/상세 모달
- 백엔드
	- Flask API(측정/요약/생활관리), API Key, Rate limit, 요청 크기 검증
	- SQLite 저장(측정값 + 습관 체크 + 알림 + 품질 지표)
	- 연구 모델 연동(BP), 모델 실패 시 fallback

## 2) 기술 스택

- Backend: Python 3.12+, Flask 3, SQLite, NumPy 2, SciPy, OpenCV, MediaPipe Tasks(FaceLandmarker), TensorFlow(선택)
- Frontend: Node.js 20.19+, React 19, Vite, React Router 7, Recharts 3, MediaPipe FaceMesh
- 환경: Windows 기준 개발/검증 (CI는 Windows + Ubuntu에서 테스트)

## 3) 실행 방법

### Backend
1. [backend](backend) 이동
2. Python 3.12 이상으로 가상환경 생성/활성화 (`py -3.12 -m venv .venv`)
3. `pip install -r requirements.txt`
	- 연구용 BP 모델(`RESEARCH_BP_MODEL_PATH`, .h5)을 쓸 때만: `pip install -r requirements-research.txt` (TensorFlow)
	- `opencv-python`이 이미 설치된 환경이면 먼저 제거하세요(`pip uninstall opencv-python`). MediaPipe가 쓰는 `opencv-contrib-python`과 충돌합니다.
	- Linux 서버: MediaPipe용 시스템 라이브러리 필요 (`sudo apt-get install -y libegl1 libgles2`)
4. 루트 [.env](.env) 설정 확인
5. `python app.py`
6. 테스트: `pip install -r requirements-dev.txt` 후 `python -m pytest`

### Frontend
1. [frontend](frontend) 이동
2. `npm install`
3. `npm start` (Vite 개발 서버, http://localhost:3000, `/api`는 백엔드 5000번으로 프록시)
4. 배포용 빌드: `npm run build` → `frontend/build`, 미리보기: `npm run preview`
	- 환경변수는 기존과 같이 `frontend/.env`의 `REACT_APP_*` 사용

## 4) 환경 변수(.env)

주요 값:
- `DEMO_USER_ID=demo-user` (고정 사용자)
- `API_KEY` (프론트 요청 키와 동일해야 함)
- `RESEARCH_BP_MODEL_PATH` (MS-TCN 가중치 `.h5` 파일 경로)
- `RESEARCH_SCALER_INFO_PATH` (학습 시 사용한 스케일러 통계 파일)
- `RESEARCH_MODEL_TARGET_LEN=875` (모델 입력 길이, 샘플 수)
- `RESEARCH_MODEL_FS` (모델 **학습 샘플링레이트(Hz)**. >0이면 rPPG 신호를 이 레이트로 리샘플 후 `TARGET_LEN` 윈도우를 취해 실제 주파수 성분을 보존합니다. 모르면 0으로 두면 전체 캡처를 `TARGET_LEN` 샘플로 늘리는 레거시 방식 사용)
- `USE_DUMMY_GLUCOSE=True` (현재 혈당은 참고용 더미 모드)

배포 시 실제 경로에 맞게 수정하세요.

### 연구 BP 모델(MS-TCN) 가중치 배치

이 저장소에는 모델 가중치가 포함되어 있지 않습니다. **가중치가 없으면 혈압은
경험식(심박/HRV 기반) 폴백으로 추정**되며, 결과 화면의 "혈압 추정 소스"에
`경험식 추정 — 연구 모델 미적용`으로 표시됩니다. 연구 모델을 사용하려면:

1. MS-TCN 가중치(`ms_tcn_attention_best_weights.h5` 등)와 커스텀 레이어 모듈
   (`models/ms_tcn_attention_model.py`)을 확보합니다.
2. `.env`에 `RESEARCH_BP_MODEL_PATH`로 가중치 경로를 지정하거나, 백엔드 상위에
   `Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/` 디렉터리 구조로 배치합니다.
3. 학습 스케일러 통계를 `RESEARCH_SCALER_INFO_PATH`로 지정하고, 학습 샘플링레이트를
   `RESEARCH_MODEL_FS`로 설정합니다(주파수 정합 리샘플 활성화).

### 신호 파이프라인 검증

임상 정확도는 그라운드트루스 없이 검증할 수 없지만, 신호처리 정합성은 합성 신호로
검증할 수 있습니다(알려진 심박 복원 오차, SNR, NaN 안전성, POS vs CHROM 회귀):

```
python backend/tests/test_signal_pipeline.py
```

## 5) 배포 (운영 서버)

라이브: **https://yonseihci.kro.kr/** — Oracle Cloud VM + Docker Compose(backend/frontend/caddy).

가장 쉬운 방법은 **GitHub Actions**입니다:
- 1‑클릭: GitHub → Actions → **"Deploy (server)"** → *Run workflow*
- `main`에 병합해도 자동 배포되지 않습니다. `check`로 서버를 점검한 뒤 `deploy`를 실행합니다.
- 워크플로우: [.github/workflows/deploy.yml](.github/workflows/deploy.yml) · 수동 스크립트: [scripts/deploy.sh](scripts/deploy.sh)

전체 절차·필요 Secrets·롤백·연구 모델 활성화는 **[docs/DEPLOY.md](docs/DEPLOY.md)** 참고.

### 배포 번들 (다른 PC 로컬 실행용)
- [deploy_bundle](deploy_bundle) — backend/frontend 소스 + build + docs + 실행 스크립트

## 6) GitHub 백업(권장 절차)

프로젝트 루트에서:
1. `git init`
2. `git add .`
3. `git commit -m "backup: visivital full implementation"`
4. GitHub 새 저장소 생성 후 remote 연결
5. `git push -u origin main`

## 7) 문제 해결

- 프론트가 안 뜰 때: Node PATH 확인, `npm start` 재실행
- API 실패: `http://127.0.0.1:5000/api/health` 확인
- 체크리스트 fallback 고정: 최신 측정 저장 여부/백엔드 재시작 확인
- 시간 라벨 미표시: 브라우저 캐시 삭제 후 새로고침

## 8) 면책

본 서비스는 의료인의 진단/치료를 대체하지 않으며, 자가 건강관리 참고용입니다.

## 9) 자동 유지보수(권장)

다음 자동화 설정이 포함되어 있습니다.

- 의존성 자동 업데이트(PR 생성)
	- [.github/dependabot.yml](.github/dependabot.yml)
	- 대상: `frontend`(npm), `backend`(pip), GitHub Actions
	- 주기: 매주 월요일
- 기본 CI 점검
	- [.github/workflows/ci-maintenance.yml](.github/workflows/ci-maintenance.yml)
	- Frontend: `npm ci` + `npm run build` + `npm audit`(고위험)
	- Backend: Windows/Ubuntu × Python 3.12에서 `pytest` (API 전체 + 얼굴 이미지 기반 측정 파이프라인)
	- E2E: 프로덕션 빌드 + 실제 백엔드 + 가짜 카메라(얼굴 영상)로 측정→요약 차트→생활관리 스모크 테스트
- 운영 서버 배포(수동 1‑클릭만)
	- [.github/workflows/deploy.yml](.github/workflows/deploy.yml) — SSH 소스 동기화 + `docker compose` 재빌드 + health 체크
	- 상세: [docs/DEPLOY.md](docs/DEPLOY.md)
- Dependabot PR 자동 병합
	- [.github/workflows/dependabot-auto-merge.yml](.github/workflows/dependabot-auto-merge.yml)
	- patch/minor: 생태계별 그룹 PR로 묶어 CI 통과 시 자동 squash merge
	- major: `major-update` 라벨을 달고 수동 검토

### 운영 루틴

1. 자동 생성된 의존성 PR은 CI 통과 시 자동 병합
2. 월 1회 릴리즈 브랜치에서 실서버 스모크 테스트
3. 주요 패키지(`react`, `vite`, `mediapipe`, `tensorflow`, `flask`)는
	 보안 공지(CVE) 발생 시 주간 주기와 무관하게 즉시 업데이트

### GitHub에서 자동화 활성화 전 확인

- 저장소를 GitHub 원격에 푸시해야 워크플로가 실행됩니다.
- Actions/Dependabot 권한이 저장소 설정에서 활성화되어 있어야 합니다.
