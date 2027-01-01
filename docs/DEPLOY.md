# VisiVital 배포 가이드 (운영)

라이브: **https://yonseihci.kro.kr/**

## 1) 운영 아키텍처

- **호스트**: Oracle Cloud Ubuntu VM (`ubuntu@<HOST>`)
- **앱 경로**: `/home/ubuntu/Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/Web/visi-vital`
- **Docker Compose 3 컨테이너**
  - `visivital-backend` — Flask API (`python:3.12-slim`), 포트 5000
  - `visivital-frontend` — React 빌드 → nginx 정적 서빙 (`node:24-alpine` 빌드 → `nginx:1.27-alpine`), 포트 3000
  - `visivital-caddy` — 리버스 프록시 + TLS(도메인 처리)
- 프론트는 **컨테이너 빌드 시 내부에서 `npm run build`** 하므로, 소스만 올리고 `docker compose build` 하면 됩니다(서버에서 별도 빌드 불필요).
- DB(SQLite)는 `./data` 볼륨에 영속 — 재배포로 사라지지 않습니다.

> 참고: GitHub 레포 구조(루트에 `frontend/`·`backend/`)와 서버 구조(`…/Web/visi-vital/…`)가 다릅니다. 서버는 GitHub을 `git pull` 하지 않고 **소스 동기화 + Docker 재빌드**로 갱신됩니다.

## 2) 배포 방법 A — GitHub Actions (권장, 쉬움)

워크플로우: [`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml)

GitHub → Actions → "Deploy (server)" → *Run workflow*에서 `mode`를 고릅니다. `main`에 병합해도 자동으로 배포되지 않습니다.

| mode | 하는 일 |
|---|---|
| `check` | 서버 상태를 읽기만 합니다(CPU · 디스크 · 컨테이너 · 지금 버전이 응답하는지). 바꾸는 것은 없습니다. |
| `deploy` | 백업 → 빌드 → 새 이미지 시험 → 교체 → 확인. 실패하면 이전 버전으로 되돌립니다. |

**먼저 `check`를 돌려 `ready to deploy`를 확인한 뒤 `deploy`를 돌리세요.**

- 함께 올라가는 것: 앱 소스, `requirements.txt`, `package.json`+lock, `deploy/`의 Dockerfile 두 개
- 서버의 것을 그대로 쓰는 것: `docker-compose.yml`, `frontend/nginx.conf`, Caddy 설정, `.env`, `data/`
- 빌드와 시험이 끝날 때까지 이전 컨테이너가 계속 서비스합니다.
- 연구 BP 모델이 설정된 서버에서는 멈춥니다. 새 이미지에는 TensorFlow가 없습니다(6절).

### 필요한 Secrets (Settings → Secrets and variables → Actions)

| 이름 | 값 예시 |
|---|---|
| `DEPLOY_SSH_KEY` | 서버 접속 개인키(PEM 전체 내용) |
| `DEPLOY_HOST` | `203.0.113.10` (예시 주소) |
| `DEPLOY_USER` | `ubuntu` |
| `DEPLOY_APP_DIR` | `/home/ubuntu/Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/Web/visi-vital` |
| `HEALTHCHECK_URL` | (선택) `https://yonseihci.kro.kr/api/health` |

```bash
# gh CLI로 한 번에 등록 (개인키 파일 경로/호스트는 실제 값으로)
gh secret set DEPLOY_SSH_KEY  < /path/to/ssh-key.key
gh secret set DEPLOY_HOST     --body "<HOST>"
gh secret set DEPLOY_USER     --body "ubuntu"
gh secret set DEPLOY_APP_DIR  --body "/home/ubuntu/Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/Web/visi-vital"
```

## 3) 배포 방법 B — 수동 스크립트

로컬 클론에서 직접 배포합니다. GitHub Actions와 같은 절차입니다. Git Bash:

```bash
KEY=/path/to/ssh-key.key SERVER=ubuntu@<HOST> bash scripts/deploy.sh check
KEY=/path/to/ssh-key.key SERVER=ubuntu@<HOST> bash scripts/deploy.sh deploy
```

절차를 고쳤으면 `bash deploy/rehearsal.sh`로 가짜 서버에서 먼저 연습합니다(도커 필요, PR에서는 자동).

## 4) 롤백

배포가 실패하면 자동으로 되돌아갑니다. 성공한 뒤에 손으로 되돌리려면, 배포 기록 끝에 나온 `<시각>`을 씁니다.

```bash
ssh -i <key> ubuntu@<HOST>
cd /home/ubuntu/Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/Web/visi-vital
rm -rf frontend/src frontend/public
tar xzf ~/visivital-backups/<시각>/app.tgz
for s in backend frontend; do
  docker tag visivital-rollback-$s:<시각> "$(docker inspect -f '{{.Config.Image}}' "$(docker compose ps -q $s)")"
done
docker compose up -d --no-build --no-deps --force-recreate backend
docker compose up -d --no-build --no-deps --force-recreate frontend
```

`~/visivital-backups/<시각>/data.tgz`는 배포 직전의 측정 기록입니다. 백업과 `visivital-rollback-*` 이미지는 자동으로 지우지 않으니, 디스크가 부족하면 오래된 것을 지우세요.

## 5) 검증 체크리스트

- 컨테이너 상태: `docker ps` 에서 frontend/backend/caddy 가 `Up`
- 헬스: `curl -fsS https://yonseihci.kro.kr/api/health` → `{"status":"ok"}`
- 프론트 번들 해시 변경 확인: `curl -s https://yonseihci.kro.kr/ | grep -o 'assets/index-[A-Za-z0-9_-]*\.js'`
- 백엔드 변경은 **컨테이너 재시작 시 적용**(위 `up -d`에 포함)

## 6) 연구 BP 모델(MS-TCN) 활성화 (선택)

기본 이미지에는 TensorFlow가 없고 가중치도 없어 **혈압=경험식, 혈당=더미**입니다. 실제 연구 모델을 쓰려면 `docker-compose.yml`(서버)의 backend 환경에 다음을 설정하고, `deploy/backend.Dockerfile`이 `requirements-research.txt`를 설치하게 바꾼 뒤 재배포해야 합니다:

- `RESEARCH_BP_MODEL_PATH` = 가중치 `.h5` 경로(컨테이너 내부, 볼륨 마운트 필요)
- `RESEARCH_SCALER_INFO_PATH` = 스케일러 통계 파일
- `RESEARCH_MODEL_FS` = 학습 샘플링레이트(Hz). 설정 시 주파수 정합 리샘플 활성화

## 7) 신호 파이프라인 검증(로컬, 그라운드트루스 불필요)

```bash
python backend/tests/test_signal_pipeline.py
```
합성 신호로 심박 복원 오차·SNR·NaN 안전성·POS vs CHROM 회귀를 점검합니다.
