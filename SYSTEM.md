# 엘리베이터 1–5층 버튼 누르기

전동휠체어에 달린 PiPER 팔이 MuJoCo에서 한국어 명령을 받고, 버튼 면에 그려진 숫자를 읽어 그 층만 누른다. 문장 분류만 로컬 언어 모델이 하고, 어느 버튼을 누를지와 관절을 얼마나 돌릴지는 학습된 동작 모델 없이 계산한다.

## 사용 모델

| 역할 | 이름 | 실행 위치 |
| --- | --- | --- |
| 문장 분류 | EXAONE 4.0 1.2B, `EXAONE-4.0-1.2B-Q4_K_M.gguf` | 노트북 CPU, llama.cpp |
| 버튼 인식 | 없음. 7세그먼트 획과 카메라 광선 | 같은 프로세스 |
| 팔 제어 | 없음. 감쇠 최소제곱 역기구학 | 같은 프로세스 |

EXAONE 라이선스는 EXAONE AI Model License Agreement 1.2 - NC이며, 교육 목적 사용이 허용된다. 문장은 외부 API로 보내지 않는다.

## 명령을 행동으로 매핑

장면의 버튼은 1층부터 5층까지다. 분류 결과는 다음 중 하나다.

| 라벨 | 행동 |
| --- | --- |
| `press_1` … `press_5` | 그 층의 슬라이드 관절만 누르러 간다 |
| `wait` | 팔을 그대로 둔다 |
| `reject` | 6층 이상처럼 장면에 없는 층이라 거절하고 팔을 두지 않는다 |
| `ask` | 층이 없거나 둘 이상이라 되묻고 팔을 두지 않는다 |

기본 실행은 EXAONE이 라벨을 고르고, `button_task/nlu.py`의 단어 규칙이 한 번 더 막는다.

1. 공백을 지우고 `삼층`을 `3층`처럼 바꾼다.
2. `누르지`, `대기`, `정지`가 있으면 `wait`다. 언어 모델이 누르기라고 해도 규칙은 이긴다.
3. 문장에 1–5층이 하나만 있으면 그 층이 이긴다. EXAONE이 다른 `press_*`를 내도 문장의 층으로 바꾼다.
4. 6–9층만 있으면 `reject`다.
5. 층이 둘 이상이거나, 누르라는 동사만 있고 층이 없으면 `ask`다. 층 없이 `press_*`가 나와도 `ask`로 내린다.
6. 모델 출력을 라벨로 읽지 못하면 규칙 결과를 쓴다.

`press_N`만 팔이 움직인다. 목표 관절은 `button_N_slide`이고, 성공은 그 변위가 10 mm 이상일 때다. 다른 층이 눌려도 성공이 아니다.

예: `3층 버튼눌러줘`는 `press_3`가 되고, 카메라가 숫자 3을 읽은 뒤 `button_3_slide`를 약 15.6 mm 눌렀다.

## 특정 버튼을 누르는 관절 계산

팔 끝 좌표는 카메라가 아니라 시뮬레이터의 `ee_site`에서 읽는다. 카메라가 만드는 좌표는 버튼 표면뿐이다.

1. **목표 점.** 기본 `--mode vision`은 `head_rgb`(960×1280)에서 밝은 원판을 찾고, 버튼의 오른쪽·위 축으로 검은 획을 7세그먼트와 비교해 요청한 숫자를 고른다. 그 픽셀에 광선을 쏴 맞은 표면 점을 목표로 한다. `--mode state`는 카메라 없이 `button_N_target` 사이트 좌표를 쓴다.
2. **두 개의 끝점 목표.** 패널 앞은 +Y, 누르는 방향은 -Y다. 광선으로 찾은 표면이면 앞에서 60 mm(`접근`), 표면 안쪽으로 20 mm(`가압`)다. 사이트 좌표면 사이트보다 +Y로 50 mm, -Y로 35 mm다.
3. **역기구학.** `joint1`–`joint6`만 푼다. 그리퍼는 0으로 둔다. 현재 각을 씨앗으로 접근 자세를 구하고, 그 해를 씨앗으로 가압 자세를 구한다. 가압 자세의 위치 오차가 8 mm를 넘으면 팔을 움직이지 않는다.
4. **반복 한 스텝.** 끝점 위치 야코비안 \(J\)(3×6)와 위치 오차 \(e\)로 감쇠 최소제곱 해를 낸다. \(\lambda = 0.08\)이다.

\[
\Delta q = J^{\mathsf T}(JJ^{\mathsf T}+\lambda^2 I)^{-1} e
\]

한 스텝은 최대 0.25 rad이고, 관절 한계 안으로 자른 뒤 오차가 1 mm 미만이거나 80회가 될 때까지 반복한다. 자세(회전)는 맞추지 않고 끝점 위치만 맞춘다.

5. **실행.** 계산된 각을 위치 제어 액추에이터 목표로 넣는다. 접근 자세를 최대 2초, 가압 자세를 최대 2.2초 추적한다. 해당 `button_N_slide`가 10 mm 이상이면 성공으로 보고 접근 자세로 물러난다. 팔 링크 충돌은 꺼져 있으므로, 부를 때 `ee_site`와 같은 자리에 반지름 12 mm 구 `ee_pusher`를 넣어 그 구가 버튼을 민다.

## 실행

```powershell
python run_button_task.py "3층 버튼눌러줘"
python run_button_task.py --classify-only "세 번째 층 버튼을 골라줘"
python run_button_task.py --video "4층 버튼을 눌러줘"
python run_button_task.py --eval
```

`--mode state`는 카메라 대신 `button_N_target`을 쓴다. `--nlu rules`는 EXAONE 없이 단어 규칙만 쓴다. `--eval`의 물리 시험은 규칙 분류로 돈다.

영상은 `results/press_vision.gif`, 반복 평가 수치는 `results/button_eval.json`에 저장된다. 옵션 없는 실행은 터미널에만 출력한다.

## 파일

### `wheelchair_piper_lite.xml`

휠체어는 고정이고, PiPER 6축과 그리퍼, `head_rgb`, `wrist_rgb`가 있다. 엘리베이터 패널에는 1–5층 버튼이 있고 각 면에 7세그먼트 숫자가 있다. 슬라이드는 `button_N_slide`, 범위 0–15 mm다. 팔 몸통 충돌은 꺼져 있다.

### `run_button_task.py`

명령행 입구다. 기본은 EXAONE 분류와 카메라 인식이다.

### `button_task/task.py`

한 번의 명령을 물리 시뮬레이션으로 수행한다. 의도 분류, 해당 층 목표 좌표, 접근, 가압, 10 mm 성공 판정, 후퇴를 순서대로 호출한다.

### `button_task/nlu_llm.py`

EXAONE 4.0 1.2B를 llama.cpp로 실행한다. 모델 파일은 `models/EXAONE-4.0-1.2B-Q4_K_M.gguf`다. 프롬프트는 `press_1`–`press_5`, `wait`, `reject`, `ask`만 출력하게 하고, 규칙이 최종 보정한다.

### `button_task/nlu.py`

단어 규칙 분류기다. EXAONE의 안전장치로도 쓰인다.

### `button_task/perceive.py`

`head_rgb`에서 버튼 숫자를 읽고, 그 픽셀의 광선이 맞은 3차원 점을 만든다.

### `button_task/ik.py`

`ee_site`와 목표 좌표의 위치 오차를 감쇠 최소제곱으로 줄여 6개 팔 관절 각도를 낸다.

### `button_task/scene.py`

불러올 때 `ee_pusher`와 시연 카메라 `eval_cam`을 넣는다. 패널 위치와 초기 관절을 시험 조건으로 바꾼다.

### `button_task/evaluate.py`

기본 10회, 패널을 옮긴 변화 10회, 명령 점검을 상태 기반과 카메라 기반으로 측정해 `results/button_eval.json`에 저장한다.

### `button_task/__init__.py`

성공 기준 상수 `0.010` m를 둔다.

### `requirements.txt`

MuJoCo, NumPy, Pillow, imageio, huggingface_hub. 언어 모델 실행은 Python 바인딩 대신 llama.cpp 실행 파일을 쓴다.
