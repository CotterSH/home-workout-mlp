# 3D 관절 좌표로 홈트레이닝 동작 분류하기

3D 관절 좌표로 스쿼트, 팔굽혀펴기, 팔벌려뛰기를 구분하는 MLP를 학습했다. 교차검증에서 고른 모델은 공개 테스트에서 팔벌려뛰기 두 편을 스쿼트로 잘못 분류했다. 두 영상 모두 발이 화면 밖에 있었는데도 무릎 좌표는 매 프레임 나왔다. 이 좌표가 예측에 어떤 영향을 줬는지 살펴보고, 손목의 움직임으로 두 동작을 구분할 수 있는지 실험했다.

## 실행 방법

macOS Apple Silicon에서 Python 3.12.14와 PyTorch CPU로 실행했다. 저장소에 관절 좌표와 학습된 가중치가 있어 원본 영상 없이도 아래 예시를 확인할 수 있다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo data/poses/v_JumpingJack_g03_c01.npz
```

이 예시의 실제 동작은 팔벌려뛰기다. 모델은 스쿼트(`BodyWeightSquats`)를 84.1%로 예측한다. 직접 찍은 정면 팔벌려뛰기는 다음 명령으로 비교할 수 있다.

```bash
python -m scripts.demo data/recorded/JumpingJack_front.npz
```

<details>
<summary>원본 영상 없이 3D 자세를 보려면</summary>

제출 영상 오른쪽의 파란 모형은 MediaPipe가 추정한 관절 좌표를 보정한 뒤 그린 것이다. 화면 밖에 있는 다리도 추정값으로 표시된다. 자세를 그리는 코드는 분류에 관여하지 않는다. 영상 위의 구간 예측과 오른쪽 위의 전체 예측은 같은 joint4에서 나왔다.

아래 명령은 제출 영상에 나온 3D 자세와 예측만 따로 MP4로 저장한다. 분류 결과만 확인할 때는 이 단계를 건너뛰어도 된다. macOS에서는 C++ 컴파일러가 필요하다.

```bash
python -m pip install -r requirements-extract.txt
clang++ -std=c++17 -O3 -dynamiclib scripts/avatar.cpp -o scripts/avatar.dylib
python -m scripts.replay_pose JumpingJack_front personal/front.mp4
python -m scripts.replay_pose v_JumpingJack_g03_c01 personal/g03.mp4
```

Linux에서는 컴파일 명령을 `g++ -std=c++17 -O3 -shared -fPIC scripts/avatar.cpp -o scripts/avatar.so`로 바꾼다. 출력 영상에서 Clip은 한 편 전체, Window는 현재 프레임을 포함하는 30프레임 구간의 예측이다. 겹치는 구간 중 중심이 가장 가까운 것을 표시한다. 구간에 포함되지 않는 마지막 프레임에서는 Clip만 보인다.

</details>

### 전체 실험 재현

```bash
python -m scripts.reproduce
```

전처리부터 모델 학습, 평가, 후속 실험, 테스트까지 순서대로 실행한다. 기존 가중치와 결과표는 새로 쓴다. Windows PowerShell에서는 설치 전에 `.venv\Scripts\Activate.ps1`로 가상 환경을 활성화한다.

<details>
<summary>단계별로 실행할 때의 명령과 순서</summary>

```bash
python -m scripts.p1_2_post_processing
python -m scripts.p2_create_dataset
python -m scripts.p3_train_mlp
python -m scripts.p4_predict
python -m scripts.audit
python -m scripts.crop_check
python -m scripts.sensitivity
python -m scripts.controls
python -m scripts.robustness
python -m scripts.wrist
python -m scripts.reserve
python -m scripts.recorded
python -m unittest discover -s tests
```

세 번째 명령이 MLP를 학습하고 네 번째 명령이 공개 영상의 예측을 저장한다. 이후 실험에서 다시 학습한 모델은 본편 가중치를 덮어쓰지 않는다.

</details>

## 어떤 영상으로 학습하고 평가했나

[UCF101](https://www.crcv.ucf.edu/research/data-sets/ucf101/)의 [공식 분할 01](https://www.crcv.ucf.edu/wp-content/uploads/2019/03/UCF101TrainTestSplits-RecognitionTask.zip)을 따랐다. [영상 사본](https://huggingface.co/datasets/quchenyuan/UCF101-ZIP)에서 종목별 촬영 그룹마다 첫 영상만 골랐다. 파일 해시와 종목별 그룹 번호가 겹치지 않는지 확인했다. 서로 다른 그룹에 같은 사람이 나올 가능성은 있다.

| 구분 | 편수 | 용도 |
|---|---:|---|
| [개발 영상](data/clips.csv) | 30 | 운동별 10편. 매번 24편으로 학습하고 6편으로 검증 |
| 공개 테스트 | 15 | 모델을 정한 뒤 운동별 5편씩 평가 |
| 이전 과제 | 6 | 이미 결과를 본 영상이라 학습과 테스트 집계에서 제외 |
| [추가 검증](data/reserve/clips.csv) | 24 | 손목 실험의 비교 조건을 정한 뒤 남은 그룹에서 운동별 8편씩 확보 |
| [직접 촬영](data/recorded/clips.csv) | 6 | 같은 복도에서 세 운동을 정면과 측면으로 한 번씩 촬영 |

원본과 화면 아래를 자른 사본은 같은 묶음에 뒀다. 한 영상에서 나온 구간이 학습과 검증에 동시에 들어가지 않도록 영상부터 나누고 구간을 만들었다.

## 모델 선택과 테스트 결과

MediaPipe Pose가 추정한 관절 33개의 3차원 좌표를 사용했다. 누락된 프레임은 앞뒤 값으로 보간하고, 영상 양 끝은 가장 가까운 자세로 채웠다. 발끝 높이를 맞춘 후 가우시안 필터로 흔들림을 줄였다. 이 과정에서 실제 점프 높이 정보는 사라진다.

30프레임씩 15프레임 간격으로 읽었다. 구간마다 세 운동의 확률을 구하고 영상 전체에서 평균이 가장 높은 동작을 골랐다. 긴 영상에 구간이 더 많아도 한 편당 한 번만 채점했다.

| 모델 | 입력 | 5겹 교차검증 | 평균 로그 손실 | 공개 테스트 |
|---|---|---:|---:|---:|
| xyz | 30 × 33 × 3 좌표 | 81.1% | 0.989 | 14/15 |
| joint4 | 무릎·팔꿈치 각도와 발목 간격의 변화 폭, 몸통 기울기 중앙값 | 94.4% | 0.273 | 13/15 |
| arm5 | joint4에 위팔과 몸통 사이 각도의 90백분위수 추가 | 93.3% | 0.296 | 평가하지 않음 |
| full5 | arm5의 다섯 값을 영상 전체에서 한 번 계산 | 94.4% | 0.639 | 평가하지 않음 |

각 모델은 뉴런이 128개, 64개인 두 은닉층에 ReLU를 적용하고 세 운동의 점수를 출력한다. Adam, 학습률 0.001, 배치 크기 16, 교차 엔트로피로 30에포크까지 학습했다. 초기값 42, 7, 2026으로 개발 영상 30편을 세 번씩 평가했다.

joint4와 full5는 90건 중 85건을 맞혔다. 평균 로그 손실이 작은 joint4를 골라 초기값 42로 개발 영상 30편 전체를 다시 학습했다. 공개 테스트에서는 기본 모델이 한 편 더 맞혔다. [모델별 결과](results/cv_summary.csv)와 [정답과 오답의 손실 비교](results/cv_loss_breakdown.csv)에서 교차검증 결과를 확인할 수 있다.

![공개 테스트에서 기본 모델과 joint4가 각각 맞힌 영상 수와 오분류](results/test/confusion_matrix.png)

## 발이 화면 밖에 있을 때

공개 테스트의 [g03과 g05](results/test/predictions.csv)에서 무릎 각도 변화 폭은 42.4°와 34.9°였다. 맞힌 팔벌려뛰기 세 편은 6.5~8.2°였다. 화면 밖 무릎의 추정 위치가 흔들렸을 가능성이 있어 개발 영상 아래 35%를 잘라 좌표를 다시 추출했다.

화면 아래 35%를 자른 영상으로 검증했을 때, 원본만 학습한 모델은 90건 중 17건을 틀렸다. 원본을 두 번씩 학습하면 13건, 두 번째 원본을 잘린 사본으로 바꾸면 6건을 틀렸다. 학습량을 같게 맞춘 뒤에도 7건 차이가 났다. [학습 조건별 결과](results/robustness.csv)

### 손목이 어깨 높이를 지나는 횟수

양손목의 평균 높이에서 양어깨의 평균 높이를 빼고 몸통 길이로 나눴다. 어깨 부근에서 손목이 조금씩 흔들릴 때는 횟수에 포함하지 않으려고 절댓값이 0.1 이하인 값은 뺐다. 나머지 값의 부호가 바뀔 때마다 한 번씩 셌다. 비교용으로 90백분위수와 10백분위수의 차이도 구했다.

원본과 잘린 사본을 함께 학습한 모델에 통과 횟수를 추가했다. 아래 35%를 자른 개발 영상에서 기존 오답 6건을 모두 맞혔지만, 다른 두 영상에서 5건을 새로 틀렸다. 두 영상 모두 손목이 어깨 높이를 한 번도 지나지 않은 것으로 기록됐다. 그래서 영상 안에서 한 번이라도 통과하면 횟수를 쓰고, 그렇지 않으면 네 특징 모델을 쓰는 규칙을 정했다. 화면 아래 35%를 자른 개발 영상에서는 이 규칙으로 90건을 모두 맞혔다. 오답을 보고 만든 규칙이라 처음 보는 영상 24편에서도 같은 효과가 있는지 확인했다.

| 추가 검증 24편의 오답 수 | 기존 joint4 | 잘린 사본 추가 학습 | 손목 변화 폭 추가 | 통과 횟수 추가 | 조건부 선택 |
|---|---:|---:|---:|---:|---:|
| 원본 | 1 | 1 | 1 | 1 | 1 |
| 아래 35% 제거 | 9 | 6 | 1 | 0 | 2 |

아래 35%를 자른 새 영상에서는 조건부로 모델을 바꿨을 때 오히려 두 편을 더 틀렸다. 그중 스쿼트 g24는 두 팔을 앞으로 뻗은 채 유지해서 통과 횟수가 0이었다. 이 값을 그대로 넣으면 스쿼트로 맞혔는데, 네 특징 모델로 돌아가자 팔벌려뛰기로 잘못 분류했다. 손목을 놓친 경우와 팔을 고정한 경우가 같은 값으로 기록될 수 있다. 추가 검증 결과는 본편의 모델 선택에 쓰지 않았다.

[구간별 손목값](results/wrist/windows.csv) · [개발 영상 결과](results/wrist/summary.csv) · [추가 검증 결과](results/wrist/reserve_summary.csv) · [영상별 확률](results/wrist/reserve_predictions.csv)

## 직접 촬영한 여섯 편

기본 모델과 joint4 모두 여섯 편을 맞혔다. 다만 팔벌려뛰기를 구간별로 보면 86구간 중 9구간에서 스쿼트 확률이 더 높았다. 정면 영상의 첫 1초에는 아직 뛰기 전이라 두 발을 모으고 있었다. 한 사람이 한 장소에서 찍은 영상이라 촬영 환경이 달라도 같은 결과가 나올지는 더 확인해야 한다.

[직접 촬영 결과](results/recorded/predictions.csv) · [혼동 행렬](results/recorded/confusion_matrix.png) · [팔벌려뛰기 구간 비교](results/recorded/jack_windows.csv)

<details>
<summary>세부 분석과 원본 영상에서 좌표를 다시 추출하는 방법</summary>

- [검출에 실패한 g13의 기울기](results/g13_tilt.csv)와 [공개 영상별 관절 특징](results/feature_audit.csv)
- [특징을 하나씩 제외하거나 프레임 속도를 바꾼 결과](results/controls.csv)
- [구간 선택과 좌표 회전의 영향](results/sensitivity.csv)
- [추가 검증 영상의 관절값](results/wrist/reserve_features.csv)

원본 영상과 데모 MP4는 저장소에 포함하지 않았다. 영상 파일을 사용할 때만 아래 패키지를 설치한다. MediaPipe가 처음 실행될 때 Pose Heavy 모델을 내려받을 수 있다.

```bash
python -m pip install -r requirements-extract.txt
python -m scripts.demo /path/to/workout.mov
python -m scripts.demo /path/to/recordings --out personal --mp4 personal/demo.mp4
```

폴더를 평가할 때는 `recordings` 아래에 `BodyWeightSquats`, `PushUps`, `JumpingJack` 폴더를 만들고 운동에 맞게 파일을 넣는다. 30프레임보다 짧거나 전혀 검출되지 않은 영상은 미분류로 남겨 오답으로 센다. 한글 자막을 표시하려면 macOS 외 환경에서는 `MOTION_FONT`에 한글 폰트 경로를 지정한다.

공개 영상 51편은 `/path/to/videos/train/종목/파일.avi`와 `/path/to/videos/test/종목/파일.avi`, 추가 24편은 `/path/to/UCF-101/종목/파일.avi` 구조로 둔다. 다음 명령은 저장된 좌표를 다시 쓴다. 추가 검증용 팔벌려뛰기 g20은 파일 정보상 120프레임이지만 OpenCV에서 실제로 읽힌 116프레임을 썼다.

```bash
python -m scripts.p1_create_raw_keypoints /path/to/videos
python -m scripts.crop_check /path/to/videos
python -m scripts.crop_dev /path/to/videos --keep 0.65
python -m scripts.crop_dev /path/to/videos --keep 0.80
python -m scripts.reserve_poses /path/to/UCF-101
python -m scripts.reproduce
python -m scripts.render_motion /path/to/videos /path/to/public_demo.mp4
python -m scripts.comparison /path/to/UCF-101 comparison.mp4
```

위 명령의 영상은 결과 확인용으로, 제출본과 화면 구성이 다르다. 제출용 데모의 본편은 직접 촬영한 6편과 공개 테스트의 오답 2편이다. 오른쪽 위는 영상 전체의 예측이다. 아래 막대에서 주황색은 구간 예측과 영상의 실제 동작이 다른 부분이다. 마지막 세 장면은 추가 검증용 영상에서 네 방식의 결과를 비교한다.

</details>

수업 자료 AI_ML_Python_Final의 p1~p4와 과제 3의 높이 보정 코드를 바탕으로 작성했다. 공개 영상은 K. Soomro, A. R. Zamir, M. Shah의 *UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild* (2012)를 사용했다.
