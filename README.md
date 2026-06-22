# MotionCapture

Intel RealSense D455 + YOLOv8-Pose 기반 단일 인물 모션 캡처. 실시간으로 3D 스켈레톤을 추출해 **BVH/FBX 애니메이션 + T-pose 바인드 FBX**를 출력합니다.

## 특징

- **단일 인물 캡처**: 가장 큰 박스 1명 자동 선택 (트래킹 없음)
- **3D 역투영**: RealSense Color/Depth 정렬 + intrinsics 기반
- **이중 평활화**: One Euro 필터 / Kalman 등속도 모델 단축키 토글
- **YOLO 모델 런타임 전환**: nano / small / medium 단축키 순환
- **22 관절 Humanoid**: COCO-17에 Hips/Spine/Neck/Head 자동 파생
- **본 길이 정규화**: 첫 30프레임 reference로 프레임 간 길이 흔들림 제거
- **회전 기반 BVH**: ZYX Euler, Unity/Unreal Humanoid retarget 호환
- **T-pose 바인드 FBX 자동 생성**: motion과 동일 본 길이로 retarget source rig 즉시 사용
- **Windows exe 배포**: PyInstaller로 단일 폴더 패키징

## 요구 사항

| 항목 | 권장 |
|---|---|
| OS | Windows 11 |
| Python | 3.10 (3.13 + cu128 + torch 2.10 환경에서도 검증됨) |
| GPU | CUDA 지원 (선택, CPU도 동작) |
| 카메라 | Intel RealSense D455 |
| 외부 도구 | Blender 4.5 LTS (FBX 변환용, 미설치 시 BVH만 저장) |

## 설치

```powershell
conda create -n mocap python=3.10 -y
conda activate mocap
pip install -r requirements.txt
```

GPU 추론을 쓰려면 CUDA 빌드의 PyTorch를 따로 설치하세요:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 실행

```powershell
python main.py
```

처음 실행 시 `yolov8n-pose.pt`가 자동 다운로드됩니다. `--model-size s|m`을 쓰면 small/medium 모델도 자동 다운로드.

### 실행 중 단축키 (OpenCV 창 포커스 필요)

| 키 | 동작 |
|---|---|
| `r` | 녹화 시작 / 일시정지 토글 |
| `k` | Kalman 레벨 순환 (OFF → LIGHT → MEDIUM → STRONG) |
| `m` | YOLO 모델 크기 순환 (NANO → SMALL → MEDIUM) — 녹화 중에는 차단 |
| `q` | 종료 → BVH/FBX + T-pose 출력 |

### CLI 옵션

```text
--model-size {n,s,m}   YOLOv8-pose 크기 (기본 n)
--model PATH           명시적 모델 경로 (override --model-size)
--device cuda:0|cpu    추론 디바이스
--conf 0.35            YOLO confidence threshold
--ref-frames 30        본 길이 reference 추정에 사용할 첫 N 프레임
--output-dir output    출력 폴더
--no-fbx               BVH만 출력, FBX 변환 스킵
```

## 출력

```
output/
├── motion.bvh         애니메이션 (회전 기반, N 프레임)
├── motion.fbx         애니메이션 FBX
├── base_t_pose.bvh    T-pose 1 프레임 (motion과 동일 본 길이)
├── base_t_pose.fbx    T-pose FBX (retarget source rig 용)
└── meta.json          intrinsics, depth_scale, FPS, YOLO 모델 정보
```

`motion.fbx`와 `base_t_pose.fbx`는 본 길이가 정확히 일치합니다. Unity/Unreal/MotionBuilder의 Humanoid retarget 시 source rig로 그대로 사용 가능.

## 파이프라인

```
D455  ──RGB+Depth──▶ Align ──▶ YOLO Pose (n/s/m)
                                        │
                                  COCO-17 (u,v)
                                        │
                                Depth 5x5 median
                                        │
                              ┌─────────┴─────────┐
                              ▼                   ▼
                       One Euro Filter      Kalman CV3D
                              └──── 'k' 키 ─────┘
                                        │
                                 Deproject 3D
                                        │
                              RealSense → FBX 좌표
                                        │
                          22관절 humanoid (5개 파생)
                                        │
                       본 길이 정규화 (첫 30프레임 ref)
                                        │
                                녹화 ('r' 토글)
                                        │
                          BVH (회전 기반) → Blender → FBX
                                  + base_t_pose.bvh/fbx
```

## 단축키별 차이 비교

같은 동작을 녹화하면서 `k`로 Kalman 레벨을 바꿔보면 구간별로 부드러움 차이가 나타납니다.

| 레벨 | jitter (cm/frame) | 효과 | 사용 |
|---|---:|---|---|
| OFF | 1.42 | One Euro 기본 | 빠른 동작 |
| LIGHT | 1.44 | OFF와 비슷 | 미세 조정 |
| MEDIUM | 0.92 | 35% 부드러움 | 일반 권장 |
| STRONG | 0.72 | 50% 부드러움, 지연 큼 | 슬로우 모션 |

## Windows exe 빌드

```powershell
pip install pyinstaller
pyinstaller --noconfirm MotionCapture.spec
```
결과: `dist/MotionCapture/MotionCapture.exe` + `dist/MotionCapture/_internal/` (≈ 6 GB, torch+CUDA+TensorRT 포함). 배포 시 폴더 전체를 복사하고 대상 PC에 RealSense SDK 드라이버를 설치하세요.

## 폴더 구조

```
.
├── main.py                          # 오케스트레이터 + UI 루프
├── requirements.txt
├── MotionCapture.spec               # PyInstaller spec
├── CLAUDE.md                        # 개발 지침서
├── README.md
├── src/
│   ├── capture/realsense_stream.py  # D455 스트리밍
│   ├── pose/yolo_pose.py            # YOLOv8-pose + 단일 인물 선택
│   ├── geometry/
│   │   ├── filters.py               # OneEuro, Kalman CV3D, depth median
│   │   ├── deproject.py             # 2D + depth → 3D
│   │   └── skeleton.py              # COCO→22관절, 좌표 변환, T-pose 생성
│   └── exporter/
│       ├── bvh_writer.py            # 회전 기반 BVH
│       └── fbx_convert.py           # Blender CLI 호출
├── assets/bvh_to_fbx.py             # Blender bpy 변환 스크립트
└── output/                          # 결과물 (gitignore)
```

## 라이선스

본 저장소는 개인 개발 용도로 작성되었습니다. 사용된 외부 라이브러리(ultralytics YOLO, pyrealsense2, OpenCV, scipy 등)의 라이선스를 별도로 확인해 주세요.

## 참고

자세한 설계 의도, 알고리즘, 알려진 함정은 [CLAUDE.md](CLAUDE.md) 참고.
