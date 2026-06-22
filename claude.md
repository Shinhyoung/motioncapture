# RealSense D455 + YOLO Pose → BVH/FBX 모션 캡처 — 개발 지침

Intel RealSense D455 카메라로 **단일 인물** 1명의 2D 스켈레톤을 YOLO Pose로 검출하고, Depth 데이터로 3D 역투영(Deprojection)한 뒤, 누적된 모션 시퀀스를 **BVH + FBX 애니메이션 파일**과 **T-pose 바인드 FBX**로 동시에 저장하는 파이프라인. (VS Code + Claude Code 환경, Windows 11 + Conda Python 3.10/3.13 양쪽 모두 검증됨)

---

## 0. 현재 구현 요약 (2026-06-22 기준)

| 항목 | 구현 |
|---|---|
| 입력 카메라 | RealSense D455, Color 1280×720@30 + Depth 848×480@30, `rs.align(rs.stream.color)` |
| 인물 검출 | YOLOv8-pose, **단일 인물 = 최대 면적 박스 1명** (track=True 미사용) |
| 모델 크기 | **NANO / SMALL / MEDIUM** 런타임 전환 가능 (`m` 키, 또는 `--model-size n\|s\|m`) |
| Depth 샘플링 | 5×5 윈도우 median (0 제외) → `rs.rs2_deproject_pixel_to_point` |
| Hole/결측 처리 | 직전 프레임 좌표 fallback + valid mask |
| 시간 평활화 | **One Euro Filter** (기본) ↔ **Kalman 등속도 모델** (단축키 `k` 토글) |
| 좌표 변환 | RealSense (X-right, Y-down, Z-forward, m) → FBX (Y-up, cm). `X*100, -Y*100, -Z*100` |
| 파생 관절 | COCO-17(17) → Humanoid 22관절 (Hips/Spine/Neck/Head/MidShoulder 5개 파생) |
| 본 길이 정규화 | 녹화 시작 후 첫 30프레임의 본 길이 median을 reference로 고정 |
| BVH 출력 | 회전 기반, ZYX Euler, 부모 좌표계 기준 자식 오프셋 정렬 (scipy `align_vectors`) |
| FBX 출력 | Blender CLI(`--background --python`) 호출, 동봉 [assets/bvh_to_fbx.py](assets/bvh_to_fbx.py) 사용 |
| T-pose 바인드 | **매 출력 시 `base_t_pose.bvh/fbx` 자동 생성** (motion과 동일 본 길이 reference) |
| 메타데이터 | `meta.json`에 intrinsics, depth_scale, FPS, YOLO 모델 경로/이름/SHA1, joint 이름 기록 |
| exe 패키징 | PyInstaller `MotionCapture.spec`, 145 MB exe + 6.1 GB 런타임 폴더 (CUDA/TensorRT 포함) |

---

## 1. 개발 환경

- **OS**: Windows 11
- **IDE**: VS Code + Claude Code
- **Python**: 3.10 권장 (현재 환경은 3.13 + cu128 + torch 2.10에서도 동작 검증)
- **GPU**: CUDA 지원 GPU 권장. CPU도 동작.
- **외부 도구**: Blender 4.5 LTS (FBX 변환용, `BLENDER_EXE` 환경 변수 또는 표준 설치 경로 자동 탐색)

### 핵심 라이브러리 (현재 [requirements.txt](requirements.txt) 기준)
- `pyrealsense2==2.55.1.6486` — D455 스트리밍/정렬/Intrinsic
- `ultralytics>=8.3.0` — YOLOv8-pose
- `opencv-python>=4.9.0` — 시각화/키 입력
- `numpy<2.0`, `scipy>=1.11.0`
- `torch>=2.1.0`, `torchvision>=0.16.0`

> FBX 출력은 Blender CLI 방식으로 안정화됨. `bpy` 모듈 직접 임포트나 Autodesk FBX SDK는 사용하지 않음.

---

## 2. 시스템 아키텍처

```
[D455] ──RGB+Depth──▶ [Align to Color]
                          │
                          ├─▶ RGB ──▶ [YOLO Pose (n/s/m 전환)] ──▶ 2D Keypoints (COCO-17)
                          │                                       │
                          └─▶ Depth ◀──────────────────────────────┘ (u,v) 5x5 median
                                                                  │
                                                  ┌───────────────┴───────────────┐
                                                  ▼                               ▼
                                       [One Euro Filter]                   [Kalman CV3D]
                                                  ▲                               ▲
                                                  └────── 'k' 키로 토글 ──────────┘
                                                                  │
                                                  [Deproject → 3D (m, RealSense 좌표)]
                                                                  │
                                                  [좌표축 변환 + cm 환산 + 파생관절(22)]
                                                                  │
                                                  [본 길이 정규화 (첫 30프레임 reference)]
                                                                  │
                                                                  ▼
                                                  [녹화 버퍼 누적] ─── 'r' 키 토글
                                                                  │
                                                                  ▼
                                              [BVH (rotation-based) → Blender → FBX]
                                                                  │
                                              + [base_t_pose.bvh/fbx 자동 생성]
```

### 2.A 단일 인물 선택
- `ultralytics.predict()` 결과에서 `boxes.xyxy` 면적이 가장 큰 person 1명 선택
- ID 트래킹 미사용 (싱글 타겟 시나리오에서 ID switch 리스크 회피)

### 2.B Kalman 등속도 필터 (단축키 `k`)
- 상태 `[x, y, z, vx, vy, vz]`, 측정 `[x, y, z]`
- 단계: `OFF / LIGHT / MEDIUM / STRONG` 순환
- 켜져 있을 때는 **One Euro를 우회**하고 Kalman만 동작 (캐스케이드 시 One Euro가 노이즈를 미리 다 제거해 Kalman 토글 효과가 안 보이는 문제로 인한 변경)
- 프리셋 (q = 가속도 분산, r = 측정 분산):

  | 레벨 | q | r | 효과 |
  |---|---:|---:|---|
  | OFF | — | — | One Euro만 (min_cutoff=1.0, beta=0.05) |
  | LIGHT | 0.5 | 0.02 | OFF와 비슷 |
  | MEDIUM | 0.05 | 0.1 | OFF 대비 35% 부드러움 |
  | STRONG | 0.005 | 0.5 | OFF 대비 50% 부드러움, 지연 큼 |

### 2.C 22-관절 Humanoid 계층
COCO-17에는 Hips/Spine/Neck/Head 루트가 없어 다음을 파생.

| 파생 관절 | 산식 |
|---|---|
| Hips | (LHip + RHip) / 2 |
| MidShoulder | (LSho + RSho) / 2 |
| Spine | Hips + (MidShoulder − Hips) × 0.5 |
| Neck | MidShoulder |
| Head | (LEar + REar) / 2 |

BVH 본 계층 (CLAUDE.md 원안 다이어그램 그대로 — 어깨/엉덩이가 Hips의 직접 자식):
```
Hips
├── Spine ── Neck ── Head
├── LeftShoulder ── LeftElbow ── LeftWrist
├── RightShoulder ── RightElbow ── RightWrist
├── LeftHip ── LeftKnee ── LeftAnkle
└── RightHip ── RightKnee ── RightAnkle
```
End Site offset(leaf bone): Head는 +Y(8 cm), 손목/발목은 -Y(5 cm / 8 cm).

### 2.D BVH 회전 알고리즘
1. 첫 녹화 프레임을 rest pose로 사용 (모든 local rotation = identity)
2. 매 프레임마다 각 본의 world rotation을 부모 좌표계에서 자식 오프셋 정렬 회전으로 계산
3. 자식 1개 → 최소 회전 (`np.cross + Rotation.from_rotvec`)
4. 자식 2개 이상 (Hips, Spine 등) → Procrustes (`scipy.spatial.transform.Rotation.align_vectors`)
5. `R_local = R_world_parent⁻¹ · R_world_self` → ZYX Euler 도수 변환 → BVH 채널에 기록

### 2.E T-pose 바인드 (`base_t_pose.fbx`)
- 동일한 16본 계층으로 단일 프레임 생성
- 본 길이는 녹화의 `BoneLengthReference`를 우선 사용 → motion.fbx와 비율 1:1 일치
- 미리 정의된 단위 방향 벡터(`_T_POSE_DIRS`)로 부모 → 자식 위치 누적
- 동일 Blender CLI 경로로 FBX 변환

---

## 3. 단축키 / CLI

### 실행 중 단축키 (OpenCV 창 포커스 필요)

| 키 | 동작 |
|---|---|
| `r` | 녹화 시작 / 일시정지 토글 |
| `k` | Kalman 레벨 순환 (OFF → LIGHT → MEDIUM → STRONG) |
| `m` | YOLO 모델 크기 순환 (NANO → SMALL → MEDIUM) — 녹화 중에는 차단 |
| `q` | 종료 → BVH/FBX + base_t_pose 출력 |

### CLI 옵션 ([main.py](main.py))
```text
--model-size {n,s,m}   YOLOv8-pose 크기 (기본 n)
--model PATH           명시적 모델 경로 (override --model-size)
--device cuda:0|cpu    추론 디바이스
--conf 0.35            YOLO confidence threshold
--ref-frames 30        본 길이 reference 추정에 사용할 첫 N 프레임
--output-dir output    출력 폴더
--no-fbx               BVH만 출력, FBX 변환 스킵
```

---

## 4. 산출물

```
output/
├── motion.bvh         애니메이션 (회전 기반, N 프레임)
├── motion.fbx         애니메이션 FBX (Blender CLI 변환)
├── base_t_pose.bvh    T-pose 1 프레임 (motion과 동일 본 길이)
├── base_t_pose.fbx    T-pose FBX (retarget source rig 용)
└── meta.json          intrinsics, depth_scale, fps, YOLO 모델 정보, joint 이름
```

### meta.json 예시
```json
{
  "frames": 434,
  "fps": 32.11,
  "depth_scale": 0.0010000000474974513,
  "yolo_model": "C:\\...\\yolov8m-pose.pt",
  "yolo_model_size": "MEDIUM",
  "yolo_model_sha1": "…",
  "intrinsics": { "fx": …, "fy": …, "cx": …, "cy": …, "width": 1280, "height": 720, "coeffs": [...] },
  "joint_names": ["Hips","Spine","Neck","Head", "…", "RightEye"]
}
```

---

## 5. 폴더 구조

```
MotionCapture/
├── main.py                          # 오케스트레이터 + UI 루프
├── requirements.txt
├── MotionCapture.spec               # PyInstaller spec
├── CLAUDE.md / README.md
├── src/
│   ├── capture/realsense_stream.py
│   ├── pose/yolo_pose.py
│   ├── geometry/
│   │   ├── filters.py               # OneEuro + Kalman CV3D + median_depth_5x5
│   │   ├── deproject.py
│   │   └── skeleton.py              # COCO→22관절, 좌표변환, 본길이 정규화, T-pose 생성
│   └── exporter/
│       ├── bvh_writer.py            # 회전 기반 BVH
│       └── fbx_convert.py           # Blender CLI 탐색/호출
├── assets/bvh_to_fbx.py             # Blender bpy 변환 스크립트
└── output/                          # 결과 (gitignore 대상)
```

---

## 6. 예외 처리 / 운영 노트

- **Depth Hole**: 5×5 median이 0이면 직전 프레임 좌표 유지 + valid=False 표시. 후속 필터는 valid 마스크 존중.
- **사람 미검출 프레임**: detection이 None이면 평활/녹화 모두 스킵.
- **본 길이 변동**: BoneLengthReference로 강제 정규화. 첫 30프레임 측정 종료 시 콘솔에 알림.
- **타임스탬프 / FPS**: `time.time()` 기반 측정. recording 종료 시 평균 FPS를 BVH `Frame Time`에 기록.
- **Blender 미설치**: BVH는 저장, FBX 변환 스킵 (콘솔 경고).
- **PyInstaller 부팅 이슈**: `setuptools._vendor.jaraco.text/Lorem ipsum.txt` 누락이 알려진 함정. `MotionCapture.spec`에 `collect_data_files("setuptools")`로 해결.
- **exe 더블클릭 종료 이슈**: `cv2.waitKey(1) & 0xFF`가 인터랙티브 콘솔 stdin의 상위 비트와 충돌해 자동 종료되는 문제 발견. `0 ≤ raw_key < 256` 게이트와 try/except + `_hold_console_if_double_clicked()` 추가로 해결.

---

## 7. 검증 절차

1. T-pose 5초 정지 → BVH를 Blender에서 임포트, 똑바로 서 있는지 (축 변환 검증)
2. 팔 들어올리기 / 스쿼트 → 본 길이가 프레임 간 일정한지 (정규화 검증)
3. 카메라에서 가까이/멀리 이동 → Hips translation의 Z축 변화 자연스러운지
4. Unity/Unreal Humanoid retarget 동작 검증 (회전 기반 BVH/FBX이므로 가능)
5. `base_t_pose.fbx`와 `motion.fbx`의 본 길이가 동일한지 (retarget 시 source/target 일치 확인)
6. 같은 동작을 OFF → MEDIUM → STRONG으로 녹화해 부드러움 차이 확인

---

## 8. exe 패키징 (PyInstaller)

```powershell
pip install pyinstaller
pyinstaller --noconfirm MotionCapture.spec
# 결과: dist/MotionCapture/MotionCapture.exe + dist/MotionCapture/_internal/ (≈ 6 GB)
```
배포 시 `dist/MotionCapture/` 폴더 전체를 복사. RealSense SDK 드라이버는 대상 PC에 별도 설치 필요.

---

## 9. 기술 부채 / 향후 개선

- YOLO 모델 사이즈 전환 시 본 길이 reference가 잠재적으로 깨질 수 있음 (현재는 녹화 중 차단으로 회피)
- 본 길이 정규화는 위치 기반만 — 분석적 IK 또는 `scipy.optimize` 기반 fitting은 미적용
- 멀티 카메라 동기화 없음 (단일 D455 가정)
- Unity Humanoid Avatar 자동 매핑에서 Pelvis/UpperChest/Toes/Fingers 슬롯이 비어 일부 수동 매핑 필요할 수 있음
