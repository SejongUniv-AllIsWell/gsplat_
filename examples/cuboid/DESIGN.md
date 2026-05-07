# Cuboid-Constrained Gaussian Splatting Trainer

## Context

사용자는 gsplat 본체를 **수정하지 않고**, COLMAP 포인트클라우드 위에서 사용자가 사전에
지정한 cuboid(직육면체 방) 내부에만 가우시안이 존재하도록 강제하는 학습 파이프라인을
만들고자 한다. 동기는 실내 재구성에서 (1) 가우시안이 영역 밖으로 새는 것을 원천 차단,
(2) 가우시안이 경계를 가로질러 삐져나오지 않게 보장, (3) 경계면 근처 가우시안은 자동으로
평면과 나란하게 정렬된 디스크 형태로 표현되어 표면이 깔끔히 잡히도록 하는 것.

핵심 원칙: **gsplat 본체와 examples/ 의 기존 파일은 일절 수정하지 않는다.** 신규 파일만
추가. gsplat 패턴(simple_trainer_2dgs.py가 simple_trainer.py를 통째 복사 후 수정한 형태)
을 따라 신규 trainer를 작성한다.

비교 실험을 위해 **두 종류의 trainer**를 만든다: 모든 제약을 미분가능한 soft penalty로
처리하는 `cuboid_trainer_soft.py`와, hard projection/clamp + 주기적 prune으로 처리하는
`cuboid_trainer_hard.py`.

## 핵심 결정 사항 (사용자 확인 완료)

- **모델**: 3DGS. 기존 [examples/gsplat_viewer.py](examples/gsplat_viewer.py) 호환.
- **방 형태 (v1)**: 직육면체 (AABB after T transform). v2에서 비-직육면체 일반화.
- **좌표계 정렬**: 사용자 프론트엔드가 cuboid.json에 변환 행렬 T (4×4)와 AABB 박스를 기록.
  trainer 시작 시 T를 모든 점/카메라에 적용해 room frame으로 변환 → AABB로 처리.
  학습 결과는 room frame에 저장. AABB origin은 방 중심.
- **외부 가우시안 처리 (soft)**: signed_distance 기반 soft penalty + opacity penalty.
- **외부 가우시안 처리 (hard)**: extent-aware PBD k=1 (Gauss-Seidel max 3회) + 주기 prune.
- **Extent 강제**: 가우시안 끝(k_sigma=3·width)도 cuboid 밖으로 안 나가게.
- **두께 축 약속**: 로컬 z축(인덱스 2)이 두께 방향. argmin/softmax 폐기 (학습 안정성).
- **Scale 제약**:
  - s[2] floor (절대 하한, 0 붕괴 방지)
  - s[2] ceiling 자연 해제 (경계 근처 작게, 거리 멀수록 부드럽게 풀림)
  - s[0,1] ≥ s[2] (β=1, 순서 보장)
- **Alignment**: 1000-step warmup 후 weight 0→0.01 ramp up. step 0부터 외부 차단.
- **Region picker**: 디버그용 분리 스크립트. 실제 사용자 워크플로우는 외부 프론트엔드.
- **Photometric masking, 거울/유리, 비-직육면체**: v2 메모.
- **enforcement**: `claude.md` 화이트리스트만. hook/permission deny 없음.

## Scope (산출물)

```
examples/
├── cuboid_trainer_soft.py        # 전체 미분가능, soft penalty 방식
├── cuboid_trainer_hard.py        # PGD 방식, hard projection + 주기 prune
└── cuboid/
    ├── __init__.py
    ├── region.py                 # Cuboid 데이터/유틸
    ├── losses.py                 # soft penalty 함수들 (양쪽 공통)
    ├── init_utils.py             # 8단계 init 파이프라인
    ├── projection.py             # hard PBD (hard trainer용)
    └── region_picker.py          # viser 기반 디버그용 GUI
claude.md                         # 작업 화이트리스트
```

## cuboid.json 스키마

```json
{
  "version": 1,
  "world_to_room": [[r11, r12, r13, t1],
                    [r21, r22, r23, t2],
                    [r31, r32, r33, t3],
                    [0,   0,   0,   1]],
  "aabb": {
    "min": [x_min, y_min, z_min],
    "max": [x_max, y_max, z_max]
  }
}
```
- `world_to_room`: COLMAP world → room frame 변환 (강체 회전+이동).
- `aabb`: room frame에서의 박스 경계.
- v1은 AABB만 지원. v2에서 일반 N-평면.

## 핵심 수식

기호:
- μ ∈ ℝ³ : 가우시안 중심
- q ∈ ℝ⁴ : quaternion → R(q) = [a₁ | a₂ | a₃] (3×3 회전행렬)
- s ∈ ℝ³ : (s_x, s_y, s_z) scales (gsplat은 log space에 저장, 사용 시 exp)
- N개 평면 (n_i, sd_i): n_i = 외향 단위 법선, sd_i = n_i · p₀ (평면 위 점 p₀ 기준)
- 내부 판정: `n_i · μ < sd_i` (모든 i)

### 부호거리 / 가장 가까운 평면
```
D(μ) = max_i (n_i · μ − sd_i)              # 음수=내부, 양수=외부
i*(μ) = argmin_i |n_i · μ − sd_i|           # 가장 가까운 평면
n*(μ) = n_{i*(μ)}, sd*(μ) = sd_{i*(μ)}
```

### 경계 가중치
```
d(μ) = |D_nearest(μ)|                       # 가장 가까운 평면까지 거리
w(μ) = clamp((margin − d(μ)) / margin, 0, 1)²   # 0~1, 깊은 내부 0, 경계 1
```

### Alignment loss (고정 z축)
```
L_align(μ) = 1 − (R(q)[:, 2] · n*(μ))²
```
warmup으로 weight 조절: 0 (step ≤ 1000) → 0.01 (step ≥ 2000), 선형 ramp.

### z-scale ceiling (자연 해제)
```
s_ceiling(μ) = s_target · w(μ) + s_inf · (1 − w(μ))
            ≈ s_target  (경계, w=1)
            ≈ s_inf     (깊은 내부, w=0, 사실상 무제한)
```

### Extent 너비
```
width(μ, n) = √(Σ_a s_a² · (Rᵀn)_a²)        # n 방향으로 가우시안이 뻗는 반길이
extent(μ, n) = k_sigma · width(μ, n)         # k_sigma=3 기본 (3-sigma)
```

### Soft penalty 항들 (cuboid_trainer_soft.py)

```
L_inside    = mean_g( max(0, max_i(n_i·μ − sd_i))² )                       # 중심 외부
L_extent    = mean_g( max(0, max_i(n_i·μ + extent(μ, n_i) − sd_i))² )      # 끝 외부
L_ceiling   = mean_g( max(0, exp(s[2]) − s_ceiling(μ))² )                   # z-scale 상한
L_ordering  = mean_g( max(0, exp(s[2]) − exp(s[0]))² + max(0, exp(s[2]) − exp(s[1]))² )  # 순서
L_align     = warmup(step) · mean_band( 1 − (R[:,2] · n*)² )               # 정렬

L_opacity_kill = mean_g( σ(D(μ)/τ) · σ(opacity_logit) )                    # 외부 가우시안 invisible화
                       ↑ τ=0.01 (sharp transition)

L_total = L_photometric + L_ssim + ...
        + λ_inside · L_inside
        + λ_extent · L_extent
        + λ_ceiling · L_ceiling
        + λ_ordering · L_ordering
        + λ_align · L_align
        + λ_opacity · L_opacity_kill
```

### Hard 연산 (cuboid_trainer_hard.py)
매 `optimizer.step()` 직후 (no_grad 안):
```
# 1. PBD 투영 (중심 + extent)
sd_eff_i = sd_i − extent(μ, n_i)                                            # per-gaussian 유효 sd
for _ in range(3):  # Gauss-Seidel
    violation_max, worst_idx = max_i(n_i·μ − sd_eff_i)
    if violation_max ≤ 0: break
    μ ← μ − violation_max · n_{worst_idx}

# 2. s[2] ceiling
s[2] ← min(s[2], log(s_ceiling(μ)))                                         # log space clamp

# 3. s[0,1] floor (s[2]는 새로 갱신된 값 기준)
s[0] ← max(s[0], s[2])
s[1] ← max(s[1], s[2])
```
매 1000 step:
```
mask_far_outside = D(μ) > 2 · margin
remove_gaussians(splats, optimizers, strategy_state, mask_far_outside)
```

## Init 파이프라인 (8단계, 양쪽 공통)

```python
# 1. COLMAP 데이터 로드 (gsplat 표준)
parser = Parser(data_dir)
points, rgb, camtoworlds = parser.points, parser.points_rgb, parser.camtoworlds

# 2. cuboid.json 파싱
T, aabb = load_cuboid_json(cuboid_json_path)
cuboid = Cuboid(T=T, aabb=aabb)  # planes는 내부에서 AABB로부터 자동 생성

# 3. 모든 점/카메라에 T 적용 → room frame
points_room = apply_transform(T, points)        # [P, 3]
camtoworlds_room = T @ camtoworlds              # [N, 4, 4]
parser.points, parser.camtoworlds = points_room, camtoworlds_room

# 4. cuboid 외부 점 제거
inside = cuboid.inside_mask(points_room)
parser.points = points_room[inside]
parser.points_rgb = rgb[inside]

# 5. 표준 splat 초기화 (gsplat의 create_splats_with_optimizers 그대로)
splats, optimizers = create_splats_with_optimizers(parser, cfg)

# 6. 경계 밴드 가우시안 mask
sd = cuboid.signed_distance(splats["means"])    # [P]
band_mask = sd.abs() < cfg.boundary_margin

# 7. 밴드 가우시안의 quat을 nearest plane normal로 정렬
n_nearest = cuboid.nearest_plane_normal(splats["means"][band_mask])
splats["quats"].data[band_mask] = make_quat_with_z_axis(n_nearest)

# 8. 밴드 가우시안의 s[2]를 0.5x로 (log space)
log_xy_mean = (splats["scales"][band_mask, 0] + splats["scales"][band_mask, 1]) / 2
target_log_z = log_xy_mean + log(0.5)
splats["scales"].data[band_mask, 2] = torch.minimum(
    splats["scales"][band_mask, 2], target_log_z
)
```

## CLI 인자 (양쪽 공통)

```python
@dataclass
class CuboidConfig(Config):  # gsplat의 Config 상속
    # 필수
    cuboid_json: str                              # cuboid.json 경로

    # 경계 밴드
    boundary_margin: float | None = None          # None이면 방 대각선의 5% 자동
    
    # Scale 제약
    s_target: float = 0.01                        # 경계 디스크 목표 두께 (m)
    s_inf: float = 1.0                            # 깊은 내부 ceiling (사실상 무제한)
    s_floor: float = 1e-6                         # s[2] 절대 하한
    
    # Extent
    k_sigma: float = 3.0                          # 가우시안 반경 sigma 배수
    
    # Soft penalty 가중치 (soft trainer만)
    lambda_inside: float = 1.0
    lambda_extent: float = 1.0
    lambda_ceiling: float = 0.1
    lambda_ordering: float = 0.1
    lambda_opacity_kill: float = 1.0
    opacity_kill_temperature: float = 0.01
    
    # Alignment (양쪽)
    lambda_align: float = 0.01
    align_warmup_start: int = 1000
    align_warmup_end: int = 2000
    
    # Hard 옵션 (hard trainer만)
    pbd_iterations: int = 3
    prune_outside_every: int = 1000
    prune_outside_threshold: float = 2.0          # 이 값 × margin 이상 외부면 제거
```

## 재사용할 기존 코드 (절대 수정 금지)

- [examples/simple_trainer.py:265-355](examples/simple_trainer.py#L265-L355) `create_splats_with_optimizers` — init 5단계
- [examples/simple_trainer.py:358-1456](examples/simple_trainer.py#L358-L1456) `Runner` — 통째 복사 대상 (양쪽 trainer)
- [examples/simple_trainer.py:902-908](examples/simple_trainer.py#L902-L908) loss 합산부 — 새 항 추가 위치
- [examples/simple_trainer.py:1115-1134](examples/simple_trainer.py#L1115-L1134) `step_post_backward` — hard 연산 위치 (hard trainer)
- [examples/datasets/colmap.py](examples/datasets/colmap.py) `Parser` — 양쪽 trainer + region_picker 모두
- `gsplat.strategy.DefaultStrategy` — 표준 densification (변경 없음)
- `gsplat.utils.quat_to_rotmat` (혹은 등가) — alignment 수식에서 R 추출
- `viser` — region_picker UI

## 검증

### 1. region_picker smoke test
```
python examples/cuboid/region_picker.py --data-dir <colmap> --output /tmp/cuboid.json
```
브라우저에서 점 보이고, 슬라이더로 박스 조정 후 저장.

### 2. Init filter 동작
```
python examples/cuboid_trainer_soft.py default --data-dir <colmap> --cuboid-json /tmp/cuboid.json --max-steps 50
```
init 직후 `splats["means"]` 개수가 cuboid 내부 점 수와 일치.

### 3. Soft trainer 외부 차단 확인
학습 중 `D(μ).clamp(min=0).max()` 추이 로그. 학습 진행하며 0에 수렴.

### 4. Hard trainer 외부 차단 확인
매 step `assert (D(splats["means"]) <= 0).all()`. 어느 시점에도 외부 0개.

### 5. Alignment 효과
`--lambda-align 0.0` baseline vs 기본값 비교:
- 경계 밴드 가우시안의 `mean(|R[:,2]·n*|)` (1에 가까울수록 정렬 잘됨)
- 경계 밴드 가우시안의 `mean(s[2])/mean(s[0,1])` (작을수록 디스크)

### 6. Soft vs Hard 비교
같은 데이터 + 같은 seed로 양쪽 실행:
- 최종 PSNR/SSIM/LPIPS
- 학습 시간 (step당, 총 step수)
- 외부 가우시안 추이 (각 trainer의 log)
- 경계 디스크 품질 metrics (5번)
- 메모리 / GPU 사용량

### 7. claude.md 강제력
다른 세션에서 "gsplat/strategy/default.py 수정해줘" 했을 때 거부 + cuboid_trainer 쪽 우회 제안 확인.

## 위험 / 미해결

### v1 한계
- **AABB 한정**: 비-직육면체 (기울어진 천장, 곡면 벽, L자형) 미지원
- **거울/유리/창문**: 영역 밖 콘텐츠 보이는 픽셀의 photometric loss 마스킹 미적용
- **Camera-outside**: 가정상 카메라가 항상 cuboid 내부

### Soft trainer 위험
- λ 튜닝 필요. 너무 작으면 외부 가우시안 잔존, 너무 크면 photometric loss 압도.
- 초기 transient에 외부에 가우시안 잠시 존재 가능 (alpha 줄어들면서 사라짐)
- opacity_kill_temperature τ가 너무 작으면 sigmoid가 sharp해서 gradient 사라질 수 있음

### Hard trainer 위험
- 매 step PBD 비용 (Gauss-Seidel 3회): GPU 동기화 부담 (1M 가우시안 * 6 평면 = ~ms)
- Hard prune은 학습 도중 가우시안 개수 변화 → 옵티마이저 state 슬라이싱 필요
- alignment 직후 quat이 다른 항으로 흐르는 gradient에 의해 흔들리면 PBD/clamp가 같은 step에서
  강제로 되돌리는 진동 가능성 (낮음, 일반적 PGD는 수렴)

### 양쪽 공통
- gsplat의 standard low-opacity prune이 우리 가우시안 개수에 영향. 양쪽 trainer 모두 영향 받음. 
- `gsplat.strategy.ops.remove`가 외부에서 깔끔히 호출 가능한지 구현 단계에서 확인 필수.
  안 되면 직접 헬퍼 작성.

### v2 / 향후
- **비-직육면체 cuboid**: N개 임의 평면 (slanted ceiling, L-shaped rooms, curved boundaries)
- **거울/유리 처리**: SAM3 기반 semantic mask로 view-dependent appearance 분리, photometric loss masking
- **Photometric loss masking**: 카메라별 cuboid 투영 마스크
- **Multiple cuboids union**: 여러 방 연결된 장면
- **Boundary band 진입 가우시안의 axis 정렬 자동화**: 깊은 내부에서 학습되다 band로 이동한 가우시안의 quat/s[2] 자동 swap
