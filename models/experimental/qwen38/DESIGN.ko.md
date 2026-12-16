# Qwen3.8-27B Gated DeltaNet 단일 층 설계

**담당 조정원 · 2026-12-16 기준 · vAi Vulkan FP32 경로**

## 1. 목표와 구현 범위

프롬프트를 한 번에 처리하거나 여러 번 나눠 처리해도 같은 출력과 최종 상태를 얻고, 이어지는 첫 생성 토큰까지 문맥을 유지하는 것이 목표다. 이를 위해 각 층은 최근 입력 세 개와 그 이전 문맥을 요약한 상태 행렬을 보관한다. 디코더는 모든 층에 같은 시작 위치를 전달한다.

| 단계 | 산출물 | 검증 범위 |
|---|---|---|
| 1. 참조값 준비 | [독립 PyTorch 구현](tools/gated_deltanet_reference.py) | 고정 시드 입력, 가중치, 중간 출력, 최종 상태 |
| 2. Causal Conv | [CausalConv](nodes/causal-conv.h) | 왼쪽 패딩, 커널 순서, 입력 이력과 분할 경계 |
| 3. 게이트와 상태 갱신 | [DeltaRule](nodes/delta-rule.h) | 헤드 매핑, 감쇠, 보정, 상태와 출력 |
| 4. 단일 층 조립 | [GatedDeltaNetBlock](groups/gated-deltanet.h) | 전체 블록과 테스트 그래프의 정규화·잔차 연결 |
| 5. Chunk prefill | 설계 후속 과제 | 정확도, 첫 decode, 실행 시간과 메모리 비교 예정 |

**검증 경계**는 고정 시드의 임의 가중치를 사용한 단일 층이다. 27B 규격 테스트에서는 실제 층과 같은 차원을 사용했다. 팀의 원본 체크포인트, 하이브리드 디코더, 혼합 정밀도, 전체 모델 생성 품질은 아직 검증하지 않았다.

## 2. 디코더와 블록의 경계

디코더는 잔차 입력 `h`를 보관하고 정규화한 `in0`을 블록에 전달한다. 블록은 `out_proj`까지 계산해 `out0`을 반환한다. 두 텐서의 형상은 모두 `[T,H]`다. 디코더가 마지막에 `h + out0`을 FP32로 계산하므로 블록 안에서 잔차를 더하면 안 된다.

```mermaid
flowchart TD
    H["잔차 입력 h"] --> P["디코더의 사전 RMSNorm"]
    P --> X["in0"]
    X --> Q["QKV 투영"]
    Q --> C["채널별 causal conv + SiLU"]
    X --> A["A, B 투영"]
    A --> G["beta, g 계산"]
    C --> R["Q/K 정규화와 recurrent rule"]
    G --> R
    R --> N["V 헤드별 RMSNorm"]
    X --> Z["Z 투영 + SiLU"]
    Z --> M["원소별 곱"]
    N --> M
    M --> O["출력 투영 → out0"]
    O --> S["디코더의 FP32 잔차 합산"]
    H --> S
```

한 번의 호출에서 처리하는 토큰 수를 T, 은닉 차원을 H, Q/K 헤드 수를 K, V 헤드 수를 V, 헤드 차원을 D로 쓴다. QKV 폭은 `C = (2K + V) × D`, 출력 투영 전 폭은 `W = V × D`다.

| 구성 | H | K | V | D | C | W |
|---|---:|---:|---:|---:|---:|---:|
| 소형 단위 테스트 | 16 | 2 | 6 | 4 | 40 | 24 |
| 팀 축소 프리셋 | 1,024 | 16 | 48 | 128 | 10,240 | 6,144 |
| 27B 단일 층 | 5,120 | 16 | 48 | 128 | 10,240 | 6,144 |

### 가중치 로더 연결

첫 GPU 업로드 전에 `block.setWeight(name, tensor)`로 아래 9개 슬롯을 채우고 `block.validateWeights()`로 누락을 확인한다. 아래 이름은 블록 내부의 상대 경로다. 체크포인트 전체 경로와 dtype 변환은 팀 로더 연결 시 확정한다.

| 슬롯 | FP32 형상 | 로딩 규칙 |
|---|---|---|
| `in_proj_qkv` | [C,H] | 출력 행은 Q, K, V 순서 |
| `in_proj_z` | [W,H] | 출력 게이트에 SiLU 적용 |
| `in_proj_a` | [V,H] | 감쇠 게이트 입력 |
| `in_proj_b` | [V,H] | 갱신 게이트 입력 |
| `conv1d` | [C,1,4] 또는 [C,4] | [C,4]로 보고 가장 오래된 입력부터 적용 |
| `A_log` | [V] | 헤드별 로그 계수 |
| `dt_bias` | [V] | softplus 적용 전에 더함 |
| `norm` | [D] | 체크포인트 값을 그대로 사용하며 1을 더하지 않음 |
| `out_proj` | [H,W] | 은닉 차원 복원 |

[Python 검증 그래프](../../../python/bindings/models/qwen38/gated-deltanet.cpp)의 `decoder_residual=True` 옵션은 디코더 경계를 시험한다. 이때 추가하는 `input_norm`은 디코더의 사전 정규화에 쓸 실제 배율이다. 블록의 `norm`과 구분해야 한다.

## 3. 계산 순서와 Vulkan 실행 방식

### 3.1 최근 세 입력을 보관하는 합성곱

[causal-conv.comp](shaders/causal-conv.comp)는 채널마다 독립적으로 다음 식을 계산한다. x는 QKV 투영 직후의 값이다.

```text
u[t,c] = SiLU(Σᵢ w[c,i] × x[t−3+i,c])      i = 0, 1, 2, 3
```

새 요청에서 음수 위치는 0으로 채운다. 이어지는 호출에서는 저장된 입력을 사용한다. 예를 들어 첫 호출에 두 토큰을 넣으면 이력은 [0, x₀, x₁]이고 다음 토큰의 계산에는 [0, x₀, x₁, x₂]가 쓰인다. 이력에는 활성화 전의 원래 투영값을 저장한다.

워크그룹은 채널 64개와 토큰 16개를 담당한다. 첫 번째 토큰 타일만 이전 상태를 읽고 전체 입력의 마지막 세 행을 저장한다. 나머지 타일은 필요한 앞 세 행을 현재 입력 버퍼에서 직접 가져온다. 이 방식은 타일 실행 순서와 무관하게 이전 이력을 보존한다.

### 3.2 게이트와 헤드 매핑

[delta-gates.comp](shaders/delta-gates.comp)는 토큰과 V 헤드별로 두 게이트를 계산하고 Q/K 헤드별 정규화 계수를 저장한다. a와 b는 각각 A와 B 투영 결과다.

```text
β = sigmoid(b)
g = −exp(A_log) × softplus(a + dt_bias)
q = Q / sqrt(sum(Q²) + ε) / sqrt(D)
k = K_input / sqrt(sum(K_input²) + ε)
```

여기서 Q와 K_input은 합성곱과 SiLU를 통과한 헤드 벡터다. ε는 현재 1e−6이다. V 헤드 h가 사용할 Q/K 헤드는 `floor(h / (V/K))`로 결정한다. 27B에서는 V 헤드 0·1·2가 Q/K 헤드 0을 공유하고, 3·4·5가 헤드 1을 공유한다. 별도 복제 버퍼가 필요 없다.

### 3.3 상태 갱신과 출력

[delta-rule.comp](shaders/delta-rule.comp)는 V 헤드마다 상태 S를 유지한다. 행은 키 차원, 열은 값 차원이다. q, k, v를 열벡터로 놓으면 한 토큰의 계산은 다음과 같다.

```text
S_decay = exp(g) × S_previous
pred    = S_decayᵀ × k
delta   = β × (v − pred)
S_next  = S_decay + k × deltaᵀ
r       = S_nextᵀ × q
```

먼저 기존 상태를 감쇠시키고, 현재 키로 예측한 값과 실제 값의 차이를 보정한다. 질의는 갱신된 상태를 읽는다. GPU 스레드 하나가 한 헤드의 상태 행렬 한 열을 전담한다. 열끼리는 병렬로 실행하고 각 열 안에서는 토큰 순서를 지킨다. 각 셰이더의 쓰기 결과는 compute 배리어를 거쳐 다음 연산이 읽는다.

### 3.4 Gated RMSNorm과 출력 투영

r을 [T,V,D]로 보고 마지막 D축에서만 RMSNorm을 계산한다. 모든 헤드가 [D] 크기의 `norm`을 공유한다. 결과를 [T,W]로 펼쳐 Z 게이트와 곱한다.

```text
normalized = r × rsqrt(mean(r², axis=D) + 1e−6) × norm
gated      = flatten_heads(normalized) ⊙ SiLU(in0 × in_proj_zᵀ)
out0       = gated × out_projᵀ
```

기존 Linear의 활성화 옵션으로 Z 투영과 SiLU를 함께 실행한다. 이어서 Mul로 두 결과를 곱하므로 GatedMul용 결합 버퍼를 만들 필요가 없다.

## 4. 상태 소유권과 요청 수명

| 층별 상태 | 형상 | 27B 규격 FP32 크기 |
|---|---|---:|
| `convState` | [3,C] | 120 KiB |
| `ruleState` | [V,D,D] | 3 MiB |

두 상태의 합은 층당 3.117 MiB로 입력 길이에 따라 증가하지 않는다. 이 계산은 가중치, 작업 버퍼, 디버깅용 상태 복사본을 제외한 값이다.

디코더는 모든 층에 같은 uint32 버퍼를 `setKvCacheCounter()`로 연결한다. 이전 GPU 작업을 `sync()`로 기다린 뒤 이번 호출 **시작 전까지 처리한 토큰 수**를 기록한다. 모든 층이 처리한 뒤 모델 위치를 한 번만 증가시킨다.

| 호출 | 입력 길이 T | 전달할 위치 | 완료 후 위치 |
|---|---:|---:|---:|
| 첫 prefill | 2 | 0 | 2 |
| 이어지는 prefill | 3 | 2 | 5 |
| 첫 decode | 1 | 5 | 6 |
| reset 후 새 요청 | 2 | 0 | 2 |

위치 0은 두 상태를 모두 0으로 간주하라는 신호다. 매번 버퍼 전체를 지우지 않아도 된다. 양수는 기존 상태의 연속 사용을 뜻하며 임의 위치로 되감는 기능은 없다. Python 검증 그래프는 잘못된 양수 위치와 누적 4,096토큰 초과를 거부한다. 실제 디코더에서도 같은 조건을 보장해야 한다.

## 5. 정밀도 결정과 검증 결과

Radeon 8060S의 18토큰 소형 테스트에서 최대 절대 오차가 1.60e−3까지 증가했다. 8토큰을 넘으면 Linear가 선택하는 행렬 연산 경로에서 FP32 피연산자가 FP16으로 변환될 수 있었다. [Linear](../../../vai/nodes/linear.h)에 기본값이 꺼진 `preserveFp32` 옵션을 추가하고 블록의 다섯 투영에서 켰다. 같은 테스트의 오차는 4.77e−7로 줄었다. 디코더의 기본 출력이 FP16이면 생성자에서 `block.setFp32(dtypeKey())`도 호출해야 한다.

다음은 기존 `vai-rocm-test-v2` 컨테이너에서 측정한 블록 출력의 최대 절대 오차다. 비교 대상은 독립 PyTorch FP32 구현이다. 5토큰 prefill과 첫 decode 결과를 이어 붙여 전체 처리, 2+3 분할, 토큰별 반복과 비교했다.

| 구성 | 5토큰 + 첫 decode | 18토큰 prefill |
|---|---:|---:|
| 소형 | 3.58e−7 | 4.77e−7 |
| 팀 축소 | 2.26e−6 | 7.51e−6 |
| 27B 단일 층 규격 | 2.92e−6 | 8.82e−6 |

[블록 테스트](../../../python/tests/models/qwen38/test_block.py)는 출력과 recurrent 상태에 대해 원소별로 `|actual − expected| ≤ 1e−5 + 1e−4 × |expected|`를 적용한다. 이 허용치는 독립 참조와의 비교에 쓰는 잠정값이다. 원본 덤프를 받으면 epsilon, 캐스팅 순서, 허용치를 다시 확인한다.

### 재현 방법

Qwen3.8 바인딩과 셰이더를 최신 소스로 빌드한 컨테이너에서 저장소 루트를 작업 폴더로 사용한다. 아래 명령은 27B 폭을 포함한 블록 테스트만 실행한다. 기존 전체 회귀 결과 175건에는 별도 C++ Conv 실행기와 다른 모델 테스트도 포함된다.

```bash
cd /workspace/vAi
OMP_NUM_THREADS=2 QWEN38_FULL_WIDTH=1 python -m pytest -qs -p no:cacheprovider \
  python/tests/models/qwen38/test_block.py
```

불일치가 발생하면 같은 입력과 위치에서 [Conv 이력](tests/test_causal_conv.py), [β·g 및 recurrent 출력과 상태](../../../python/tests/models/qwen38/test_delta_rule.py), `gated_norm()`, `out0` 순으로 비교한다. 검증 그래프의 `rule_state()`와 `gated_norm()`은 다음 호출 전에 읽는다.

## 6. 통합과 다음 단계의 판단 기준

1. **최성식 담당 디코더·로더 연결** — 체크포인트 경로와 dtype을 맞추고, DeltaNet 3층과 attention 1층을 포함한 축소 모델에서 층별 출력, 첫 decode, 두 번째 요청의 초기화를 확인한다.
2. **원본 교차 검증** — 팀이 고정한 원본 torch 경로와 동일한 입력·가중치로 비교한다. 층별 hidden state만으로 내부 오차를 좁히기 어려우면 게이트, 상태, 출력 투영 전 값도 함께 덤프한다.
3. **Chunk prefill 채택 판단** — 마지막 청크가 짧은 경우와 이전 상태가 있는 분할 입력에서 출력, 최종 상태, 첫 decode를 원본과 현재 recurrent 경로 양쪽에 대조한다. 8060S에서 4,096토큰 한도까지 시간과 메모리를 측정한다. 정확도나 연속성이 확보되지 않으면 현재 recurrent 경로를 유지한다.
