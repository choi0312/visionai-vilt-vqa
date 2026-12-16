# 13주차 과제물 — ViLT VQA 질문과 이미지 조건 실험

**시각질의응답 실습보고서**　[PDF 보기](reports/week13-vqa.pdf)　·　[Word 다운로드 (.docx)](https://raw.githubusercontent.com/choi0312/visionai-vilt-vqa/main/reports/week13-vqa.docx)

13주차 시각질의응답 실습으로, ViLT에 사진과 영어 질문을 함께 넣어 짧은 답을 예측했다. 같은 질문을 서로 다른 사진에 묻고, 사진을 회색으로 대체하거나 같은 사진의 질문을 바꿔 결과를 비교했다. 추가 학습과 가중치 업데이트는 없다.

**실제 Colab CLI T4 추론 결과**: 120개 질문의 soft VQA 점수는 원본 **82.58점**, 회색 **49.25점**이었다. 회색 대체 시 답이 70개 바뀌었다. 원본에서 시각 정보가 답변에 영향을 주지만 회색에서도 정답 점수가 남는 사례를 확인했다.

**평가 범위는 기능 진단이다.** ViLT 작성자 코드는 학습에 VQAv2 validation 대부분을 포함한다. 이 Hugging Face 체크포인트의 정확한 학습 이미지 명단은 문서화되지 않아 이번 표본과의 중복을 배제하지 못했다. 미지 데이터의 일반화 성능이나 공식 전체 벤치마크 결과로 해석하지 않는다. [작성자 데이터셋 코드](https://github.com/dandelin/ViLT/blob/master/vilt/datasets/vqav2_dataset.py), [validation 분할 코드](https://github.com/dandelin/ViLT/blob/master/vilt/utils/write_vqa.py)에 근거한 범위 제한이다.

## 모델과 실제 실행 환경

| 항목 | 기록 |
|---|---|
| 실행일 | 2026-11-28 |
| 실행 | Google Colab CLI 0.8.0, Tesla T4 GPU |
| Python / CUDA | 3.13.16 / 13.0 |
| PyTorch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| Transformers | 4.57.1 |
| 모델 | [dandelin/vilt-b32-finetuned-vqa](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa) |
| 고정 revision | `d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08` |
| 라이선스 | 모델 카드 Apache-2.0 |
| 실제 파라미터 수 | 117,588,537 |
| 출력 | 고정된 답 후보 3,129개 중 logit 최대 라벨 |
| 추론 설정 | float32, batch 1, seed 42, eval, gradients off, TF32 off, deterministic algorithms |

ViLT는 이미지의 32×32 패치와 질문 토큰을 하나의 Transformer에서 함께 처리한다. 이 체크포인트는 답 후보 분류기이며 긴 설명을 새로 생성하는 대화형 LLM으로 사용한 것이 아니다. 입력 프로세서는 종횡비를 유지하면서 짧은 변 384, 긴 변 약 640 한도와 32의 배수를 적용한다. 픽셀은 1/255로 재조정하고 평균·표준편차 각각 `[0.5, 0.5, 0.5]`로 정규화한다. 실제 설정은 [environment.json](results/environment.json), [model_config.json](results/model_config.json), [protocol.json](results/protocol.json)에 보존했다. 모델은 공개 상태에서 인증 토큰 없이 받았다.

Colab에서 결과를 회수한 뒤 작업 세션을 종료했고 서버의 활성 세션이 없음을 확인했다. 도표는 내려받은 예측 결과에서 로컬로 작성했다. 추론 환경과 별도로 도표 작성 환경은 [plot_environment.json](results/plot_environment.json)에 기록했다.

## 데이터 선택

[VQAv2 공식 배포](https://visualqa.org/download.html)의 validation 질문·주석·complementary pairs와 COCO val2014 메타데이터를 사용했다. 공식 상보 쌍은 같은 질문에 서로 다른 최빈 참조 답이 달린 두 사진이다.

1. 질문 ID 쌍을 정렬하고 중복을 제거한다. 질문 문장이 정확히 같고 사진은 다르며, 두 문항의 답 유형이 같고 사람 참조가 각각 10개인지 확인한다.
2. 최빈 참조가 다르고 두 사진 모두 COCO 라이선스 ID 4, CC BY 2.0인 경우만 남긴다. 후보는 yes/no 917쌍, number 418쌍, other 1,249쌍이다.
3. 각 유형의 정렬 목록을 하나의 `random.Random(42)`로 yes/no→number→other 순서로 섞는다. 이미 뽑은 사진이 다시 나오면 건너뛰며 유형별 20쌍을 고른다.

최종 표본은 **60쌍·120문항·서로 다른 사진 120장**이며, 유형별 40문항이다. 조건을 만족하는 후보 안의 층화·중복 배제 표본으로, 전체 validation 분포의 단순 무작위 표본은 아니다. 사진만 총 **18,756,348바이트, 약 18.8MB**를 내려받았다. 각 문항의 10명 답변과 원출처·개별 사진 라이선스·SHA-256은 [manifest](data/manifest.json)에 있다.

질문 변경 관찰에는 첫 선택 사진 COCO 9800의 원래 질문과 추가 질문 2개를 썼다. 추가 질문은 추론 전에 다른 답 유형을 우선해 질문 ID순으로 골랐고, 주 평가 120문항의 집계에서 제외했다. 따라서 실제 저장 예측은 **122문항 × 두 조건**이다. 사진은 추가로 받지 않았다.

VQA Consortium의 주석은 CC BY 4.0, 사진은 원저작자별 조건을 따른다. 그림에 사용한 네 사진의 제목·저작자·원사진과 변경 사항은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 명시했다. 원사진 전체와 원본 주석 전체는 저장소에 넣지 않았다.

## 비교 조건

- **Original**: 원본 RGB 사진과 원래 질문.
- **Gray**: 원본과 정확히 같은 크기의 RGB `(127,127,127)` 사진과 같은 질문.

두 조건의 질문 토큰·attention mask·token type·pixel mask가 같은지 122문항 모두 확인했다. ViLT는 시각 패치 위치를 선택할 때 난수를 사용하므로 매 forward 직전에 Python·NumPy·CPU 및 CUDA의 seed를 42로 재설정했다. 대응하는 원본/회색 실행에서 크기·mask·패치 선택 조건을 맞췄다. 체크포인트의 `max_image_length=-1`을 유지했다. 설정과 사례 선택 규칙을 테스트 답변으로 조정하지 않았다.

회색 대체는 이미지 내용에 대한 개입이다. 이미지 크기와 종횡비를 보존하고, 회색 입력이 학습 분포와 다를 수 있으므로 **별도로 학습한 언어 전용 모델과 동등한 기준선은 아니다**. 점수 차이 전체를 언어 편향의 크기로 단정할 수 없다.

## 실제 점수

| 같은 120문항의 soft VQA, 0–100 | 원본 | 회색 |
|---|---:|---:|
| 전체 | 82.583333 | 49.250000 |
| yes/no, 40문항 | 96.00 | 73.50 |
| number, 40문항 | 66.75 | 36.00 |
| other, 40문항 | 85.00 | 38.25 |

| 상보 쌍 60개의 지표 | 원본 | 회색 |
|---|---:|---:|
| 두 사진에서 서로 다른 답을 출력 | 49/60, 81.67% | 0/60, 0.00% |
| 두 문항 모두 soft VQA 만점 | 33/60, 55.00% | 4/60, 6.67% |

![이미지 조건과 질문 유형별 점수](figures/condition_comparison.png)

전체 차이는 **33.333333점**이다. 원본과 회색의 예측 답이 70/120개 달랐고, 원본 점수가 높은 문항은 52개, 회색이 높은 문항은 5개, 같은 문항은 63개였다. 답이 달라지는 것과 정답 점수가 높아지는 것은 별개다. 두 조건은 같은 문항의 반복이며 독립 질문 240개가 아니다. 쌍 내 관측도 서로 연결되므로 독립 표본 120개라는 가정으로 유의성을 주장하지 않는다.

### 평가식과 검산

[공식 VQA 평가](https://visualqa.org/evaluation.html)의 `VQAEval`을 사용했다. 사람 답변 10개에서 한 사람씩 제외한 나머지 9개 중 예측과 일치하는 수를 세고 `min(일치 수 / 3, 1)`을 10번 평균한다. 10명 중 일치 수가 0·1·2·3·4 이상이면 문항 점수는 0·0.3·0.6·0.9·1이다. 단순한 `min(10명 중 일치 수 / 3, 1)`과 다르다. 이 점수를 120문항에서 평균한 뒤 100배 했다.

구두점·숫자·관사 등의 처리는 원 공식 코드의 조건부 정규화를 그대로 보존했다. [공식 평가 파일](experiments/third_party/official_vqa_eval.py)은 Python 2의 print 두 곳만 Python 3 문법으로 바꾸고 원 저작권 및 소프트웨어 조건을 붙였다. 변경 전 원 파일 SHA-256은 `f08edfcad5be0112500993e245c706b6cb928eadebe203f89f838e5e0d04bec8`이다. [공식 원 코드](https://github.com/GT-Vision-Lab/VQA/blob/master/PythonEvaluationTools/vqaEvaluation/vqaEval.py)와 [VQA 라이선스](experiments/third_party/VQA-LICENSE.txt)를 함께 확인할 수 있다.

[verify_results.py](experiments/verify_results.py)는 저장한 정규화 참조에서 일치 수 `k`를 구해 독립식 `(k*min((k-1)/3,1)+(10-k)*min(k/3,1))/10`으로 재계산한다. `k=0`에서는 음수 항이 없도록 처리한다. 정규화 자체는 공식 규칙에 의존하며, 검산은 점수 산술과 집계에 대해 독립적이다. 전체 3,129차원 logits의 argmax·라벨·sigmoid, 유형별 점수, 쌍 지표와 파일 해시를 검증해 [verification.json](results/verification.json)에 통과 결과를 저장했다.

`sigmoid(logit)`은 독립 라벨 점수다. 합이 1인 softmax 분포나 보정된 정답 확률로 해석하지 않는다. 점수가 높은 답을 자동 정답으로 승인하는 임계값은 사용하지 않았다.

## 답변 사례

![같은 질문에 두 사진의 답변](figures/paired_examples.png)

구레나룻 유무 질문에서 원본의 답은 yes와 no로 갈렸고 두 문항은 만점이었다. 회색에서는 모두 yes였다. 오른쪽 사진의 최빈 참조는 no지만 yes도 사람 답변 10개 중 3개 있어 회색 yes는 90점을 받는다. 높은 자동 점수가 해당 이미지에 근거한 올바른 판단을 보장하지 않는 사례다.

![타이어 수 질문의 실패 사례](figures/counting_failure.png)

타이어 수 질문에 두 원본 사진 모두 2라고 답했다. 두 번째 사진의 최빈 참조는 1이며 예측 점수는 0이다. 두 조건 모두 같은 답이었다. 첫 그림은 원본 양쪽 만점/회색은 양쪽 만점이 아닌 첫 쌍, 두 번째는 원본 두 답이 같고 양쪽 만점이 아닌 첫 number 쌍을 **사후 설명용으로 선택**했다. 대표 무작위 사례가 아니며 전체 사례와 점수는 JSON에 있다.

![같은 사진에서 질문 변경](figures/question_variation.png)

추론 전에 정한 세 질문에서 원본의 답은 yes·nothing·army였다. 얼굴에 무엇을 하고 있는지를 물었을 때 nothing은 최빈 참조 sideburns와 불일치했고, 군종 army는 회색에서도 유지됐다. 질문 표현의 모호함, 사람 답변 분포, 질문에 포함된 사전 정보가 함께 영향을 줄 수 있다. 고정 후보 분류 결과만으로 질문에 맞는 이미지 근거를 충분히 사용했다고 단정하지 않는다.

## 재현 방법

[Colab GPU 노트북](https://colab.research.google.com/github/choi0312/visionai-vilt-vqa/blob/main/notebooks/colab_vqa.ipynb)은 같은 스크립트를 다시 실행하는 경로다. 이번 실제 실행은 Colab CLI와 Python 스크립트로 수행했으며, 노트북의 실행 셀 이력을 꾸미지 않았다. GPU 런타임을 선택하고 셀을 순서대로 실행한다.

```bash
git clone https://github.com/choi0312/visionai-vilt-vqa.git
cd visionai-vilt-vqa
python -m pip install -r requirements.txt
export VISIONAI_ROOT="$PWD"
python experiments/download_images.py
python experiments/vqa_inference.py
python experiments/evaluate_vqa.py
python experiments/verify_results.py
python experiments/analyze_and_plot.py
```

PyTorch/torchvision은 실행 장치에 맞게 설치되어 있어야 한다. 실제 추론 버전은 위 환경 표와 `environment.json`에 기록했다. Colab에서는 사전 설치된 PyTorch를 사용했다. `pytorch_model.bin` 로딩에 PyTorch 2.6 이상과 CUDA GPU가 필요하다. 이 스크립트는 CUDA 장치가 없으면 중단한다. 다른 GPU·PyTorch 버전에서는 수치가 달라질 수 있다. 모델 다운로드와 캐시에는 사진 외에 수백 MB 이상이 추가로 필요하다.

샘플 선택까지 다시 하려면 `download_images.py` 대신 `prepare_data.py`를 실행한다. 이는 원본 질문·주석·상보 쌍 ZIP과 COCO 메타데이터도 내려받는다. 빠른 재실행은 공개 manifest의 120장만 다운로드하고 해시를 확인한다. 재실행은 `results/`와 `figures/`를 덮어쓰므로 필요한 원래 결과는 먼저 복사한다.

실제 CLI 실행 순서는 세션 생성 → T4 확인·의존성 설치 → 120장과 스크립트 업로드 → 새 Python 프로세스에서 추론 → 결과 ZIP 다운로드·무결성 확인 → 세션 종료·서버 해제 확인이었다. 공개하지 않은 계정 정보나 입력 자료는 원격 실행이나 저장소에 포함하지 않았다.

워밍업 뒤 122문항의 입력 전송·forward·logits 회수 누적은 원본 3.0143초, 회색 2.5924초였다. 전처리·사진 읽기·설치·다운로드·모델 로딩·평가는 제외했다. 각 질문에서 원본→회색 순서로 한 번만 측정했으며 정밀한 속도 벤치마크가 아니다. PyTorch 최대 allocated 메모리는 529,857,536바이트로, 전체 GPU·VM 메모리 사용량이 아니다.

## 저장한 증거

- `data/manifest.json`: 선택 규칙, 원본 해시, 문항·사람 참조 10개, 사진 출처·라이선스·해시.
- `results/predictions.json`: 실제 원본/회색 답, top 5 후보, logit·sigmoid, 입력 크기.
- `results/logits.npz`: 122문항 × 3,129후보 × 두 조건의 원 logits와 질문 ID.
- `results/metrics.json`, `per_question_metrics.json`, `official_evaluation.json`, `normalized_evidence.json`: 전체·유형별·문항별·쌍별 점수와 검산 근거.
- `results/environment.json`, `protocol.json`, `model_config.json`, `processor/`: 실제 환경과 재현 설정.
- `results/selected_examples.json`, `figure_credits.json`, `plot_environment.json`, `figures/`: 그림의 선택 규칙·출처·작성 환경과 결과.
- `experiments/`: 데이터 준비, 추론, 공식 평가 연결, 독립 검산, 도표 코드.

제출 보고서, 학번, 개인 입력 파일과 인증 정보는 공개 대상에 포함하지 않는다.

## 적용 범위와 출처

반복되는 제품 사진 질의에 짧은 답 후보를 제시하고 상담사가 검토하는 방식에 적용할 수 있다. 실제 제품의 모델명·규격은 제품 DB로 보완하고 사진·질문·답을 함께 확인한다. 도입 판단에는 별도 업무 표본에서 객체·개수 오류, 수정률, 검토 시간과 재작업 비용을 측정해야 한다. 영어 자연 사진의 이번 결과만으로 한국어·제품별 전문 질의·의료 등의 품질을 주장하지 않는다.

- Kim et al., [ViLT 논문](https://arxiv.org/abs/2102.03334), [공식 코드](https://github.com/dandelin/ViLT).
- [ViLT 모델 카드](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa), [Transformers 4.57.1 문서](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/vilt).
- Goyal et al., [Making the V in VQA Matter](https://arxiv.org/abs/1612.00837), [VQAv2 다운로드](https://visualqa.org/download.html), [평가](https://visualqa.org/evaluation.html), [이용 조건](https://visualqa.org/terms.html).
- [COCO 이용 조건](https://cocodataset.org/#termsofuse), [사진 및 소프트웨어 고지](THIRD_PARTY_NOTICES.md).

코드·시각화 작성에 GPT 6.1 Sol 모델을 활용했다.
