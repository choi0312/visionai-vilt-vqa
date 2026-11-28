# 제삼자 자료 출처와 라이선스

## 사진과 질문 주석

VQA Consortium의 질문과 답변 주석은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이며 [VQA 이용 조건](https://visualqa.org/terms.html)을 따른다. COCO 사진의 저작권은 각각의 원저작자에게 있다. 이 실험은 COCO 메타데이터에 license ID 4, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)으로 기재된 사진만 사용했다. 120장의 원사진은 재배포하지 않고 원출처와 라이선스를 [manifest](data/manifest.json)에 기록했다.

아래 네 사진을 결과 그림에 사용했다. 저작자·제목은 Flickr의 공개 oEmbed 응답에서 확인했다. 크기를 조정하고 질문·답변·평가값을 주위에 배치했다. 색상 변경은 Gray 모델 입력을 만들 때만 사용했으며 원본 예시 사진의 내용을 지우거나 바꾸지 않았다. 저작자의 보증이나 승인을 의미하지 않는다.

| COCO ID | 제목 | 저작자 | 원사진 | 라이선스 |
|---|---|---|---|---|
| 9800 | 100419-N-0696M-193 | [Chairman of the Joint Chiefs of Staff](https://www.flickr.com/photos/thejointstaff/) | [Flickr](https://flic.kr/p/7UUarb) | CC BY 2.0 |
| 139094 | Profile of a fork truck | [Elsie esq.](https://www.flickr.com/photos/elsie/) | [Flickr](https://flic.kr/p/8Y6T6f) | CC BY 2.0 |
| 196853 | Groomsmen taking our new ties for a test drive (tied mine first try!) | [dpstyles™](https://www.flickr.com/photos/dpstyles/) | [Flickr](https://flic.kr/p/6gxaAo) | CC BY 2.0 |
| 514083 | (제목 미제공) | [gina pina](https://www.flickr.com/photos/ginapina/) | [Flickr](https://flic.kr/p/4BAgQF) | CC BY 2.0 |

사진과 참조 문장을 재사용할 때 원저작자·원출처·라이선스·변경 사항 표기를 유지해야 한다. 그림 속 Ref는 VQA의 최빈 참조이며 모든 사람의 합의나 단일한 시각적 사실을 보장하지 않는다.

## 모델과 화면

- [dandelin/vilt-b32-finetuned-vqa](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa): 모델 카드 Apache-2.0. 가중치는 재배포하지 않고 고정 revision으로 내려받는다. 재현용 설정과 토크나이저는 해당 모델에서 저장했다. [ViLT 공식 라이선스 전문](experiments/third_party/ViLT-LICENSE.txt)을 보존했다.
- `figures/model_card_excerpt.png`: Hugging Face의 실제 ViLT 모델 카드 화면에서 모델명·태스크·라이선스 헤더를 잘라 교육적 출처 확인에 사용한 발췌다. Hugging Face·모델 작성자의 이름과 UI 표시는 각 권리자에게 속한다.
- `figures/code_excerpt.png`: 실제 사용 API와 저장 결과의 편집 요약이다. 변수명·줄바꿈을 다듬었으며 콘솔 원본 화면으로 표시하지 않는다.

## 평가 코드

[official_vqa_eval.py](experiments/third_party/official_vqa_eval.py)는 [VQA 공식 파일](https://github.com/GT-Vision-Lab/VQA/blob/master/PythonEvaluationTools/vqaEvaluation/vqaEval.py)을 보존하고 두 Python 2 print문만 Python 3 문법으로 바꾼 것이다. 원 저작자 aagrawal 및 VQA Consortium 저작권과 [VQA 소프트웨어 조건 전문](experiments/third_party/VQA-LICENSE.txt)을 보존했다. 저장소 원본 코드의 MIT 라이선스를 이 파일에 적용하지 않는다.

그 밖의 Transformers, Hugging Face Hub, PyTorch, torchvision, NumPy, Pillow, Matplotlib 등은 각 패키지의 조건을 따른다. 의존성 버전은 requirements와 환경 JSON에 기록했다. 모델 가중치·외부 소프트웨어 바이너리·폰트 파일은 저장소에 포함하지 않는다.

루트 MIT 라이선스는 이 저장소의 원본 코드에 적용하며 제삼자 자료의 이용 조건을 대체하지 않는다.
