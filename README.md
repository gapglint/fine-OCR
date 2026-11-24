# fine_ocr

PDF · 이미지 속 표를 Excel / CSV 로 뽑는 Windows 프로그램. AI 없이 화면 폰트를 다시 그려 원본과 픽셀 단위로 대조하고, 대조에 실패한 셀은 반드시 "검수 필요" 로 표시함.

<img src="assets/icon.png" width="64" alt="fine_ocr 아이콘">

## 무엇이 다른가

- **틀린 셀이 조용히 통과하지 않음** - 셀마다 인식 결과를 같은 폰트로 다시 그려 원본 픽셀과 비교. 일치하지 않으면 주황색 표시 + 원본 확대 + 차이 히트맵 제공
- **완전 오프라인** - 파일이 PC 밖으로 나가지 않음. 클라우드 · AI 모델 없음
- **문서에 맞춰 스스로 보정** - 처음 읽은 결과 중 모양이 증명된 글자로 그 문서의 실제 픽셀을 학습해 검수 셀을 줄임 (검증 기준은 낮추지 않음)
- **폰트 자동 감지** - 설치된 폰트 중 맞는 폰트 · 크기 · 굵기를 표마다 찾음. 한글 11,172자 지원
- **텍스트 PDF 는 바로 추출** - 글자 정보가 있는 PDF 는 원본 텍스트를 그대로 가져옴. 글자 대응표가 없는 PDF 의 깨진 글자 (`(cid:12)` 등) 는 검수로 표시

## 잘 되는 입력 · 안 되는 입력

| 입력 | 결과 |
|---|---|
| 글자 정보가 있는 PDF (데이터시트, 보고서, 통계 자료) | 텍스트 그대로 추출 |
| Windows 기본 방식 (GDI) 으로 그린 화면 캡처 - 계측 · 설비 SW, 오래된 업무 프로그램 | **가장 잘 됨** - 내부 시험 730셀 정답 730, 검수 21셀 (2.9%) |
| Excel · Chrome · Edge 등 최신 프로그램 화면 캡처 | 일부만 자동 확정 (시험에서 25~45%), 나머지는 검수 |
| 이 PC 에 없는 폰트로 된 화면 | 맞는 폰트 없음 → 전부 검수. 폰트 파일을 **폰트 폴더**에 넣으면 인식 |
| 스캔본 · 사진 · 기울어진 문서 · 손글씨 | 지원 안 함 (전부 검수) |
| 테두리 있는 표의 병합 셀 · 여러 단 머리글 | 원본 구조 그대로 복구 (Excel · Word) |
| 테두리 없는 표 | 지원 안 함 |

- 검수 필요 셀은 틀렸다는 뜻이 아니라 "픽셀로 증명하지 못했다" 는 뜻
- 모든 시험에서 틀린 값이 "검증 완료" 로 통과한 경우 0건 (내부 PDF 2,340셀, 공개 PDF 5종, 화면 캡처)
- 읽지 못한 셀은 Excel · CSV 에 빈칸이 아니라 `[?]` 로 저장됨
- 굵은 Arial 처럼 `I` (대문자 아이) 와 `l` (소문자 엘) 이 픽셀까지 같은 폰트에서는 둘 중 하나를 고를 근거가 없어 항상 검수로 표시

## 설치 (Windows 10/11, 64비트)

1. [Releases](../../releases) 에서 `fine_ocr-<버전>-setup.exe` 내려받아 실행 (약 37MB, 관리자 권한 불필요)
2. "Windows의 PC 보호" 창이 뜨면 **추가 정보 → 실행** - 코드 서명 인증서가 없어서 뜨는 경고
3. 시작 메뉴의 **fine_ocr** 실행

설치 없이 쓰려면 `fine_ocr-<버전>-windows-x64.zip` 을 풀고 `fine_ocr.exe` 실행.

- 필요 조건: Microsoft Edge WebView2 Runtime (Windows 11 기본 포함. Windows 10 에서 창이 안 뜨면 [설치](https://developer.microsoft.com/microsoft-edge/webview2/))
- 제거: 설정 → 앱 → fine_ocr 제거. 추가한 폰트 · 한글 캐시 (`%LOCALAPPDATA%\fine_ocr`) 는 남김

## 사용법

1. PDF 나 이미지를 창에 끌어다 놓고 **테이블 추출**
2. 주황색 셀 확인 · 수정 → **수정 & 검수완료** (`Enter`) 하면 다음 검수 셀로 이동. 픽셀이 똑같은 셀에는 함께 적용됨
3. **Excel (.xlsx)** / **Word (.docx)** / **CSV** 저장, 또는 **표 전체 복사** 후 Excel 에 `Ctrl+V`. Excel · Word 는 원본 표 구조 (여러 단 머리글 · 병합 셀) 를 그대로 복구, Excel 은 표마다 시트 하나

**Word 는 페이지 전체를 복구** - 표 바깥 글자 (제목 · 본문 · 각주) 와 그림까지 원래 순서대로 넣음

- 글자 정보가 있는 PDF: 원본 텍스트 그대로. 글자 크기 · 굵기 유지, 2단 편집은 왼쪽 단 → 오른쪽 단 순서, 줄바꿈된 문단은 한 문단으로
- 화면 캡처: 표 바깥 글자도 같은 방식으로 읽고 픽셀 대조. 증명 못 한 글자는 노란 바탕, 어떤 폰트로도 안 그려지는 부분 (로고 · 그래프 · 없는 폰트) 은 원본 그림 그대로
- 표 바깥 글자는 프로그램 화면에서 수정할 수 없음 - Word 에서 노란 부분만 확인
- 정확한 위치 · 글꼴 이름 · 여백까지는 복구하지 않음 (내용과 순서만), 3단 이상 편집은 줄 단위

맞는 폰트를 못 찾은 표는 주황 안내가 뜸 → **글자 샘플 저장** 으로 이미지를 받아 폰트 식별 사이트 (예: WhatTheFont) 에서 이름을 찾고, 폰트 파일 (.ttf/.otf/.ttc) 을 **폰트 폴더** 에 넣은 뒤 다시 추출. 폰트는 설치되지 않고 이 프로그램에서만 쓰임.

- 올린 파일 사본: `%TEMP%\fine_ocr_web_*` 에 임시 저장, 프로그램을 닫으면 삭제됨 (강제 종료 시 남을 수 있음)

## 소스에서 실행

```powershell
pip install -r requirements.txt
python run_app.py                 # 데스크톱 창
python -m fine_ocr.web            # 브라우저용 로컬 서버 http://127.0.0.1:7860
python -m fine_ocr.cli extract "문서.pdf" --out output --prefix result
```

빌드: `pip install pyinstaller` + [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`winget install JRSoftware.InnoSetup`) 후 `powershell -File tools\build_exe.ps1` → `dist\` 에 setup.exe 와 zip

테스트: `python tests\test_multifont_korean.py`, `test_multi_font_job.py`, `test_small_table_detect.py`, `test_vector_text_check.py`, `test_export_unread.py`, `test_structure.py`, `test_page_text.py`

## 라이선스

MIT. 폰트는 포함하지 않으며, 실행하는 PC 에 설치된 폰트 (또는 사용자가 폰트 폴더에 넣은 파일) 로 그때그때 그림.
