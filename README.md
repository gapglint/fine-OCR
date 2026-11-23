# fine_ocr

PDF · 이미지 속 표를 Excel / CSV 로 뽑는 Windows 프로그램. AI 없이 화면 폰트를 다시 그려 원본과 픽셀 단위로 대조하고, 대조에 실패한 셀은 반드시 "검수 필요" 로 표시함.

<img src="assets/icon.png" width="64" alt="fine_ocr 아이콘">

## 무엇이 다른가

- **틀린 셀이 조용히 통과하지 않음** - 셀마다 인식 결과를 같은 폰트로 다시 렌더링해 원본 픽셀과 비교. 일치하지 않으면 주황색 표시 + 원본 3배 확대 + 차이 히트맵 제공
- **완전 오프라인** - 파일이 PC 밖으로 나가지 않음. 클라우드 · AI 모델 없음
- **폰트 자동 감지** - 설치된 폰트(맑은 고딕, 굴림, Arial, Calibri, Segoe UI 등) 중 맞는 폰트와 크기를 자동으로 찾음. 한글 11,172자 지원
- **텍스트 PDF 는 바로 추출** - 글자 정보가 있는 PDF 는 `pdfplumber` 로 원본 텍스트를 그대로 가져옴

## 잘 되는 입력 · 안 되는 입력

| 잘 됨 | 안 됨 |
|---|---|
| 화면 캡처 이미지 · 캡처를 모은 PDF (ERP, 계측 SW, 웹 화면 등) | 스캔본 · 사진 · 기울어진 문서 |
| 텍스트가 들어 있는 일반 PDF 의 표 | 손글씨 |
| 테두리가 있는 표, 컬러 · 회색 셀 | 테두리 없는 표, 병합 셀 |

검수 필요 셀은 틀렸다는 뜻이 아니라 "픽셀로 증명하지 못했다" 는 뜻. 내부 검증 PDF 4쪽(730셀) 자동 모드 기준:

- 정답 726셀(99.45%), 틀린 4셀은 모두 검수 필요로 표시됨 - 무음 오류 0
- 검수 필요 표시 155셀(21%) - 사람이 확인해야 하는 셀이 아직 많은 편. 줄이는 작업 진행 중

## 설치 · 실행 (Windows 10/11)

1. [Releases](../../releases) 에서 `fine_ocr-<버전>-windows-x64.zip` 내려받기 (약 48MB)
2. 압축 풀고 `fine_ocr.exe` 실행
3. 처음 실행 시 "Windows의 PC 보호" 창이 뜨면 **추가 정보 → 실행** (코드 서명 인증서 없음)
4. PDF 나 이미지를 창에 끌어다 놓기 → **테이블 추출** → 주황 셀 확인 · 수정 (`F8` 다음 검수 셀) → **Excel (.xlsx)** / **CSV** 저장

- 필요 조건: Microsoft Edge WebView2 Runtime (Windows 11 기본 포함, Windows 10 은 없으면 [설치](https://developer.microsoft.com/microsoft-edge/webview2/))
- 한글 폰트 캐시 · 로그: `%LOCALAPPDATA%\fine_ocr`
- 올린 파일 사본: `%TEMP%\fine_ocr_web_*` 에 임시 저장, 프로그램을 닫으면 삭제됨 (강제 종료 시 남을 수 있음)

## 소스에서 실행

```powershell
pip install -r requirements.txt
python run_app.py                 # 데스크톱 창
python -m fine_ocr.web            # 브라우저용 로컬 서버 http://127.0.0.1:7860
python -m fine_ocr.cli extract "문서.pdf" --out output --prefix result
```

exe 빌드: `pip install pyinstaller` 후 `powershell -File tools\build_exe.ps1` → `dist\`

## 라이선스

MIT. 폰트는 포함하지 않으며, 실행하는 PC 에 설치된 폰트로 그때그때 렌더링함.
