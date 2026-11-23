"""PyInstaller entry point (relative imports in fine_ocr.app need the package context)."""

from fine_ocr.app import main

if __name__ == "__main__":
    main()
