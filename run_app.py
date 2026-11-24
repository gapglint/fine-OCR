"""PyInstaller entry point (relative imports in fine_ocr.app need the package context)."""

import multiprocessing

from fine_ocr.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()  # the packaged exe starts table-decoding worker processes
    main()
