"""PyInstaller entry point (relative imports in fine_ocr.app need the package context)."""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()  # the packaged exe starts table-decoding worker processes
    # imported only after: a worker process ends inside freeze_support, before loading the web app and PDF libraries
    from fine_ocr.app import main

    main()
