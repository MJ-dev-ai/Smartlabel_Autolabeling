import sys

from app.app import App


def main() -> int:
    app = App(sys.argv, sample="--sample" in sys.argv)
    app.window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
