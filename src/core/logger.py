"""
라벨링 툴 전용 커스텀 로거입니다.

로거 생성 시점의 한국 표준시(KST)를 기준으로 날짜별 폴더(yy_mm_dd)를 생성하고,
로그 심각도에 따라 다음 파일에 기록합니다.

    - smartLabel.log: INFO 이상의 모든 로그
    - crash.log: WARNING 이상의 경고 및 오류 로그

로그 파일의 용량이 설정된 최대 크기에 도달하면 자동으로 파일을 교체하며,
기존 로그는 지정된 개수만큼 백업합니다.

작성자: 장민규
"""
import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler
from datetime import datetime, timedelta, timezone

from config.config import LOGS


class Logger(logging.Logger):
    def __init__(self, name: str = "smartLabel"):
        """오늘 날짜의 로그 폴더를 만들고 일반 로그와 경고·오류 로그용 파일 핸들러를 등록합니다."""
        super().__init__(name, logging.INFO)
        self.propagate = False
        self.set_directory(LOGS)

    def set_directory(self, root: Path) -> None:
        """새 날짜 폴더의 로그 파일을 연 뒤 기존 핸들러를 교체합니다."""
        KST = timezone(timedelta(hours=9)) # 한국시간
        now = datetime.now(KST)
        log_dir = root / now.strftime("%y_%m_%d")
        log_dir.mkdir(parents=True, exist_ok=True)
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s")

        handler = RotatingFileHandler(
            log_dir / f"{self.name}.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(formatter)

        crash_handler = RotatingFileHandler(
            log_dir / "crash.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8", delay=True)
        crash_handler.setLevel(logging.WARNING)
        crash_handler.setFormatter(formatter)
        for old in self.handlers.copy():
            self.removeHandler(old)
            old.close()
        self.addHandler(handler)
        self.addHandler(crash_handler)
        self.log_dir = log_dir

logger = Logger()