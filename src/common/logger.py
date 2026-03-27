from __future__ import annotations
import datetime

#hàm log đơn giản để ghi lại các thông điệp với dấu thời gian
def log(message: str) -> None:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")