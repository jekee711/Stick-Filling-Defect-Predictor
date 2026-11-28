"""충진 컨트롤러의 시리얼 출력을 CSV 파일로 자동 저장한다.

사용법:
    pip install pyserial
    python tools/serial_logger.py            # 포트 자동 선택
    python tools/serial_logger.py COM5       # 포트 지정 (macOS/Linux 예: /dev/ttyUSB0)

종료: Ctrl + C. 종료하면 주입 횟수와 주입 간격 요약을 출력한다.
저장 파일: logs/run_날짜_시각.csv (전체 기록), logs/shots_날짜_시각.csv (주입 기록만)
주의: Arduino IDE의 시리얼 모니터가 열려 있으면 포트를 쓸 수 없으니 먼저 닫는다.
"""
import csv
import os
import sys
import time
from datetime import datetime

import serial
from serial.tools import list_ports

BAUD = 9600


def pick_port():
    ports = list(list_ports.comports())
    if not ports:
        sys.exit("연결된 시리얼 포트가 없습니다. USB 케이블을 확인하세요.")
    for p in ports:
        text = (p.description or "") + (p.manufacturer or "")
        if any(k in text for k in ("Arduino", "CH340", "USB-SERIAL", "USB Serial")):
            return p.device
    return ports[0].device


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else pick_port()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("logs", exist_ok=True)
    run_path = os.path.join("logs", f"run_{stamp}.csv")
    shot_path = os.path.join("logs", f"shots_{stamp}.csv")
    shots = []

    print(f"포트 {port}, {BAUD} baud 로 기록을 시작합니다. 종료: Ctrl + C")
    with serial.Serial(port, BAUD, timeout=1) as ser, \
            open(run_path, "w", newline="", encoding="utf-8-sig") as frun, \
            open(shot_path, "w", newline="", encoding="utf-8-sig") as fshot:
        wrun = csv.writer(frun)
        wshot = csv.writer(fshot)
        wrun.writerow(["pc_time", "line"])
        wshot.writerow(["pc_time", "type", "no", "device_time_s"])
        try:
            while True:
                raw = ser.readline().decode("utf-8", errors="replace").strip()
                if not raw:
                    continue
                now = datetime.now().strftime("%H:%M:%S")
                wrun.writerow([now, raw])
                frun.flush()
                if raw.startswith("#SHOT"):
                    parts = raw.split(",")
                    if len(parts) >= 4:
                        wshot.writerow([now, parts[1], parts[2], parts[3]])
                        fshot.flush()
                        try:
                            shots.append(float(parts[3]))
                        except ValueError:
                            pass
                    print(f"[{now}] 주입 {raw}")
                elif raw.startswith("#"):
                    print(f"[{now}] {raw}")
        except KeyboardInterrupt:
            pass

    print()
    print(f"전체 기록: {run_path}")
    print(f"주입 기록: {shot_path}")
    print(f"주입 횟수: {len(shots)}")
    if len(shots) >= 2:
        gaps = [b - a for a, b in zip(shots, shots[1:])]
        print(f"동작 시간: {shots[-1] - shots[0]:.1f} 초 (첫 주입부터 마지막 주입까지)")
        print(f"주입 간격: 평균 {sum(gaps) / len(gaps):.1f} 초, 최소 {min(gaps):.1f} 초, 최대 {max(gaps):.1f} 초")


if __name__ == "__main__":
    main()
