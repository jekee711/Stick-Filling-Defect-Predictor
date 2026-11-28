// 충진 컨트롤러 v5 (열전대 없음, LCD 없음)
// 작업자가 TM-902C로 온도 확인 + 호스 충만 후 푸시버튼(READY)
// -> FC-51이 용기 감지 2초 유지 -> 자동 1회 주입 -> 용기 제거 -> 다시 대기
//
// 배선: FC-51    VCC-5V, GND-GND, OUT-D2 (감지 시 LOW)
//       릴레이    S-D7, +-5V, --GND (접점 COM/NO -> 풋스위치 COM/NO 병렬)
//       푸시버튼  D9-GND
//       신호등    R-D10, Y-D11, G-D12, GND-GND
//
// LED: NOT_READY=빨강, READY=노랑, COUNTDOWN=초록, FILLED=노랑(FILLED_BLINK=true면 깜빡임)
//
// 시리얼 9600 "새 줄" (노트북 연결 시에만, 없어도 동작)
//   f   : 수동 1회 주입 (NOT_READY 에서만)
//   r   : READY 전환 (버튼과 동일)
//   sim : 모의 모드 켜기/끄기
//   d   : 모의 모드에서 용기 놓기/빼기
//   n   : 주입 횟수 초기화

// ---- 핀 ----
const int PIN_SENSOR = 2, PIN_RELAY = 7, PIN_READY = 9;
const int LED_RED = 10, LED_YELLOW = 11, LED_GREEN = 12;

// ---- 설정 ----
const bool RELAY_ACTIVE_LOW = false;      // CW-019 모듈(High 트리거) 기준. 반대로 동작하면 true
const unsigned long PULSE_MS = 300;       // 풋스위치 누르는 시간
const bool SENSOR_ACTIVE_LOW = true;      // FC-51: 감지 시 LOW
const unsigned long DETECT_MS = 2000;     // 용기 감지 후 주입까지 대기
const unsigned long CLEAR_MS = 500;       // 용기 제거 판정 시간
const unsigned long CANCEL_MS = 200;      // 카운트다운 중 이만큼 안 보이면 취소
const unsigned long CYCLE_MIN_MS = 5000;  // 충진기 1사이클 시간 이상으로 설정
const bool FILLED_BLINK = false;          // true: 주입 완료 시 노랑 깜빡임

enum State { S_NOT_READY, S_READY, S_COUNTDOWN, S_FILLED };
const char* stateName[] = { "NOT_READY", "READY", "COUNTDOWN", "FILLED" };
State state = S_NOT_READY;

bool simMode = false, simPresent = false;
unsigned long t0, lastPresent = 0, lastPrint = 0;
unsigned long cdStart = 0, lastShot = 0, relayOffAt = 0;
bool relayOn = false, waitMsgShown = false;
int count = 0;
bool btnPrev = HIGH;
unsigned long btnT = 0;
String buf;

void relayWrite(bool on) {
  digitalWrite(PIN_RELAY, (on ^ RELAY_ACTIVE_LOW) ? HIGH : LOW);
}

bool sensorPresent() {
  if (simMode) return simPresent;
  int v = digitalRead(PIN_SENSOR);
  return SENSOR_ACTIVE_LOW ? (v == LOW) : (v == HIGH);
}

void setLeds(bool r, bool y, bool g) {
  digitalWrite(LED_RED, r);
  digitalWrite(LED_YELLOW, y);
  digitalWrite(LED_GREEN, g);
}

void updateLeds(unsigned long now) {
  switch (state) {
    case S_NOT_READY: setLeds(true,  false, false); break;
    case S_READY:     setLeds(false, true,  false); break;
    case S_COUNTDOWN: setLeds(false, false, true);  break;
    case S_FILLED:
      if (FILLED_BLINK) setLeds(false, (now / 400) % 2, false);
      else              setLeds(false, true, false);
      break;
  }
}

void setState(State s) {
  state = s;
  waitMsgShown = false;
  Serial.print("# state: ");
  Serial.println(stateName[s]);
}

void fire(const char* type, int n) {
  if (relayOn) return;
  relayWrite(true);
  relayOn = true;
  relayOffAt = millis() + PULSE_MS;
  lastShot = millis();
  Serial.print("#SHOT,"); Serial.print(type); Serial.print(",");
  Serial.print(n); Serial.print(",");
  Serial.println((millis() - t0) / 1000.0, 1);
}

void toggleReady(bool present) {
  if (state == S_NOT_READY) {
    if (present) {
      Serial.println("# remove container first");
      setState(S_FILLED);            // 용기를 한 번 뺐다 넣어야 주입
    } else {
      setState(S_READY);
    }
  } else {
    setState(S_NOT_READY);
  }
}

void handle(String s, bool present) {
  s.trim();
  if (s == "f") {
    if (state == S_NOT_READY) fire("MANUAL", 0);
    else Serial.println("# manual shot only in NOT_READY (press r first)");
  } else if (s == "r") {
    toggleReady(present);
  } else if (s == "sim") {
    simMode = !simMode;
    simPresent = false;
    Serial.print("# sim mode: ");
    Serial.println(simMode ? "ON" : "OFF");
  } else if (s == "d") {
    if (!simMode) { Serial.println("# type sim first"); return; }
    simPresent = !simPresent;
    Serial.print("# sim container: ");
    Serial.println(simPresent ? "PLACED" : "REMOVED");
  } else if (s == "n") {
    count = 0;
    Serial.println("# count reset");
  } else if (s.length()) {
    Serial.println("# commands: f, r, sim, d, n");
  }
}

void setup() {
  relayWrite(false);                 // 출력 전환 전에 OFF (부팅 시 오토출 방지)
  pinMode(PIN_RELAY, OUTPUT);
  relayWrite(false);
  pinMode(PIN_READY, INPUT_PULLUP);
  pinMode(PIN_SENSOR, INPUT_PULLUP);
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_YELLOW, OUTPUT);
  pinMode(LED_GREEN, OUTPUT);

  // 시작 시 LED 점검: 빨강 -> 노랑 -> 초록
  setLeds(true, false, false);  delay(300);
  setLeds(false, true, false);  delay(300);
  setLeds(false, false, true);  delay(300);
  setLeds(false, false, false);

  Serial.begin(9600);
  t0 = millis();
  Serial.println("time_s,state,container,count");
  Serial.println("# shot log: #SHOT,type,no,time_s");
  Serial.println("# commands: f, r, sim, d, n");
}

void loop() {
  unsigned long now = millis();

  // 릴레이 펄스 종료
  if (relayOn && (long)(now - relayOffAt) >= 0) {
    relayWrite(false);
    relayOn = false;
  }

  // 용기 감지
  bool present = sensorPresent();
  if (present) lastPresent = now;
  unsigned long absentMs = present ? 0 : now - lastPresent;

  // READY 푸시버튼
  bool b = digitalRead(PIN_READY);
  if (b != btnPrev && now - btnT > 50) {
    btnT = now;
    btnPrev = b;
    if (b == LOW) toggleReady(present);
  }

  // 상태 처리
  switch (state) {
    case S_READY:
      if (present) { cdStart = now; setState(S_COUNTDOWN); }
      break;

    case S_COUNTDOWN:
      if (absentMs > CANCEL_MS) {
        Serial.println("# container removed - cancel");
        setState(S_READY);
      } else if (now - cdStart >= DETECT_MS) {
        if (now - lastShot < CYCLE_MIN_MS) {
          if (!waitMsgShown) {
            Serial.println("# waiting: filler cycle not finished");
            waitMsgShown = true;
          }
        } else {
          count++;
          fire("AUTO", count);
          setState(S_FILLED);
        }
      }
      break;

    case S_FILLED:
      if (absentMs >= CLEAR_MS) setState(S_READY);
      break;

    default:
      break;
  }

  updateLeds(now);

  // 1초마다 상태 출력
  if (now - lastPrint >= 1000) {
    lastPrint = now;
    Serial.print((now - t0) / 1000.0, 1); Serial.print(",");
    Serial.print(stateName[state]); Serial.print(",");
    Serial.print(present ? "YES" : "no"); Serial.print(",");
    Serial.println(count);
  }

  // 시리얼 명령
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (buf.length()) handle(buf, present);
      buf = "";
    } else if (buf.length() < 20) {
      buf += c;
    }
  }
}
