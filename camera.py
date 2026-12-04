"""
Camera sources: built-in/USB webcams, phone-as-webcam drivers (DroidCam, Camo,
Iriun, OBS Virtual Camera — these appear as normal devices) and phones
streaming over Wi-Fi (IP Webcam on Android, DroidCam/EpocCam URLs on iOS).
"""
import sys
import threading
import cv2

CAMERA_PROBE_LIMIT = 8      # device indices to probe when names aren't available

def _device_names():
    """Real DirectShow device names on Windows. Empty list if pygrabber is absent."""
    if sys.platform != "win32":
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(FilterGraph().get_input_devices())
    except Exception:
        return []

def normalize_url(text):
    """Accept what people actually type for a phone: '192.168.1.5:8080',
    'http://192.168.1.5:8080' or a full stream URL. IP Webcam serves its
    MJPEG stream at /video, so a bare host:port gets that appended."""
    text = text.strip()
    if text.isdigit():
        return int(text)
    if "://" not in text:
        text = "http://" + text
    host_part = text.split("://", 1)[1]
    if "/" not in host_part:
        text += "/video"
    return text

def open_camera(source):
    """Open a device index or a stream URL. Returns (cap, first_frame) or (None, None)."""
    # Some virtual cameras (DroidCam Video) only open under MSMF, others only
    # under DirectShow, so on Windows try both.
    if not isinstance(source, int):
        attempts = [(source,)]
    elif sys.platform == "win32":
        attempts = [(source, cv2.CAP_DSHOW), (source, cv2.CAP_MSMF)]
    else:
        attempts = [(source, cv2.CAP_ANY)]
    for args in attempts:
        cap = cv2.VideoCapture(*args)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap, frame
        cap.release()
    return None, None

def detect_cameras():
    """Probe local capture devices. Returns [(index, name, width, height), ...]."""
    names = _device_names()
    limit = len(names) if names else CAMERA_PROBE_LIMIT
    found = []

    print("[AirWave] Scanning for cameras...")
    try:
        cv2.setLogLevel(0)          # silence probe warnings for absent indices
    except Exception:
        pass
    for i in range(limit):
        cap, frame = open_camera(i)
        if cap is not None:
            name = names[i] if i < len(names) else f"Camera {i}"
            found.append((i, name, frame.shape[1], frame.shape[0]))
            cap.release()
    try:
        cv2.setLogLevel(3)
    except Exception:
        pass
    return found

def choose_source(preferred=None):
    """Return (source, label). Auto-selects when exactly one camera exists."""
    if preferred is not None:
        src = normalize_url(str(preferred))
        return src, "Phone/Stream" if isinstance(src, str) else f"Camera {src}"

    cams = detect_cameras()

    if not cams:
        print("[AirWave] No local camera detected.")
        url = input("Phone stream (e.g. 192.168.1.100:8080), blank to quit: ").strip()
        if not url:
            print("[ERROR] No camera available. Exiting.")
            sys.exit(1)
        return normalize_url(url), "Phone/Stream"

    if len(cams) == 1:
        idx, name, w, h = cams[0]
        print(f"[AirWave] Only one camera found — using [{idx}] {name} ({w}x{h})")
        print("          (to use a phone over Wi-Fi: python airwave.py --source 192.168.x.x:8080)")
        return idx, name

    print("\n[AirWave] Available cameras:")
    for n, (idx, name, w, h) in enumerate(cams):
        print(f"   {n}) {name}   (index {idx}, {w}x{h})")
    print(f"   {len(cams)}) Phone over Wi-Fi (IP Webcam / DroidCam URL)")

    while True:
        choice = input(f"\nSelect camera [0-{len(cams)}] (default 0): ").strip() or "0"
        if not choice.isdigit():
            print("   Enter a number.")
            continue
        c = int(choice)
        if 0 <= c < len(cams):
            idx, name, w, h = cams[c]
            return idx, name
        if c == len(cams):
            url = input("   Phone address (e.g. 192.168.1.100:8080): ").strip()
            if url:
                return normalize_url(url), "Phone/Stream"
            continue
        print("   Out of range.")

class LatestFrame:
    """Reads the camera on a background thread and keeps only the newest frame.
    Network streams ignore CAP_PROP_BUFFERSIZE, so without this a phone feed
    falls seconds behind your hand. Reconnects if the source drops."""
    MAX_FAILURES = 30

    def __init__(self, source, cap):
        self.source, self.cap = source, cap
        self.frame = None
        self.seq = 0
        self.alive = True
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        failures = 0
        while self.alive:
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
            if ok and frame is not None:
                failures = 0
                with self.lock:
                    self.frame, self.seq = frame, self.seq + 1
                continue
            failures += 1
            if failures > self.MAX_FAILURES and self.alive:
                print("[AirWave] Camera stopped responding. Reconnecting...")
                if self.cap is not None:
                    self.cap.release()
                self.cap, _ = open_camera(self.source)
                failures = 0
                if self.cap is None:
                    threading.Event().wait(1.0)     # back off, keep trying

    def read(self):
        """Returns (seq, frame). seq only changes when a new frame arrived."""
        with self.lock:
            return self.seq, self.frame

    def release(self):
        self.alive = False
        if self.cap is not None:
            self.cap.release()
