import os, time, ctypes, threading
import cv2, torch
import torch.nn as nn
import pystray
from PIL import Image, ImageDraw

folder = os.path.dirname(os.path.abspath(__file__))
device = "cuda" if torch.cuda.is_available() else "cpu"

class FaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.decide = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 20 * 20, 128), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(128, 1),
        )
    def forward(self, x):
        return self.decide(self.features(x))

def load(name):
    m = FaceNet().to(device)
    m.load_state_dict(torch.load(os.path.join(folder, name), map_location=device))
    return m.eval()

face_model = load("face_model.pth")
live_model = load("live_model.pth")
finder = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

paused = False      # True = not watching, webcam is free
running = True      # False = quit the program

def watch():                                   # the face checking, runs in the background
    cam = None
    last_seen = time.time()
    while running:
        if paused:
            if cam is not None:
                cam.release(); cam = None      # give the webcam back
            time.sleep(0.5)
            last_seen = time.time()
            continue
        if cam is None:
            cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        ok, frame = cam.read()
        if not ok:
            time.sleep(1); continue
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        for (x, y, w, h) in finder.detectMultiScale(gray, 1.1, 6, minSize=(100, 100)):
            face = cv2.resize(frame[y:y+h, x:x+w], (160, 160)) / 255.0
            face = torch.tensor(face, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                if torch.sigmoid(face_model(face)).item() > 0.9 and torch.sigmoid(live_model(face)).item() > 0.9:
                    last_seen = time.time()
        if time.time() - last_seen > 5:
            now = time.strftime("%Y-%m-%d_%H-%M-%S")
            os.makedirs(os.path.join(folder, "intruders"), exist_ok=True)
            cv2.imwrite(os.path.join(folder, "intruders", f"{now}.jpg"), frame)
            with open(os.path.join(folder, "lock_log.txt"), "a") as log:
                log.write(f"{now}  PC locked, Gokul not seen\n")
            ctypes.windll.user32.LockWorkStation()
            time.sleep(30)
            last_seen = time.time()
        time.sleep(0.2)
    if cam is not None:
        cam.release()

def make_icon(colour):                         # draw a small coloured circle
    img = Image.new("RGB", (64, 64), "black")
    ImageDraw.Draw(img).ellipse((8, 8, 56, 56), fill=colour)
    return img

def pause(icon, item):
    global paused
    paused = True
    icon.icon = make_icon("orange"); icon.title = "Face Lock: paused"

def resume(icon, item):
    global paused
    paused = False
    icon.icon = make_icon("green"); icon.title = "Face Lock: on"

def quit_app(icon, item):
    global running
    running = False
    icon.stop()

threading.Thread(target=watch, daemon=True).start()
menu = pystray.Menu(pystray.MenuItem("Pause", pause),
                    pystray.MenuItem("Resume", resume),
                    pystray.MenuItem("Quit", quit_app))
pystray.Icon("FaceLock", make_icon("green"), "Face Lock: on", menu).run()