# Face Lock

I built a program that locks my PC when I walk away from it.

It uses my webcam and two small neural networks that I trained on my own photos. One checks if the person at the PC is me. The other checks if it is a real face or just a photo on a phone. If the program does not see the real me for 5 seconds, it locks Windows.

I started this project to learn machine learning from zero.

**Tools:** Python, PyTorch, OpenCV, scikit-learn, Matplotlib, pystray

## What it does

- Locks the PC after 5 seconds without me.
- Does not accept a photo of me on a phone.
- Saves a webcam photo each time it locks, so I can see who was there.
- Writes the time of every lock in a log file.
- Sits next to the clock as a small icon, where I can pause it or quit.
- Starts by itself when I log in.

I also wanted my face to unlock the PC. Windows does not allow a normal Python program to do that, so I still sign in with my PIN.

## How it works

OpenCV finds a face in the webcam picture, and I crop it to 160 × 160 pixels. Both networks then give that face a score from 0 to 1. I only count as "here" when both scores are above 0.9.

The two networks have the same design: a small CNN with three convolution layers and two fully connected layers. I trained them on the RTX 4050 in my laptop.

## How well it works

**Is it me?** I used 300 webcam photos of myself and 300 photos of other people from LFW, a public set of face photos. I kept 120 of these photos out of the training and used them as a test. The network rejected all 60 photos of other people. It recognised me in 59 out of 60. That is 99% accuracy, with an AUC of 0.999.

![Confusion matrix: 60 of 60 other people rejected, 59 of 60 photos of me recognised](images/confusion_matrix.png)

![Score chart and ROC curve, AUC 0.999](images/score_and_roc.png)

**Is it a real face?** The final version got 100% on its test photos. I also held my phone next to my face in front of the webcam. My face scored 1.00 and the photo on the phone scored 0.00.

## What went wrong

**The photo that blinked.** My first plan was to count blinks, because a photo cannot blink. Then I held up a still photo and the program counted 13 blinks. I dropped that plan and trained the second network instead.

**It locked me out.** The first real-face network scored 97% in testing. Then in the evening the light in my room changed, and it decided that my own face was fake. I took more photos in that light and trained it again. This showed me that a good test score is not enough. I have to try the program in real conditions too.

**It does not like the dark.** I tried a bigger network, ResNet18, to see if it would do better. It got 99.2% on the test photos, about the same as my small one. With the light on it gave me a score of 0.99, but in the dark only 0.44. I have not solved this yet, and the program still uses my own small network.

## What I would not claim

The 99% comes from an easy test. My photos are from my webcam and the other people's photos are from the internet, so the network may partly be spotting the difference between cameras. My test photos were also taken in the same sessions as my training photos, so they look very similar.

I have not yet measured it with other people sitting at my webcam, and I have not tried to fool it with a video or a printed photo. It also does not lock if the webcam stops working. This is a learning project, not a security product.

## What is next

- Test it with other people at my webcam.
- Train it with photos taken in the dark.
- Give it a proper app window and an installer.

## The files

| File | What it is for |
|---|---|
| `1_detect_and_collect.ipynb` | Finding faces and collecting photos |
| `2_model.ipynb` | Building and training the face network |
| `3_evaluate.ipynb` | Test results and charts |
| `4_blink.ipynb` | The blink idea, then the real-face network |
| `5_better_model.ipynb` | The ResNet18 experiment |
| `lock.py` | The program itself |

My photos and trained networks are private, so they are not here. To try it, you need to collect your own photos and train your own networks.

## How to run it

You need Windows, a webcam, Python and an NVIDIA GPU for the training.

```
pip install "opencv-python<5" numpy matplotlib scikit-learn pystray pillow
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

1. Run notebooks 1 and 2 to collect photos and train the face network (`face_model.pth`).
2. Run notebook 4 to train the real-face network (`live_model.pth`).
3. Keep both files next to `lock.py` and run `python lock.py`.
