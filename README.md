# Eyes in Motion

Hands-free robot control with a standard webcam. You look left, right, up, or down, and a JetBot robot moves that way.

Started as my 2024 Pomona SURP project. Presented at Tapia 2025, where it won **3rd place in the ACM Student Research Competition (Undergraduate)**.

<img src="docs/robot.jpg" alt="JetBot robot on an NVIDIA Jetson Nano" width="420"/>

## How it works

1. **Find the eyes.** OpenCV reads the webcam and dlib's 68 facial landmarks locate each eye.
2. **Read the gaze.** The eye region is masked and segmented to estimate direction (left, right, up, down, center) and detect blinks, which act as a trigger.
3. **Drive the robot.** Commands go over the network (RPC over TCP) to a JetBot running on an NVIDIA Jetson Nano.

## What's in this repo

| Path | What it is |
|---|---|
| `EyesInMotion/gaze.py`, `gazeIris.py` | Gaze direction and blink detection |
| `EyesInMotion/demo.py` | Gaze controls the mouse cursor, a quick way to try it without the robot |
| `EyesInMotion/nanoServer.py`, `nanoClient.py` | Stream the Jetson Nano's camera to the laptop over RPC |
| `EyesInMotion/rpcServer.py`, `rpcClient.py` | RPC connection tests between the laptop and the Nano |
| `EyesInMotion/feature_practice.py/` | Early experiments |
| `Reports/` | Weekly research reports from summer 2024 |

## Results and limits

Gaze detection ran in real time and the laptop talked to the JetBot live. Motor wiring issues limited full movement in the first version. In user testing, eye fatigue was the main complaint, which shaped the next version.

## Links

- [Tapia 2025 poster (PDF)](https://franciscomoralespuente.com/publications/EyesInMotionPoster.pdf)
- [Follow-up: CS senior project paper](https://franciscomoralespuente.com/publications/EyesInContinuedMotion_CSSeniorThesis.pdf), which rebuilt the tracker with MediaPipe and a custom CNN
