<a href="paper/main.pdf"><img src="assets/cover.jpg" width="100%" alt="Inverted Balance. Seven moments of my longest handstand spread out in time, with the tracked hands, shoulders, hips and center of mass drawn as lines between them."/></a>

<h1 align="center">Inverted Balance</h1>

<p align="center">
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Research%20paper-PDF-1f6f9f?style=for-the-badge" alt="Read the research paper"/></a>
  <a href="#what-i-found"><img src="https://img.shields.io/badge/Results-2c5364?style=for-the-badge" alt="Results"/></a>
  <a href="#run-it"><img src="https://img.shields.io/badge/Run%20the%20code-2c5364?style=for-the-badge" alt="Run the code"/></a>
  <a href="data/FILMING_GUIDE.md"><img src="https://img.shields.io/badge/Film%20your%20own-2c5364?style=for-the-badge" alt="Film your own"/></a>
</p>

When people learn a handstand, they are often told to stay stiff like a board and balance with their hands. I train calisthenics, and I wanted to see if the body really moves like that. This research paper splits the sway of a handstand into the part from the hands and the part from the shoulders, using one phone video.

## The question

Both bodies below lean their arms by the same amount. On the left, the trunk goes with the arms. On the right, the shoulders open and close, and the trunk stays where it was.

<p align="center"><img src="assets/bodies.gif" width="78%" alt="Two 3D bodies in a handstand. The left one tips as one stiff piece. The right one leans the arms while the trunk stays in place."/></p>

The difference is only one or two degrees, so you cannot feel it, and a small tracking error can look the same. Therefore, I compare every handstand with 500 made up stiff bodies that have the same lean and the same tracking error as the video.

## What I found

**My body did not move like one stiff piece.** In every handstand except HS01, the arms and the trunk moved together less than in all 500 stiff bodies. In HS01 my arms moved too little to tell.

<img src="assets/match.png" width="100%" alt="The match between arm lean and trunk lean for each handstand, next to the range of 500 stiff bodies. All of them except HS01 are below the stiff range."/>

Here are two of the handstands in 3D. Time goes up, and the gray line on the floor is the shadow of the path. A stiff body would stay above the orange line.

<img src="assets/lean_paths.jpg" width="100%" alt="Arm lean and trunk lean over time as 3D paths. In HS06 the path crosses the stiff line. In HS03 it partly goes along with it."/>

| What I measured | Result |
|:--|:--|
| How much the shoulder angle moved (standard deviation) | 1.1° to 2.1° |
| Trunk stayed in place while the arms leaned | HS02, HS06, HS07, HS08, HS09 |
| Trunk partly followed the arms | HS03, HS05 |
| Not clear | HS01, HS10 |

The hands are still important. The lean at the hands made up most of the sway in every handstand except HS08.

## Scoring a hold

The second part of the paper turns a hold into a score from 0 to 100. It combines sway, form and fatigue, and each one counts for a third. These are my best and worst scores, with the path of the center of mass in torso lengths.

<img src="assets/sway_paths.jpg" width="100%" alt="Path of the center of mass in 3D. The hold with a score of 93 stays in a small area. The hold with a score of 0 drifts far."/>

I tested the score on 41 yoga clips of another person. Correct holds scored higher on average in all 6 poses. The AUC is 0.77, with a 95% interval from 0.61 to 0.90. An AUC of 0.5 is guessing and 1 is perfect.

<img src="assets/yoga.png" width="100%" alt="Scores of correct and incorrect yoga holds in six poses. The average of the correct holds is higher in every pose, but the single scores overlap in five of them."/>

## Limits

- The handstands are my own, so the result shows how I balance. More people have to be filmed to see if it is the same for them.
- I did not compare the angles with motion capture, and no coach rated the holds.
- The score can show a pattern over many holds, but it is not good enough to judge one single hold.
- Seven yoga clips were left out because the body could not be tracked for more than half of the hold. If every clip with any tracking is used, the AUC drops to 0.68.

## Run it

You need Python 3.9 to 3.12.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The tracked body points are saved in `results/`, so you can make every number again without the videos:

```bash
python code/run_handstands.py
python code/final_stats.py
python code/segments.py
python code/run_yoga.py
python code/yoga_eval.py
python code/figures.py
```

The 3D figures use [PyVista](https://github.com/pyvista/pyvista):

```bash
pip install -r requirements-3d.txt
python code/figures3d.py
python code/page_images.py
```

There are two checks. The first one runs the code on made up bodies where the right answer is known. The second one compares the numbers in the paper with the results files.

```bash
python code/selftest.py
python code/check_paper.py
```

### Use your own videos

1. Film your holds with the [filming guide](data/FILMING_GUIDE.md) and put them in `data/` as `handstand_01.mov`, `handstand_02.mov` and so on.
2. Download the [MediaPipe heavy model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task) into `code/models/`.
3. Run `python code/run_handstands.py --pose`. This replaces the saved points with yours.

The score compares holds inside one group. It cannot compare two different athletes.

<details>
<summary><b>What is in each file</b></summary>

| Path | What is inside |
|---|---|
| `paper/` | the paper (PDF and LaTeX) |
| `code/pose_extract.py` | finds the body in every frame |
| `code/metrics.py` | angles, sway, start and end of the hold |
| `code/segments.py` | splits the sway between the hands and the shoulders, and makes the stiff bodies |
| `code/score.py` | the score |
| `code/baselines.py` | the motion score used as a comparison |
| `code/run_handstands.py`, `code/final_stats.py` | the handstand results |
| `code/run_yoga.py`, `code/yoga_eval.py` | the test on another person |
| `code/figures.py`, `code/figures3d.py` | the figures in the paper |
| `code/page_images.py` | the pictures on this page |
| `code/camera_check.py` | checks that the phone did not move (needs the videos) |
| `data/yoga_pose_times.csv` | when each yoga pose starts and ends, marked by eye |
| `results/landmarks/` | tracked points for my clips |
| `results/landmarks_full/` | the same clips tracked with the smaller "full" model |
| `results/yoga/landmarks/` | tracked points for the yoga clips |

</details>

## Data and credits

- The handstand videos are not included. `HS04` is missing because it was the same recording as `HS03`.
- The yoga videos are from [Yoga for All](https://doi.org/10.17632/jc4mmnvcdk.1) by Kanorewala, Suryawanshi, Patil and Gunjal, shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository only has the body points I tracked from them.
- The code is under the [MIT License](LICENSE). AI tools helped write the code, run the analysis, mark the pose times in the yoga videos, and write the text.

Benjamin Gershenovich, Boston University

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=90&section=footer" width="100%" alt=""/>
