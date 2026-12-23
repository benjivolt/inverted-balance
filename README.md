# Static Hold Study

Can one phone video measure how good a handstand is?

This study scores static holds in calisthenics from 0 to 100. The score uses three things:

| Part | What it measures |
|---|---|
| Sway | how much the upper body moves during the hold |
| Form | how far the elbow, shoulder and body line are from the athlete's own steadiest shape |
| Fatigue | how much the sway grows from the first 25% of the hold to the last 25% |

**[Read the paper (PDF)](paper/main.pdf)**

![Three frames from the clips with the tracked points](figures/fig_teaser.jpg)

## Main results

**My handstands (9 clips, one athlete)**

- Scores went from 0 to 92.9.
- The ranking stayed about the same when I changed the weights (rank correlation 0.90 to 0.95). It changed more with a different tracking model (0.70).
- Counting the legs only when they were visible made the sway of one handstand look 10.8 times larger than it was. The score only uses the upper body for this reason.

**Yoga videos of another person (41 clips labeled correct or incorrect)**

- Correct holds had a higher average score in all 6 poses.
- A random correct hold beats a random incorrect hold 77% of the time (AUC 0.77, 95% interval 0.61 to 0.90).
- Seven clips were left out because the body could not be tracked for more than half of the hold. If every clip with any tracking is used, the AUC drops to 0.68.

![Scores of correct and incorrect yoga holds](figures/fig_yoga.png)

**What this means:** the score can show a pattern over many holds, but it is not good enough to judge one single hold. The study has one handstand athlete and one yoga athlete, and no coach rated the handstands.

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
python code/run_yoga.py
python code/yoga_eval.py
python code/figures.py
```

Two checks:

```bash
python code/selftest.py
python code/check_paper.py
```

`selftest.py` tests the measuring code on made up bodies where the right answer is known. `check_paper.py` compares the numbers in the paper with the results files.

### Use your own videos

1. Film your holds with the [filming guide](data/FILMING_GUIDE.md) and put them in `data/` as `handstand_01.mov`, `handstand_02.mov` and so on.
2. Download the [MediaPipe heavy model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task) into `code/models/`.
3. Run `python code/run_handstands.py --pose`. This replaces the saved points with yours.

The score compares holds inside one group. It cannot compare two different athletes.

## Files

| Path | What is inside |
|---|---|
| `paper/` | the paper (PDF and LaTeX) |
| `code/pose_extract.py` | step 1: find the body in every frame |
| `code/metrics.py` | steps 2 to 4: angles, sway, start and end of the hold |
| `code/score.py` | step 5: the score |
| `code/baselines.py` | the motion score used as a comparison |
| `code/run_handstands.py`, `code/final_stats.py` | the handstand results |
| `code/run_yoga.py`, `code/yoga_eval.py` | the test on another person |
| `code/figures.py` | the figures |
| `code/camera_check.py` | checks that the phone did not move (needs the videos) |
| `data/yoga_pose_times.csv` | when each yoga pose starts and ends, marked by eye |
| `results/landmarks/` | tracked points for the 11 clips |
| `results/landmarks_full/` | the same clips tracked with the smaller "full" model |
| `results/yoga/landmarks/` | tracked points for the yoga clips |

## Data

- The handstand videos are not included. `HS04` is missing because it was the same recording as `HS03`.
- The yoga videos are from [Yoga for All](https://doi.org/10.17632/jc4mmnvcdk.1) by Kanorewala, Suryawanshi, Patil and Gunjal, shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository only has the body points I tracked from them.

## License and credits

The code is under the [MIT License](LICENSE). AI tools helped write the code, mark the pose times in the yoga videos, and edit the text.

Benjamin Gershenovich, Boston University
