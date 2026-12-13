# RoboGames 2027 – practice simulation

A practice robot (MuJoCo + Python) that drives to a target while avoiding obstacles.
This is **not** the official RoboGames task – use it to learn the basics before the real task is revealed.

## Run it with no install (GitHub Actions)
1. Open the **Actions** tab → **Run simulation** → **Run workflow**.
2. When it finishes (about 1–2 minutes), open the run and download **simulation-output**.
3. Inside: `run.gif` (the robot driving), `run_result.png` (the path) and `results.txt` (success rate over 20 worlds).

## Run it in the browser (GitHub Codespaces)
Click **Code → Codespaces → Create codespace**, then in the terminal:
```
python robogames_practice.py --seed 8 --gif
```
Open `run.gif` from the file list.

## Run on your own computer
Needs a CPU with AVX support (most computers after ~2016).
```
pip install -r requirements.txt
python robogames_practice.py --view      # live 3D window
python robogames_practice.py --runs 20   # test 20 random worlds
```

## Improve it
Edit `controller()` in `robogames_practice.py` and run again.
Keep this repo **private**, and don't publish official task files from the organisers.
