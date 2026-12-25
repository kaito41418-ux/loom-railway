# Loom

Loom draws a connected railway using a grid of residents and a list of population peaks. It solves the [Beat the slime mould challenge](https://github.com/LordSecretive/beat-the-slime-mould) using one procedure for every city.

## Run

Use Python 3.12 and the dependencies in the [official kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). From the kit directory, run

```sh
python -m pip install -r requirements.txt
python score.py --run /path/to/entry.py
```

For a single stripped city, run `python entry.py city.json network.json`. The solver reads only `people` and `peaks`. It does not read a reference network, identify a city or use network services.

## How the shape emerges

1. A minimum spanning tree connects every peak. Each extra link earns credit for shortening journeys and giving exposed branches a second route.
2. Simulated annealing tests small exchanges of links. The objective penalizes distance, circuitous travel and stretches where removing one link separates peaks.
3. Lines bend toward dense pockets. The algorithm then projects uncovered homes onto nearby track and tests short branch extensions. A junction moves toward its neighbors only when its movement preserves nearby coverage.
4. The algorithm connects branches that come close in the plane but remain far apart by rail. Among three fixed-seed solutions, it favors the shortest after a penalty for exposed track.

The hardest case is a city where the real rail corridor reaches far beyond the density peaks. A few small outlying clusters can change which routes matter, and there is no station map in the input. The model treats every part of the plane as buildable.

The code was developed with OpenAI Codex. The challenge kit supplies all practice data and scoring tools. This repository contains no city data or stored solutions.
