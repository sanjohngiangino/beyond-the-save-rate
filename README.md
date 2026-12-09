# Beyond the Save Rate

**Danger After the Save and Capability-Conditioned Decisions for a Humanoid Goalkeeper**

John Mark Alexis Marcelo, Emanuele Musumeci, Vincenzo Suriani
Sapienza University of Rome

Workshop on Humanoid Soccer Robots (HSR 2026) at IEEE-RAS Humanoids 2026, Santa Clara, California

[Paper (PDF)](paper/beyond_the_save_rate.pdf) · [Slides (PDF)](paper/slides.pdf) · [Trailer (MP4)](https://github.com/sanjohngiangino/beyond-the-save-rate/releases/download/v1.0/beyond_the_save_rate_trailer.mp4) · [Citation](#citation)

<p align="center">
  <a href="https://github.com/sanjohngiangino/beyond-the-save-rate/releases/download/v1.0/beyond_the_save_rate_trailer.mp4">
    <img src="media/trailer_preview.gif" width="720" alt="Trailer preview: a Booster T2 keeper saves, the ball stays in front of the goal and the danger number rises">
  </a>
</p>

## Abstract

Humanoid goalkeeper skills are judged by the share of shots they save, and the decision to leave the goal is often a hand-written rule tuned on one robot. In this ongoing work we study, in simulation only, whether both can follow from measurements of what the robot can do. We execute each skill many times in physics simulation and summarize the outcomes in a capability card. From the card we estimate the danger after the save, that is the chance that an opponent reaches the resting ball before the keeper kicks it away and then scores. Three variants of one block policy concede about as many goals per shot but leave different danger. The card also drives a selector that samples continuations of the play and scores each candidate behavior, and whether coming out pays changes with the keeper. In rcssserver, the simulator of the RoboCup 2D league, and against the opponents it plans for, the selector concedes fewer goals than fixed rules, including a threshold retuned for each keeper, and as many as a reinforcement-learning policy that needs about 200 thousand training situations to choose among the same behaviors. The results are preliminary. Against opponents outside the selector's prior the gain is significant in two of the six cases we tested and in three of the four that stay unseen with a wider prior, and nothing has run on the robot yet. The same card can also carry a stopping distance that caps the keeper's approach speed to other robots.

## The danger after the save

A humanoid keeper does not hold the ball. After a save the ball rests somewhere in front of the goal, and the play goes on. For a resting point $x$ and the keeper's card $\mathcal{C}$ we compute

$$
D(x;\mathcal{C}) = P_{\text{first}}(x)\,\max_{y}\big[P_{\text{fall}} + (1 - P_{\text{fall}})\,P_{\text{goal}}(x \to y)\big]
$$

where $P_{\text{first}}(x)$ is the probability that an opponent reaches $x$ before the keeper kicks the ball away, $y$ ranges over the open spots of the goal mouth, and the shot always scores if the keeper has fallen. Averaged over the saves of a skill, $D$ is reported as goals per 100 saves.

## Videos

Three situations replayed with Booster T2 robots in MuJoCo, each with the benchmark rule first and our selector second. The number in the corner is the danger at that moment.

| Leaving the goal in time | Staying in goal on a pass | After the save |
|:---:|:---:|:---:|
| [case1005.mp4](https://github.com/sanjohngiangino/beyond-the-save-rate/releases/download/v1.0/case1005.mp4) | [pass.mp4](https://github.com/sanjohngiangino/beyond-the-save-rate/releases/download/v1.0/pass.mp4) | [rebound.mp4](https://github.com/sanjohngiangino/beyond-the-save-rate/releases/download/v1.0/rebound.mp4) |
| The benchmark keeper waits on its line and the shot goes in. Ours goes to the ball before the shot. | The benchmark keeper follows the ball and the pass finds an empty goal. Ours stays, saves and clears. | Both save the first shot. With the benchmark rule the second attacker scores on the rebound. Ours kicks the loose ball away. |

The video scenes are directed: shot targets, the pass and the opponents' runs are scripted, and in the pass and rebound clips the clearance after the save is launched by the scene. The robots and the ball move under MuJoCo physics throughout and nothing is moved by hand during a run.

## Repository

```
paper/              paper and slides (PDF)
sage/               situation simulator, selectors, danger after the save, learned baseline
data/skill_models/  save, fall and kick trials from MuJoCo that build the card
data/measurements/  episodes of the three block variants (Table I) and of the rest points
reproduce/          commands for every table, with some of our outputs
video/              rendering of the talk videos and the trailer from MuJoCo state logs
media/              trailer preview
```

The selector code needs only Python 3 and `numpy`; the learned baseline also needs `torch`. A first run:

```bash
cd sage
python gk_subbuteo.py --n 200 --seed 0 --def-active --save-model e3v7c --p-reb 0.5 --policies linea soglia bhuman26 sage
```

[reproduce/README.md](reproduce/README.md) lists the command behind each table of the paper. The trained skills and the MuJoCo scenes of the videos are not part of this repository.

## Citation

```bibtex
@inproceedings{marcelo2026beyond,
  title     = {Beyond the Save Rate: Danger After the Save and Capability-Conditioned Decisions for a Humanoid Goalkeeper},
  author    = {Marcelo, John Mark Alexis and Musumeci, Emanuele and Suriani, Vincenzo},
  booktitle = {Workshop on Humanoid Soccer Robots (HSR), IEEE-RAS International Conference on Humanoid Robots (Humanoids)},
  address   = {Santa Clara, CA, USA},
  year      = {2026}
}
```

## License

Code under the BSD 3-Clause License (see [LICENSE](LICENSE)). The benchmark keeper is our reimplementation of the goalkeeper rules in the [B-Human code release 2026](https://github.com/bhuman/BHumanCodeRelease); no B-Human code is included.
