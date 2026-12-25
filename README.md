# evolving-images

> **Experimental learning project.** The code, the results and the conclusions in this repository can change at any time. Expect rough edges.

This program rebuilds a photo from coloured, see-through triangles. Nobody tells the program where to put the triangles. It makes random changes and keeps the changes that make the picture more like the photo.

I made this project to learn, and to find out which field I enjoy most:

| Stages | Field                            |
| ------ | -------------------------------- |
| 1 to 3 | Evolutionary computing           |
| 4      | Computer vision                  |
| 5      | High-performance computing (HPC) |

![Target photo, best of 50,000 random pictures, and the Stage 2 evolved picture](<milestones/Stage 2 comparison.png>)

## How it works

1. **A picture is a list of triangles.** One triangle is 10 numbers: three corner points (6 numbers), a colour (3) and an opacity (1). A picture has about 50 triangles. All numbers stay between 0 and 1. The program converts them to pixels only when it draws.
2. **Draw.** The program draws the triangles on a blank image and blends the see-through colours.
3. **Score.** The program compares the drawing with the target photo. The first score is the mean squared error (MSE) of the pixels. A lower score is better.
4. **Evolve.** The program makes random changes, scores the results and keeps the better pictures. It does this again many thousands of times.

## Progress

Each stage has a clear end point ("Done when"). I finish one stage before I start the next.

- [x] **Stage 0: Set up.** Load a photo, change it to RGB and make it 128 × 128 pixels or smaller.
      _Done when:_ the program loads the photo and saves the small copy.
- [x] **Stage 1: Draw and score.** Draw random triangles and calculate the MSE.
      _Done when:_ the photo compared with itself scores exactly 0, and a random drawing scores more than 0.
- [x] **Stage 2: Simple evolution.** A (1+1) evolutionary algorithm: one parent, one child, keep the child if it is as good or better.
      _Done when:_ you can recognise the photo, and the program beats a random-search baseline.
- [x] **Stage 3: Genetic algorithm.** A population with selection, crossover, mutation and elitism.
      _Done when:_ there is a graph of score against number of scored pictures for stages 2 and 3, and a paragraph that explains it.
- [x] **Stage 4: Better scoring.** Compare MSE with SSIM (structural similarity).
      _Done when:_ I can say which score gives the better picture, and why.
- [ ] **Stage 5: Speed.** Profile, then make it faster on the CPU (NumPy, `multiprocessing`) and on the GPU (PyTorch or CuPy).
      _Done when:_ there is a table of pictures per second for the first version, the faster CPU version and the GPU version.

## Research questions

These are the questions this project tries to answer. A "no" is a good result too.

1. **Does evolution beat random search?** (Stage 2) Compare the (1+1) algorithm with the best of the same number of fully random pictures.
2. **Is a population better than one parent?** (Stage 3) Compare the genetic algorithm with the (1+1) algorithm.
3. **Does SSIM give a better-looking picture than MSE?** (Stage 4) Ask people to choose, without telling them which is which.
4. **How much faster is the GPU, and when?** (Stage 5) Compare pictures per second for different batch sizes.

### How I make the tests fair

- Both versions get the same number of **scored pictures**, not the same number of generations.
- Each version runs **at least 5 times** with different random seeds.
- I compare the **median** score, not the best run.
- I measure speed before I change the code. I use `cProfile` to find the slow part, and I do not guess.

## Requirements

- Python (the version is set by `uv`)
- [uv](https://docs.astral.sh/uv/) to manage Python and the packages
- Packages: `numpy`, `pillow`, and `matplotlib` for the graphs
- Stage 4 adds: `scikit-image`
- Stage 5 adds: `torch` or `cupy`, and an NVIDIA GPU with CUDA (I use an RTX 3060 Ti)

I develop on Windows with VS Code. The code should also work on Linux and macOS, but I have not tested it there.

## Set up

```
git clone https://github.com/fluxtt/evolving-images.git
cd evolving-images
uv sync
```

`uv sync` makes a virtual environment and installs the packages from `pyproject.toml` and `uv.lock`.

## Use

The command-line interface is not ready yet. For now, run the main script:

```
uv run evolving-images
```

Use a simple photo with strong shapes and few small details, for example a face or a piece of fruit. Small images (128 × 128 pixels or smaller) make each test much faster.

## Results

| Stage                                           | Result                                                                                                                                    |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 2. Simple evolution vs. random baseline         | Evolution won: MSE 1,176 against 11,825 (lower is better). 50,000 scored pictures each, 50 triangles, 128 × 128, same target, 1 run each. |
| 3. Genetic algorithm vs. (1+1) | (1+1) won: median MSE 1,346 against 2,583 (lower is better). 30,000 scored pictures each, 5 seeds each, 50 triangles, 128 × 128, same target. (1+1) was better in all 5 seeds. |
| 4. MSE vs. SSIM | SSIM alone lost: 0 of 5 votes in a blind test. MSE got 3 votes and a mix of both scores got 2, so those two are about equal. 50,000 steps, 50 triangles, 128 × 128, same target, 1 run each. |
| 5. Pictures per second (first / fast CPU / GPU) | _Not done yet_                                                                                                                            |

### Stage 3: is a population better than one parent?

**No, not with these settings.** The simple (1+1) algorithm gave the better picture.

![Median score against scored pictures, up to 30,000 pictures](<milestones/Stage 3 graph 30000 pictures.png>)

The genetic algorithm leads at first, but its line soon bends and becomes flatter. The two lines cross at about 2,000 scored pictures. After that, the (1+1) algorithm stays in front to the end. One part of the reason is the cost of a step: the genetic algorithm scores about 30 pictures for each generation, but the (1+1) algorithm can improve after every picture. The other likely part is a loss of diversity. In early runs, the pictures in the population became almost the same after about 20 to 40 generations, so crossover had little new to mix. I did not measure diversity again in the final version, so this reason is not proved.

Scores for each seed (MSE, lower is better):

| Seed       | (1+1), 3,000 | Genetic, 3,000 | (1+1), 30,000 | Genetic, 30,000 |
| ---------- | ------------ | -------------- | ------------- | --------------- |
| 0          | 6,512        | 7,847          | 1,400         | 2,495           |
| 1          | 6,506        | 6,965          | 1,346         | 2,933           |
| 2          | 6,900        | 8,395          | 1,117         | 2,605           |
| 3          | 7,672        | 7,338          | 1,650         | 2,257           |
| 4          | 6,446        | 7,292          | 1,174         | 2,583           |
| **Median** | **6,512**    | **7,338**      | **1,346**     | **2,583**       |

The [graph of the 3,000-picture run](<milestones/Stage 3 graph 3000 pictures.png>) shows the start in more detail.

**Genetic algorithm settings:** population of 30, tournament of 3, each triangle taken whole from one of two parents, one small mutation in every child, and the best picture kept (elitism).

**Tests of the settings** (mean MSE of 5 seeds, 3,000 scored pictures):

| Mutation rate | 0.1    | 0.33  | 0.5   | 1.0   |
| ------------- | ------ | ----- | ----- | ----- |
| Mean MSE      | 10,643 | 9,537 | 8,668 | 7,716 |

More mutation was better, so I kept 1.0. Then I added elitism (7,504), and then I changed top-10 selection to a tournament of 3 (7,567). These changes are smaller than the spread between seeds (about 500), so they show no clear difference.

**Limits:** I tested one target, one population size and one set of settings. A different set-up could give a different answer.

### Stage 4: does SSIM give a better-looking picture than MSE?

**No, SSIM alone gave a worse picture.** MSE and a mix of the two scores were about equal.

![Target, then A (MSE), B (mixed score) and C (SSIM)](<milestones/Stage 4 blind test.png>)

_A = MSE, B = mixed score (N = 4,000), C = SSIM. The picture for the vote showed only the letters._

I used the (1+1) algorithm and changed only the score. SSIM compares local patterns, and a higher SSIM is better, so I used 1 - SSIM. The mixed score is (1 - SSIM) + MSE / N. A smaller N gives more weight to the colours.

I asked 5 people: "Which one looks most like the target?" I also measured each final picture with both scores (lower is better for both):

| Score used in the run | MSE | 1 - SSIM | Votes       |
| ---------------------- | ----- | -------- | ----------- |
| MSE                    | 1,199 | 0.491    | 3           |
| Mixed, N = 4,000       | 1,311 | 0.360    | 2           |
| SSIM                   | about 4,300 | 0.427    | 0           |
| Mixed, N = 17,000      | 1,940 | 0.363    | Not in vote |

SSIM alone found some of the blocks but lost many of the colours: a large part of its picture is pink-grey, where the target has white, yellow and grey. MSE compares the colour of every pixel, so its colours are better, but its picture has many untidy, see-through pieces. The mixed score kept most of the colours and made cleaner shapes.

One result was not expected: both mixed runs finished with a better SSIM than the run that used only SSIM. A possible reason is that MSE helps the search to leave a bad picture. I did not test this.

My own favourite was the first mixed picture (N = 17,000), because its shapes are the closest match. It is in the [first comparison picture](<milestones/Stage 4 first mixed score.png>). Its colours were not good enough, so I then tried N = 4,000.

**Limits:** Five votes are too few to choose between MSE and the mixed score. I tested one target and one seed, not the 5 seeds that my own rules ask for. I also chose N = 4,000 after I saw the first result.

## Log

I write one row after each stage. The last column tells me which field to study next.

| Stage                | What worked                                                                                                                                                                                            | What was hard                                                                                                                                       | Did I want to continue? (1 to 5) |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| 1. Draw and score    | Storing triangles as a (50, 10) NumPy array. Blending with mode="RGBA". Finding the uint8 wrap-round bug with a small test. MSE function, tests pass (0.0 and ~17000).                                 | Getting started: turning the plan into first steps. Finding why nothing showed. Moving code into functions: return and where variables can be seen. | 4                                |
| 2. Simple evolution  | The (1+1) loop. Changing one number a little, not the whole triangle: the score at 10,000 steps went from 6,086 to about 3,000. Evolution beat random by 10 times (1,176 against 11,825). Making GIFs. | Knowing how to start. Understanding rows and columns for the small mutation. Improvement slows down after many steps.                               | 5                                |
| 3. Genetic algorithm | Crossover that takes each triangle whole from one parent. Averaging two parents did not work: the score never improved. A fair test with 5 seeds, medians and a graph. A clear answer: the (1+1) algorithm won. | The crossover loop: the population shrank from 30 to 0. Matching each score with the correct list. Where to put the history list for the graph. | 5 |
| 4. Better scoring | Giving the score function to the evolution function as an input, so one loop can use any score. Mixing SSIM and MSE: cleaner shapes, and most of the colours stay. A blind test with 5 people. | A bug: the parent used SSIM but the child still used MSE, so no child was ever kept. Choosing the weight between the two scores. | 3 |
| 5. Speed             |                                                                                                                                                                                                        |                                                                                                                                                     |                                  |

## Background

The idea of drawing a picture with see-through shapes and improving it by random changes is a well-known exercise in evolutionary computing. This repository is my own version, written to learn.

## Licence

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
