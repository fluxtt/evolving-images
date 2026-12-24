# evolving-images

> **Experimental learning project.** The code, the results and the conclusions in this repository can change at any time. Expect rough edges.

This program rebuilds a photo from coloured, see-through triangles. Nobody tells the program where to put the triangles. It makes random changes and keeps the changes that make the picture more like the photo.

I made this project to learn, and to find out which field I enjoy most:

| Stages | Field                            |
| ------ | -------------------------------- |
| 1 to 3 | Evolutionary computing           |
| 4      | Computer vision                  |
| 5      | High-performance computing (HPC) |

<!-- TODO: Add a result image here when you have one, for example:
![Photo, stage 2 result and stage 3 result](results/comparison.png)
-->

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
- [ ] **Stage 3: Genetic algorithm.** A population with selection, crossover, mutation and elitism.
      _Done when:_ there is a graph of score against number of scored pictures for stages 2 and 3, and a paragraph that explains it.
- [ ] **Stage 4: Better scoring.** Compare MSE with SSIM (structural similarity).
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
- Packages: `numpy`, `pillow`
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

<!-- TODO: Fill in these sections as you finish each stage. -->

| Stage                                           | Result                                                                                                                                    |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 2. Simple evolution vs. random baseline         | Evolution won: MSE 1,176 against 11,825 (lower is better). 50,000 scored pictures each, 50 triangles, 128 × 128, same target, 1 run each. |
| 3. Genetic algorithm vs. (1+1)                  | _Not done yet_                                                                                                                            |
| 4. MSE vs. SSIM                                 | _Not done yet_                                                                                                                            |
| 5. Pictures per second (first / fast CPU / GPU) | _Not done yet_                                                                                                                            |

## Log

I write one row after each stage. The last column tells me which field to study next.

| Stage                | What worked                                                                                                                                                                                            | What was hard                                                                                                                                       | Did I want to continue? (1 to 5) |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| 1. Draw and score    | Storing triangles as a (50, 10) NumPy array. Blending with mode="RGBA". Finding the uint8 wrap-round bug with a small test. MSE function, tests pass (0.0 and ~17000).                                 | Getting started: turning the plan into first steps. Finding why nothing showed. Moving code into functions: return and where variables can be seen. | 4                                |
| 2. Simple evolution  | The (1+1) loop. Changing one number a little, not the whole triangle: the score at 10,000 steps went from 6,086 to about 3,000. Evolution beat random by 10 times (1,176 against 11,825). Making GIFs. | Knowing how to start. Understanding rows and columns for the small mutation. Improvement slows down after many steps.                               | 5                                |
| 3. Genetic algorithm |                                                                                                                                                                                                        |                                                                                                                                                     |                                  |
| 4. Better scoring    |                                                                                                                                                                                                        |                                                                                                                                                     |                                  |
| 5. Speed             |                                                                                                                                                                                                        |                                                                                                                                                     |                                  |

## Background

The idea of drawing a picture with see-through shapes and improving it by random changes is a well-known exercise in evolutionary computing. This repository is my own version, written to learn.

## Licence

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
