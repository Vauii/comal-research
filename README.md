# Policy Exploitability and Generalization in Alignment Games with Learned Preferences

**How much does an error in a learned preference model affect the policy found by COMAL?** We study this question in two settings. In the first, a solver can compare answers for every new prompt. In the second, a neural policy must choose among the answers using text alone.

The distinction matters. A solver can reach nearly zero exploitability under a learned judge while its policy remains vulnerable under the benchmark judge. Yet giving a neural policy exact preferences during training produces little improvement on unseen prompts.

[Presentation](presentation/main.pdf) · [Experimental design](presentation/judge_and_policy.pdf) · [COMAL paper](materials/comal.pdf) · [Original proposal](materials/project_proposal.pdf)

## The alignment game

Two policies independently choose an answer to the same prompt. A **judge** assigns a probability that one answer beats the other. The goal is to find a policy that guarantees a win rate of at least 50% against any opponent.

We restrict each [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) prompt to four existing answers. This makes it possible to solve each game exactly by linear programming (LP) and measure how much an iterative solver or a neural policy loses.

| Component | Role |
|---|---|
| **Exact judge** | Supplies the fixed benchmark matrix of pairwise preferences for a prompt. |
| **MLP judge** (General) | Predicts the six pairwise probabilities from text features. A Bradley–Terry (BT) judge serves as a baseline. |
| **Exact policy (LP)** | Solves the supplied matrix game. The solution is exact for that judge. |
| **Table COMAL** | Iteratively updates a separate vector of four probabilities for each prompt. It needs a preference matrix at inference time. |
| **MLP policy** | Learns to approximate COMAL updates across training prompts. At inference it predicts four probabilities directly from text features, without calling a judge. |

### Evaluation

**Exploitability** measures how far a policy falls below a 50% win rate against its strongest opponent. Lower is better. If the opponent can win 68% of the time, the policy has 18% exploitability.

For prompt $x$, let $P_x[i,j]$ be the probability that answer $i$ beats answer $j$, and let $\pi_x$ be the policy's distribution over answers. The opponent can choose its best answer separately for each prompt.

$$
\mathcal E_P(\pi)=\frac{1}{N}\sum_x\left[\max_i(P_x\pi_x)_i-\frac12\right].
$$

We report $100\mathcal E_P$ as a percentage. Evaluating the same policy under the MLP judge and the Exact judge separates progress in the predicted game from performance in the benchmark game.

## Six research questions

| Stage | Question | Experiment |
|---|---|---|
| [1. Exact solution](notebooks/01_reference_judge_and_nash_policy.ipynb) | Can we recover a Nash policy for the benchmark game? | Compare uniform play with LP under the Exact judge. |
| [2. Judge error](notebooks/02b_improve_judges.ipynb) | How much does an imperfect judge cost even with an exact solver? | Fit General and BT, solve their predicted matrices with LP, then evaluate under the Exact judge. |
| [3. Solver error](notebooks/03_tabular_comal.ipynb) | How close does the last COMAL iterate get to the LP benchmark? | Hold the learned judge fixed. Compare MWU, COMAL and fixed-reference mirror descent over 1,000 updates. |
| [4. Shared policy](notebooks/04_neural_comal.ipynb) | What changes when a network must generalize to unseen prompts? | Compare a table solver with an MLP policy after 40 updates. Only the table solver sees predicted test matrices. |
| [5. Training signal](notebooks/05_reference_policy.ipynb) | Does access to exact training preferences improve test performance? | Change only the source of training targets. Keep the network, initialization, batch order and optimizer fixed. |
| [6. Training budget](notebooks/06_training_budget.ipynb) | Does longer training transfer the gains on training prompts to validation? | Run COMAL for 200 epochs with three paired policy seeds and track both splits. |

COMAL keeps a reference policy fixed for $K$ inner updates, then moves it to the latest policy. With this solver, $K=1$ gives MWU. Setting $K$ equal to the full update budget keeps the reference fixed throughout.

## Main results

**Solving the predicted game.** On 1,000 test prompts, Table COMAL with $K=5$ nearly solves the MLP judge's game. Its benchmark exploitability remains close to that of LP using the same judge.

| Policy | Evaluated by MLP judge | Evaluated by Exact judge |
|---|---:|---:|
| LP using the MLP judge | 0.0000% | 17.787% |
| Table COMAL using the MLP judge, 1,000 updates | 0.0101% | 17.851% |

**Generalizing to unseen prompts.** At 40 updates, Table COMAL reached 19.470% test exploitability and the MLP policy reached 19.662% under the Exact judge. Replacing the training signal with exact preferences substantially reduced training exploitability, but the test result barely changed.

| MLP policy training signal | Train, 40 epochs | Test, 40 epochs | Train, 200 epochs | Validation, 200 epochs |
|---|---:|---:|---:|---:|
| MLP judge | 18.706% | 19.662% | 15.300% | 17.511% |
| Exact judge | 12.658% | 19.790% | 3.725% | 18.933% |

All four columns use the Exact judge for evaluation and $K=5$. The 40-epoch results use seed 42. The 200-epoch results average seeds 42, 43 and 44. The MLP judge gave lower validation exploitability in all three pairs at epoch 200.

The larger train–validation gap with exact supervision is consistent with overfitting. A learned judge might smooth unpredictable variation in the ratings. The experiments do not establish that mechanism.

## Data and model selection

- **Sample.** We retain 54,307 eligible prompts from 63,967 records. Each has four distinct answers and 16 GPT-4 ratings for instruction following, truthfulness, honesty and helpfulness. We sample 10,000 prompts using [source quotas](data/stratification.json) and split by prompt into 8,000 train, 1,000 validation and 1,000 test examples.
- **Benchmark.** The [reference data notebook](notebooks/prepare_reference_data.ipynb) builds a semi-synthetic judge. Three simulated groups weight the four criteria differently. Two also perturb the ratings. We average their pairwise BT probabilities. “Exact” means known under this construction. The probabilities are not observed human win rates.
- **Features.** Frozen [BGE-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) embeddings, their absolute difference and elementwise product, and ten text features give 3,082 inputs per answer. We fit the scaling of the ten features on training prompts only.
- **Selection.** We search 12 configurations per judge by validation binary cross-entropy. We select one shared policy configuration by mean validation exploitability across both training signals at $K=5$, epoch 40 and seed 42.

| Selected model | Hidden widths | Learning rate | Batch size | Dropout |
|---|---|---:|---:|---:|
| General judge | 256, 64 | 0.001 | 64 | 0.3 |
| BT judge | 512, 128 | 0.0003 | 64 | 0.3 |
| MLP policy encoder | 128, 32 | 0.0003 | 128 | None |

**Scope.** The study covers selection among four answers. Earlier feature choices followed inspection of test results, so test comparisons are exploratory. Stage 6 reuses the validation split used for model selection.

## Reproduction

Run the following commands from the repository root in Bash with Python 3.11 or later. Select the same environment as the notebook kernel in VS Code or Jupyter.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,neural]'
python -m pytest -q
~~~

### Download the raw data

Raw files, processed arrays and model checkpoints are excluded from Git. The commands below fetch the pinned dataset revision and verify the six JSONL files.

~~~bash
revision=40b436560ca83a8dba36114c22ab3c66e43f6d5e
mkdir -p data/raw/UltraFeedback
for file in README.md {evol_instruct,false_qa,flan,sharegpt,truthful_qa,ultrachat}.jsonl; do
  curl -fL --retry 3 "https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/$revision/$file" -o "data/raw/UltraFeedback/$file" || break
done
sha256sum -c data/SHA256SUMS
~~~

### Run the notebooks

1. Run [prepare_reference_data](notebooks/prepare_reference_data.ipynb) to create `data/processed/reference.npz`. Run [01](notebooks/01_reference_judge_and_nash_policy.ipynb) to check the LP benchmark.
2. Run [prepare_embeddings](notebooks/prepare_embeddings.ipynb) once to create `data/processed/embeddings.npz`. The encoder requires CUDA. With both caches available, skip data preparation.
3. Run **02b → 03 → 04 → 05 → 06** in order using the links above. [02](notebooks/02_preference_models.ipynb) is an optional preliminary comparison of two noise levels with an earlier feature set.

The [Python package](src/comal/) implements the game, models, solvers and training loops. The notebooks save selected weights and search results under `results/checkpoints/grid/`. The [tests](tests/) cover game calculations, solver updates, policy behavior and grid selection.
