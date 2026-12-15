---
description: "Meta-RL as inference over tasks: recurrent policies, gradient adaptation, latent context, structured exploration, and the evaluation mistakes that hide memorization."
date: "2025-01-11"
updated: "2026-12-15"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/meta-rl.webp"
tags:
  - Machine Learning
  - Reinforcement Learning
  - Survey
---

# Meta-RL: Teaching a Policy to Update Itself Within an Episode

*2025-01-11 · updated 2026-12-15 · reinforcement learning / adaptation*

<figure class="pb-article-hero">
  <img src="/assets/blog/meta-rl.webp" alt="DeepMind meta-reinforcement-learning experiment visualization" loading="eager" decoding="async">
  <figcaption>Prefrontal cortex as a meta-RL system<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span><a href="https://deepmind.google/blog/prefrontal-cortex-as-a-meta-reinforcement-learning-system/">Source: Google DeepMind</a></span></figcaption>
</figure>

Ordinary reinforcement learning looks for one policy (the rule that picks actions) in a fixed MDP (Markov decision process). Meta-RL adds a layer: the training data is a **task distribution**. On a new task, the agent has to infer from a few trajectories what the dynamics and reward are this time. It then changes its behavior with the experience gathered within the episode. The weights may stay fixed, but the effective state of the policy has to update. That is what it means to put the learning algorithm inside the agent.

Three questions organize the post: where the task information is stored, how adaptation updates it, and how exploration helps identify the task. The post then lists four evaluation mistakes that hide memorization, and ends with a rule for picking a method and exercises.

A toy task returns in several sections. It is my own illustration and does not come from the cited papers. A two-armed bandit has one paying arm per task: that arm returns 1 on every pull, and the other returns 0. The task is which arm pays, and a fair coin picks it for each task. The agent gets 10 pulls.

## Problem setup: optimizing over a task distribution

Sample a task $\mathcal{T}$ from a distribution $p(\mathcal{T})$. The agent first collects context $c_{1:k}=(s,a,r,s')_{1:k}$, then an adaptation mechanism $A_\phi$ produces a task-conditioned policy:

$$
\pi_{\mathcal{T}} = A_\phi(c_{1:k}),
\qquad
\max_\phi\;
\mathbb{E}_{\mathcal{T}\sim p(\mathcal{T})}
\left[J_{\mathcal{T}}\!\left(A_\phi(c_{1:k})\right)\right].
\tag{1}
$$

Here $J_{\mathcal{T}}$ is the expected return on task $\mathcal{T}$ after adaptation, and the tasks are drawn independently from $p(\mathcal{T})$.

Meta-training tunes $\phi$. Depending on the method, it is a set of initial weights that is easy to fine-tune, a recurrent state update, or a latent-task encoder. Meta-testing keeps the new tasks outside the training distribution. Otherwise the result reflects memorization of the training tasks. It does not show adaptation.

In the bandit, the context $c_{1:k}$ is the first pull and its reward. A rule that ignores the rewards earns 0.5 per pull, or 5 over 10 pulls. An agent that pulls once, sees the reward, then keeps the paying arm earns $0.5+9=9.5$. The whole gain comes from adaptation within the episode.

## Three routes put the task belief in different places

| Route | Where adaptation happens | Strength | Main risk |
| --- | --- | --- | --- |
| Gradient-based (MAML, model-agnostic meta-learning) | A few gradient steps on the policy parameters | Explicit update rule, works with different models | Second-order gradient cost, RL gradient variance |
| Recurrent (RL²) | RNN (recurrent neural network) hidden state absorbs the reward/action history | No weight updates at test time | Hidden state is hard to interpret and easily memorizes training tasks |
| Latent-context (PEARL / VariBAD) | Infer a latent task $z$ from the trajectory | Can represent uncertainty (a posterior, the belief about the task given the data so far), suits belief-space reasoning | Posterior collapse, offline context shift |

### MAML: find a starting point that a few steps can fix

For each task, first do an inner-loop update

$$
\theta'_{\mathcal{T}} =
\theta-\alpha\nabla_\theta\mathcal{L}_{\mathcal{T}}(\theta),
\tag{2}
$$

where $\alpha$ is the step size and $\mathcal{L}_{\mathcal{T}}$ is the loss of task $\mathcal{T}$. The outer loop then makes the updated $\theta'_{\mathcal{T}}$ good across all tasks. What MAML learns is a set of initial parameters that needs only a few gradient steps to adapt to a new task. The difficulty in RL is that both the inner and outer loops carry sampling noise, and the second-order term is expensive. First-order MAML and Reptile trade some exactness for a cheaper approximation.[^maml]

### RL²: hiding the update rule in the recurrent state

RL² feeds the previous action, reward, termination and the observation into an RNN together. The weights do not change at meta-test time, but the hidden state updates along the trajectory. From the outside it looks like the agent is running an RL algorithm that it learned itself, inside the episode.[^rl2]

An RNN can represent many update rules, but its hidden state is hard to interpret. Experiments struggle to tell whether the network is inferring the task, memorizing a task ID, or exploiting a fixed ordering in the benchmark. Task permutation, held-out dynamics and counterfactual reward tests therefore matter more than average return. In the bandit, the hidden state only has to hold one bit: which arm paid.

### PEARL / VariBAD: maintaining the task belief explicitly

PEARL infers a latent $z$ from context, and the policy acts on $(s,z)$. Sampling different $z$ also gives a form of posterior-sampling exploration.[^pearl] VariBAD writes the belief update of a Bayes-adaptive MDP as a variational inference problem. The agent then learns task inference and control together[^varibad]. In the bandit, $z$ starts at a 50/50 belief over the two arms and collapses to one arm after the first pull.

These methods make "I'm not sure yet which task this is" part of the model, but they are sensitive to the context distribution. Suppose offline meta-RL trains only on contexts collected by the behavior policy. At deployment, the contexts produced by the new policy may land in regions the encoder has never seen.

## Exploration in meta-RL has to identify the task

Ordinary exploration looks for states that may bring high reward. Meta-RL also has to pick the action that best separates the candidate tasks. Even if two actions give the same immediate reward, one of them may make the posterior converge faster and so raise later returns.

MAESN injects episode-consistent structured noise in latent space, so a whole trajectory follows one consistent exploration strategy[^maesn]. More generally, the value of exploration can be written as task information gain, using the KL divergence (how far one distribution is from another):

$$
\text{IG}(a_t)=
\mathbb{E}\left[
D_{\mathrm{KL}}\!\left(
p(\mathcal{T}\mid c_{1:t+1})\,\|\,
p(\mathcal{T}\mid c_{1:t})
\right)
\right].
\tag{3}
$$

Here $c_{1:t+1}$ is the context after action $a_t$ and its outcome, and the expectation runs over what that outcome can be. In practice you usually don't optimize this expression directly, but you can use it to check whether exploration generalizes. If the agent only knows what to try on the training tasks, exploration collapses once the reward mapping is swapped.

In the bandit, the first pull gains one bit, taking the logarithm in Equation (3) to base 2. The posterior goes from 50/50 to a single arm. Every later pull gains nothing.

## Four problems that evaluations hide most easily

1. **Task leakage**: the observation, episode length or reset pattern hints at the task ID.
2. **Reporting only the return after adaptation**: without curves for trials 0, 1 and 2, you can't see the adaptation speed or the early exploration cost.
3. **Train and test tasks too similar**: varying continuous parameters over a small range can't separate interpolation from real structural generalization.
4. **Averages hide tail tasks**: the mean return is high, but a few dynamics shifts fail completely. At least report quantiles, worst-group results and seed variation too.

A credible report includes at least:

- how the held-out tasks were constructed,
- the return at each trial,
- the interaction budget used for adaptation,
- comparisons against training from scratch, domain randomization and an oracle task-ID policy.

## How I would pick a method

- You already have a differentiable policy and a few update steps per new task are allowed: start from a first-order MAML-style baseline.
- The task information naturally lives in long trajectories and updating weights online is inconvenient: use a recurrent policy, but add strong leakage tests.
- You need uncertainty and information-seeking exploration: choose a latent-context or belief-based method, and include posterior calibration in the evaluation.
- You only have offline data: deal with context shift first. Without coverage, meta-learning will not create evidence for a new task out of nothing.

Evaluation comes down to what the agent updated in its judgment during the first few interactions on a new task. If the experiment can't answer that, even a high final return may only mean the task distribution was memorized.

## Exercises

1. In the bandit, 10 pulls, which arm pays is decided by a fair coin per task. What is the expected return of the adaptive agent, and of a rule that ignores the rewards?
2. A report shows only the average return per pull, with no per-trial curve. Which of the four evaluation problems is that, and which per-trial numbers would you add for the adaptive agent?
3. In one benchmark version, tasks where arm 1 pays always last 10 steps, and tasks where arm 2 pays always last 20. Which problem is that, and why does it break the claim of adaptation?
4. Which of the three routes in the table needs the second-order term, and what does it cost in RL?

??? success "Answers"
    1. The adaptive agent earns $0.5+9=9.5$. The fixed rule earns $10\times0.5=5$.
    2. It is problem 2, reporting only the return after adaptation. Add the return at trial 0, trial 1 and trial 2. The adaptive agent earns 0.5 on trial 0 and 1 on every later trial, so the average of 0.95 hides the one-pull cost of exploring.
    3. It is task leakage. The episode length reveals the paying arm, so a recurrent policy can score well without ever using a reward from its own pulls.
    4. Gradient-based meta-learning (MAML). The second-order gradient cost is expensive, and the inner and outer loops both carry RL sampling noise.

## Citation

> Chiu, Wayne. (Jan 2025, updated Dec 2026). Meta-RL: Teaching a policy to update itself within an episode. wayne.is-a.dev. https://wayne.is-a.dev/blog/meta-rl/

## References

[^maml]: Finn et al. (2017). [“Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks”](https://proceedings.mlr.press/v70/finn17a.html). ICML 2017.
[^rl2]: Duan et al. (2016). [“RL²: Fast Reinforcement Learning via Slow Reinforcement Learning”](https://arxiv.org/abs/1611.02779). arXiv 1611.02779.
[^pearl]: Rakelly et al. (2019). [“Efficient Off-Policy Meta-Reinforcement Learning via Probabilistic Context Variables”](https://proceedings.mlr.press/v97/rakelly19a.html). ICML 2019.
[^varibad]: Zintgraf et al. (2021). [“VariBAD: A Very Good Method for Bayes-Adaptive Deep RL via Meta-Learning”](https://jmlr.org/papers/v22/21-0657.html). JMLR 22.
[^maesn]: Gupta et al. (2018). [“Meta-Reinforcement Learning of Structured Exploration Strategies”](https://proceedings.neurips.cc/paper/2018/hash/4de754248c196c85ee4fbdcee89179bd-Abstract.html). NeurIPS 2018.
