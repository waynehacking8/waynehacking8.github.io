---
description: "How a reinforcement learning agent can be trained to adapt to a new task in a few tries, the three places it can keep what it learns about the task, and why a high average score does not prove that it adapts."
date: "2025-01-11"
updated: "2026-12-25"
language: "en"
hero: metarl
image: "https://wayne.is-a.dev/assets/blog/meta-rl.webp"
tags:
  - Machine Learning
  - Reinforcement Learning
  - Survey
---

# Meta-RL: Training an Agent to Adapt in a Few Tries

A reinforcement learning agent is usually trained for one task. When the task changes, for example because a robot gets a heavier load, the agent needs new training, and that can take a very large number of tries.

Meta-reinforcement learning, or meta-RL, trains one agent on many related tasks, so that it learns how to adapt. Faced with a new task, it uses its first few tries to find out what is different and then changes its behavior. [A 2023 survey](https://arxiv.org/abs/2301.08028) describes the goal as adapting to any new task of a family with as little data as possible.

The result is easy to misread. An agent that recognizes its training tasks can score as well as one that adapts, and the average score looks the same for both. What tells them apart is the score of each try, on tasks that the agent has never seen.

<figure class="pb-article-hero">
  <img src="/assets/blog/meta-rl.webp" alt="DeepMind meta-reinforcement-learning experiment visualization" loading="lazy" decoding="async">
  <figcaption>Prefrontal cortex as a meta-RL system<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span><a href="https://deepmind.google/blog/prefrontal-cortex-as-a-meta-reinforcement-learning-system/">Source: Google DeepMind</a></span></figcaption>
</figure>

## A task with two levers

The smallest useful example has two levers. One of them pays 1 on every pull and the other pays nothing. A coin toss decides which one pays, and this is the task. The agent gets ten pulls and is not told how the coin fell. I made this example up, and it does not come from the papers below.

An agent that ignores its rewards earns 5 on average, whichever levers it pulls. An agent that adapts pulls one lever, looks at the reward and then stays with the lever that pays. It earns 0.5 on average with the first pull and 9 with the other nine, so 9.5 in total. The difference of 4.5 comes entirely from using what happened a moment ago.

## Two loops of learning

Training such an agent takes two loops, one inside the other. The inner loop is the agent's time with one task: it acts, sees rewards and adapts. The outer loop goes over many tasks and improves the way the agent adapts. Its measure is how well the agent does on a task after adapting to it.

With the levers, the outer loop plays the ten-pull game many times with new coin tosses. No single game teaches the agent which lever pays next time. What all games share is the strategy of trying one lever and following the reward, and this is what the outer loop can learn.

## Three places to keep what the agent finds out

The agent has to keep what it finds out about the task somewhere. The main families of methods differ in that place.

| Method | What changes during a new task | What it does well | Where it struggles |
| --- | --- | --- | --- |
| MAML | The weights of the network | It adapts by ordinary gradient descent, which works with many models | Training is expensive, and its gradients are noisy |
| RL² | The memory of a recurrent network | No weight update is needed on the new task | It is hard to see what the memory holds |
| PEARL and VariBAD | An explicit guess about the task | The agent knows how unsure it is | The guess fails on data unlike its training data |

### MAML adapts the weights

MAML, short for model-agnostic meta-learning, looks for starting weights that are easy to fine-tune. On a new task the agent collects some tries and takes a few ordinary gradient steps. The outer loop moves the starting weights so that the result after those steps is good on all training tasks.[^maml]

This makes training expensive, because the outer loop has to work out how a change of the starting weights would have changed every step that followed. Reinforcement learning adds noise, since both loops estimate their gradients from a limited number of tries. Two cheaper variants, first-order MAML and [Reptile](https://arxiv.org/abs/1803.02999), leave that calculation out and accept a rougher direction.

### RL² adapts its memory

RL² keeps the weights fixed on a new task. It uses a recurrent network, which carries a memory from one step to the next, and feeds it the last action and the last reward along with the observation. After enough training tasks, the network has learned to use this memory the way a learning algorithm would.[^rl2] For the two levers, it only has to remember which one paid.

Nothing in the network says what the memory stands for. It may hold a conclusion drawn from rewards, or it may hold a hint that gives the task away. Only tests can separate the two, for example with tasks whose rewards have been swapped.

More recent work uses the same idea with a transformer, whose context takes the role of the memory. [Algorithm Distillation](https://arxiv.org/abs/2210.14215) trains one on the learning histories of another agent. DeepMind's [AdA](https://arxiv.org/abs/2301.07608) adapts to unseen 3D tasks about as fast as people do, according to its authors.

### PEARL and VariBAD keep a guess about the task

The third family gives the agent an explicit guess about which task it is in. A second network reads the tries so far and turns them into this guess, and the policy, the network that chooses the actions, takes it as an extra input. With the levers, the guess starts at 50/50 and settles after one pull.

PEARL draws one possible task from its guess, acts as if that were the true one, and corrects the guess with what happens.[^pearl] VariBAD gives the policy the whole guess, including how uncertain it is, so the agent can weigh trying something new against using what it knows.[^varibad]

Both depend on the network that makes the guess. If that network learned from recorded tries and the agent later behaves differently, it meets situations that the recordings do not contain, and its guess is then unreliable.

## Exploring to identify the task

An agent usually explores to find a better reward. In a new task it also has a second reason, which is to find out which task it is in. Two actions can pay the same now, while one of them reveals much more about the task. The more revealing one leads to better choices later.

The first pull of a lever is such an action. It answers the only open question, one bit of information, and no later pull adds anything. In larger tasks, a single random action rarely tells the agent much. A robot that picks a new random direction at every step mostly stays where it is, and learns nothing about where the reward lies. A method called MAESN therefore draws one random input for the policy at the start of an attempt and keeps it until the end. One draw might make the robot head left the whole way, and the next might make it head right. Each attempt then tests one direction to its end.[^maesn]

## Four ways an evaluation can mislead

1. **The task leaks.** Something in the observation, the length of an episode or the way it resets gives the task away. The agent then scores well without learning from rewards.
2. **Only the final score is reported.** The first tries are missing, so nobody can see how fast the agent adapts or what the exploration costs.
3. **The test tasks are close to the training tasks.** A slightly different weight or speed only tests whether the agent can fill gaps between tasks it knows.
4. **The average hides failures.** A good mean can include a few kinds of task on which the agent fails completely.

A report that avoids them says how the test tasks were chosen and how many tries the agent had. It gives the score of each try, the worst group of tasks and the spread over random seeds. It also needs points of comparison: training from scratch, one fixed policy trained on all tasks, and an agent that is told the task. The last one shows the best score that adaptation could reach.

## Choosing a method

What you can do on the new task decides most of the choice. This is my own order of trying things, and I have not benchmarked it.

1. If a few weight updates per task are acceptable, start with first-order MAML, because it adapts by ordinary gradient descent.
2. If weights have to stay fixed after deployment, use a recurrent network or a transformer, and test hard for leaks.
3. If the agent has to know how unsure it is, use an explicit guess as in PEARL or VariBAD. Check that its confidence matches how often it is right.
4. If all you have is recorded data, look at what the recordings cover first. No method can learn to identify a task from situations that were never recorded.

## Exercises

1. The lever game is changed to four levers, of which one pays. The agent has ten pulls and tries the levers in order until one pays. What does it earn on average, and what does an agent earn that ignores its rewards?
2. A report gives only the average reward per pull, 0.95, for the two-lever game. Which of the four problems is that, and which numbers would you ask for?
3. In one benchmark the agent sees how many steps are left. Games in which lever 1 pays last ten steps, and games in which lever 2 pays last twenty. Which problem is that, and how would you test for it?
4. Which of the three families has to change its weights on a new task, and why does this make its training expensive?

??? success "Answers"
    1. The paying lever is found at pull 1, 2, 3 or 4 with equal chance, which earns 10, 9, 8 or 7. If the first three fail, the agent could go straight to the fourth, which is pull 4 as well. The average is 8.5. An agent that ignores its rewards earns 2.5.
    2. It is problem 2. Ask for the score of each pull. An adapting agent earns 0.5 on the first pull and 1 on every later one, so the average hides the price of the first pull.
    3. The task leaks through the length of the episode. Give all games the same length, swap the lengths or hide the step count, and see whether the reward per pull drops. A shorter game lowers the total by itself.
    4. MAML. The outer loop has to differentiate through the gradient steps of the inner loop, and both loops work with noisy estimates.

## Citation

> Chiu, Wayne. (Jan 2025, updated Dec 2026). Meta-RL: Training an Agent to Adapt in a Few Tries. wayne.is-a.dev. https://wayne.is-a.dev/blog/meta-rl/

## References

[^maml]: Finn et al. (2017). [“Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks”](https://proceedings.mlr.press/v70/finn17a.html). ICML 2017.
[^rl2]: Duan et al. (2016). [“RL²: Fast Reinforcement Learning via Slow Reinforcement Learning”](https://arxiv.org/abs/1611.02779). arXiv 1611.02779.
[^pearl]: Rakelly et al. (2019). [“Efficient Off-Policy Meta-Reinforcement Learning via Probabilistic Context Variables”](https://proceedings.mlr.press/v97/rakelly19a.html). ICML 2019.
[^varibad]: Zintgraf et al. (2021). [“VariBAD: A Very Good Method for Bayes-Adaptive Deep RL via Meta-Learning”](https://jmlr.org/papers/v22/21-0657.html). JMLR 22.
[^maesn]: Gupta et al. (2018). [“Meta-Reinforcement Learning of Structured Exploration Strategies”](https://proceedings.neurips.cc/paper/2018/hash/4de754248c196c85ee4fbdcee89179bd-Abstract.html). NeurIPS 2018.
