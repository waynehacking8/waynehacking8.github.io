---
description: "Federated learning from the top: what goes wrong when clients differ and when updates leak, and what a small lab measured about each repair."
date: "2026-05-31"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/federated-dp.webp"
hero: digits
tags:
  - Privacy
  - Federated Learning
  - Differential Privacy
---

# Federated Learning: What Goes Wrong and What Each Repair Protects

Federated learning trains one model on data that never leaves its owners. The owners can be phones, hospitals or banks. This post shows the loop, what goes wrong in it, and which repair helps against which problem. The numbers come from my [federated-learning-lab](https://github.com/waynehacking8/federated-learning-lab), a small implementation on MNIST, a set of handwritten digits.

<figure class="pb-article-hero">
  <img src="/assets/blog/federated-dp.webp" alt="Google Research figure on federated learning with differential privacy" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Federated learning with formal differential-privacy guarantees. Privacy is bought with random noise in the training, which pushes the model off the path it would have taken (black). Orange is DP-SGD, the method described below. Blue is another way to add the noise, and it stays closer in Google’s example.<span class="pb-cap-src">Source: <a href="https://research.google/blog/federated-learning-with-formal-differential-privacy-guarantees/">Google Research</a>.</span></figcaption>
</figure>

## The whole loop

A server and many clients repeat four steps. This is FedAvg ([McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)):

1. The server sends the current model to the clients.
2. Each client trains it for a few passes over its own data.
3. Each client sends its changed model back.
4. The server averages the results. A client with more data counts for more.

Data stays where it is, and models travel. Three things can go wrong on the way:

| Problem | Where it appears | Known repairs |
|---|---|---|
| Clients hold different kinds of data, so their models pull apart | Step 2 | [FedProx](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html), [SCAFFOLD](https://proceedings.mlr.press/v119/karimireddy20a.html), a smarter rule for applying the average on the server, such as [FedAdam](https://arxiv.org/abs/2003.00295), or a [private last layer for each client](https://arxiv.org/abs/1912.00818) |
| What a client sends reveals its data | Step 3, and the finished model | [Differential privacy](https://dl.acm.org/doi/10.1145/2976749.2978318), [secure aggregation](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/) |
| A client sends a harmful model on purpose | Step 4 | A median in place of the average, or [Krum](https://proceedings.neurips.cc/paper/2017/hash/f4b9ec30ad9f68f89b29639786cb62ef-Abstract.html), which compares the models and keeps the one that lies closest to most others |

The next part tests FedProx and SCAFFOLD. I also tried the other two repairs in the first row. FedAdam [did not beat plain averaging](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/fedopt_comparison/REPORT.md) in any setting I tried. A private last layer helped clearly only when [clients gave the same images different labels](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/fedper_verify/REPORT.md).

The lab runs all clients in one process, which is enough to study the methods. For a real deployment there are frameworks. [Flower](https://flower.ai/docs/framework/) and [NVIDIA FLARE](https://nvflare.readthedocs.io/en/main/welcome.html) run the loop over a network, and [Opacus](https://opacus.ai/) adds differential privacy to PyTorch training.

## When clients differ

One hospital sees other cases than the next, and two phones may hold text in different languages. The field calls such data Non-IID, short for "not independent and identically distributed". Each client then trains towards its own best model. The average of those can be poor for everybody. This is client drift.

In the picture below you pull the clients' data apart and watch where the average ends up. The last two steps show the noise and the masks from the next part.

<!-- scene: fedavg -->

Two well-known repairs work inside the client:

1. **FedProx** adds a penalty for moving far from the model the server sent. It works like a rubber band.
2. **SCAFFOLD** estimates in which direction each client drifts and subtracts it. The client has to send that estimate too, so it [uploads twice as much](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/COMM_COST_REPORT.md).

### What the lab measured

In my hardest test, each client holds only two of the ten digits. One round is the four steps once. Every run in the table has 50 rounds, and I ran each setting once. The numbers are the [average accuracy of the last ten rounds](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/UNIFIED_LABELSKEW_REPORT.md):

| Method | 10 clients | 100 clients |
|---|---|---|
| FedAvg | 93.2% | 92.9% |
| FedProx, with the strongest penalty I tried | 91.2% | 92.8% |
| SCAFFOLD | 82.5% | 95.3% |

**SCAFFOLD goes from worst to best.** To know how far a client drifts, it needs the common direction, and it estimates that as an average over all clients. I do not know why it fails with ten. The two columns differ in more than the number of clients, because with a hundred each one also holds a tenth as much data. With ten clients, SCAFFOLD's accuracy was also still swinging at the end.

**More rounds did more than FedProx.** With 10 clients, FedAvg stood at [90.1% in round 25](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/SUMMARY.md) of a shorter run, and it averaged 93.2% over the last ten of 50 rounds. FedProx never passed FedAvg by a margin that matters.

In shorter runs with ten clients and a milder mix of digits, all three methods ended within about one point of each other.

So the same method can win, lose or make no difference, depending on the number of clients and on how much they differ. Before you choose one, I would run plain FedAvg with your real number of clients and give it enough rounds. I ran each setting once on a small data set, so they show that the order can flip and do not settle a ranking.

## When updates leak

Keeping the data at home is not privacy yet. What a client sends back is an update, the change that its data made to the model. Somebody who sees an update can [rebuild a training image from it](https://arxiv.org/abs/2003.14053). In the lab this attack recovered a digit [almost exactly](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/dlg/REPORT.md). That was an easy target: one image, and a small network made for the test. A real update mixes many images and many training steps. The finished model leaks as well, because one can test whether it knows a certain example better than it should. Two repairs are common, and they do different jobs.

### Differential privacy: limit what one example can reveal

DP-SGD ([Abadi et al., 2016](https://dl.acm.org/doi/10.1145/2976749.2978318)) changes each training step. In a normal step, every example votes for a small change of the model, its **gradient**, and the votes are added up. DP-SGD does two things to them:

1. **Clipping.** A vote larger than a set limit is scaled down to the limit, so no example can have a large effect.
2. **Noise.** Random noise is added to the sum of the votes, in proportion to that limit.

The result is a promise with a number, called epsilon. The chance of ending with any given model would be almost the same if one example were missing. A smaller epsilon is a stronger promise and needs more noise. A [guide by Google researchers](https://arxiv.org/abs/2303.00654) calls 1 or less strong and up to 10 reasonable, for a promise that covers all the data of one person.

In the lab, [clipping and noise stopped the image attack](https://github.com/waynehacking8/federated-learning-lab#headline-results) on that one image. Training with a calculated epsilon of about 2 [reached 90.6% accuracy](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/dp_fedavg_iid_C1_s1/REPORT.md) on evenly mixed data. A run without privacy [reached 98.6%](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/fedavg_iid/REPORT.md). It also went over the data almost four times as often, so privacy is not the only reason for the gap.

I computed epsilon with Google's [dp_accounting](https://github.com/google/differential-privacy/tree/main/python/dp_accounting) library. The calculation assumes that every training step draws its examples independently at random. My code shuffles the data and goes through it in order, as most training code does. That [protects less](https://arxiv.org/abs/2403.17673), so the real epsilon is probably above 2. Without assuming random draws I can only show about 30, which is no longer a useful promise.

In my lab the promise covers a single example. A person with a thousand examples on their phone needs [a promise for the whole client](https://arxiv.org/abs/1710.06963), which takes a different way of clipping.

### Secure aggregation: hide the single update

With secure aggregation ([Bonawitz et al., 2017](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/)) each client adds a random mask to its update. The masks are built so that they cancel in the sum. The server learns the total and no single update.

The full protocol also has to survive clients that drop out in the middle, because the masks that others share with them would no longer cancel. The lab does not build this protocol. It only shows the basic idea: each client splits its update into random shares, and only the sum of all shares means anything. If one client drops out, the result is lost.

### Why you may need both

| Who looks | Secure aggregation alone | Differential privacy alone, noise added by each client |
|---|---|---|
| The server, at one client's update | Sees only the sum | Sees it, with the client's noise in it |
| Anybody, at the finished model | No protection | Limited by epsilon |

Together they work better than apart. If the server sees only the sum, each client can [add a small share of the noise](https://arxiv.org/abs/2102.06387), and the shares add up to what the promise needs. If the server sees single updates, each client has to add the full amount, and the model gets worse.

Good accuracy does not show that any of this works, so test the clipping, the noise and the masks directly.

## When a client attacks

In one more test, 2 of 10 clients sent their update reversed and ten times as large. All clients held evenly mixed data. FedAvg [fell from 99.2% to 9.8%](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/robust/REPORT.md), which is no better than guessing. The median reached 98.9% and Krum 98.3%.

That is the easy case, because honest clients with similar data send similar updates and an attacker stands out. When clients differ, an honest one can look like an attacker, and I did not test that.

This repair collides with the one before. Krum has to compare single updates, and secure aggregation hides exactly those. So the repairs cannot simply be stacked. A design has to say first whom it trusts less, the server or the clients, and choose from there.

## Exercises

1. A hospital network trains with FedAvg. One hospital sees a very different mix of cases. What happens to the averaged model?
2. You have eight clients with very different data. A paper shows SCAFFOLD ahead of FedAvg with a hundred clients. What do you try first?
3. No raw data leaves the phones in your system. Name two ways a user's data can still come out.
4. The server is run by a company the clients do not trust, and the finished model will be public. Which repairs do you need?
5. A model trained with DP-SGD has good accuracy. Why does that not show that the privacy part works?

??? success "Answers"

    1. Its update pulls the average towards its own cases. The result can be worse for all the others, and for that hospital too.
    2. Plain FedAvg with enough rounds, then SCAFFOLD against it. In the lab, SCAFFOLD was almost 11 points worse with ten clients.
    3. Somebody can rebuild examples from an update. Somebody can also test the finished model for whether a certain example was in the training data.
    4. Secure aggregation and differential privacy. Secure aggregation hides each update from the server. Differential privacy limits what the public model reveals.
    5. A bug that skips the clipping or the noise often makes accuracy better. The tests have to check the clipping and the noise directly.

## References

1. McMahan et al. [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html). AISTATS, 2017.
2. Li et al. [Federated Optimization in Heterogeneous Networks](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html). MLSys, 2020.
3. Karimireddy et al. [SCAFFOLD: Stochastic Controlled Averaging for Federated Learning](https://proceedings.mlr.press/v119/karimireddy20a.html). ICML, 2020.
4. Abadi et al. [Deep Learning with Differential Privacy](https://dl.acm.org/doi/10.1145/2976749.2978318). ACM CCS, 2016.
5. Ponomareva et al. [How to DP-fy ML: A Practical Guide to Machine Learning with Differential Privacy](https://arxiv.org/abs/2303.00654). 2023.
6. Bonawitz et al. [Practical Secure Aggregation for Privacy-Preserving Machine Learning](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/). ACM CCS, 2017.
7. [Federated Learning Lab](https://github.com/waynehacking8/federated-learning-lab), GitHub repository. Implementations, tests, and measured negative results discussed here.
8. Blanchard et al. [Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent](https://proceedings.neurips.cc/paper/2017/hash/f4b9ec30ad9f68f89b29639786cb62ef-Abstract.html). NeurIPS, 2017. The Krum paper.
9. McMahan et al. [Learning Differentially Private Recurrent Language Models](https://arxiv.org/abs/1710.06963). ICLR, 2018. Privacy for a whole client.
10. Kairouz, Liu and Steinke. [The Distributed Discrete Gaussian Mechanism for Federated Learning with Secure Aggregation](https://arxiv.org/abs/2102.06387). ICML, 2021.
11. Geiping et al. [Inverting Gradients](https://arxiv.org/abs/2003.14053). NeurIPS, 2020.
12. Chua et al. [How Private are DP-SGD Implementations?](https://arxiv.org/abs/2403.17673) 2024.
