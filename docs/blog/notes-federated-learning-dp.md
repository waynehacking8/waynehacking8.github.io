---
description: "Federated learning from the top: what goes wrong when clients differ and when updates leak, and what a small lab measured about each repair."
date: "2026-05-31"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/federated-dp.webp"
hero: fedavg
tags:
  - Privacy
  - Federated Learning
  - Differential Privacy
---

# FedAvg Under Non-IID Data: What DP-SGD and Secure Aggregation Protect

Federated learning trains one model on data that never leaves its owners. The owners can be phones, hospitals or banks. This post shows the loop, what goes wrong in it, and which repair helps against which problem. The numbers come from my [federated-learning-lab](https://github.com/waynehacking8/federated-learning-lab), a small implementation on MNIST, a set of handwritten digits.

<figure class="pb-article-hero">
  <img src="/assets/blog/federated-dp.webp" alt="Google Research figure on federated learning with differential privacy" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Federated learning with formal differential-privacy guarantees. Noise perturbs every model update, so the trained model drifts from the unnoised path (black). In Google’s example the DP-FTRL model (blue) ends closer to unnoised training than the DP-SGD model (orange).<span class="pb-cap-src">Source: <a href="https://research.google/blog/federated-learning-with-formal-differential-privacy-guarantees/">Google Research</a>.</span></figcaption>
</figure>

## The whole loop

A server and many clients repeat four steps. This is FedAvg ([McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)):

1. The server sends the current model to the clients.
2. Each client trains it for a few passes over its own data.
3. Each client sends its changed model back.
4. The server averages the results. A client with more data counts for more.

Data stays where it is, and models travel. Three things can go wrong on the way:

| Problem | Where it sits | Known repairs |
|---|---|---|
| Clients hold different kinds of data, so their models pull apart | Step 2 | [FedProx](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html), [SCAFFOLD](https://proceedings.mlr.press/v119/karimireddy20a.html), a better optimizer on the server such as [FedAdam](https://arxiv.org/abs/2003.00295), or a [private last layer for each client](https://arxiv.org/abs/1912.00818) |
| What a client sends reveals its data | Step 3, and the finished model | [Differential privacy](https://dl.acm.org/doi/10.1145/2976749.2978318), [secure aggregation](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/) |
| A client sends a harmful model on purpose | Step 4 | A median in place of the average, or [Krum](https://proceedings.neurips.cc/paper/2017/hash/f4b9ec30ad9f68f89b29639786cb62ef-Abstract.html), which keeps the update closest to its neighbours |

For real deployments there are frameworks. [Flower](https://flower.ai/docs/framework/) and [NVIDIA FLARE](https://nvflare.readthedocs.io/en/main/welcome.html) run the loop over a network, and [Opacus](https://opacus.ai/) adds differential privacy to PyTorch training. My lab runs all clients in one process. It is for studying the methods.

## When clients differ

One hospital sees other cases than the next, and each phone sees another language. The field calls such data Non-IID. Each client then trains towards its own best model. The average of those can be poor for everybody. This is client drift.

Two well-known repairs work inside the client:

1. **FedProx** adds a penalty for moving far from the model the server sent. It works like a rubber band.
2. **SCAFFOLD** estimates in which direction each client drifts and subtracts it. The client has to send that estimate too, so it [uploads twice as much](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/COMM_COST_REPORT.md).

### What the lab measured

The hardest setting gives each client only two of the ten digits. Every run has 50 rounds and one random seed. The numbers are the [average accuracy of the last ten rounds](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/UNIFIED_LABELSKEW_REPORT.md):

| Method | 10 clients | 100 clients |
|---|---|---|
| FedAvg | 93.2% | 92.9% |
| FedProx, strong penalty | 91.2% | 92.8% |
| SCAFFOLD | 82.5% | 95.3% |

**SCAFFOLD goes from worst to best.** Its correction rests on an average over the clients. With ten very different clients I read that average as mostly noise, so the correction pushes the wrong way. With a hundred it is a good estimate.

**More rounds did more than FedProx.** With 10 clients, FedAvg stood at [90.1% after 25 rounds](https://github.com/waynehacking8/federated-learning-lab/blob/main/results/SUMMARY.md) and at 93.2% near round 50. FedProx never passed FedAvg by a margin that matters.

With a milder mix of digits, all three methods ended within about one point of each other. So a method that wins in a paper can lose in your setting. Before you choose one, I would run plain FedAvg with your real number of clients and give it enough rounds. One seed on a small data set shows the direction. It does not settle the ranking.

## When updates leak

Keeping the data at home is not privacy yet. Somebody who sees an update can [rebuild a training image from it](https://arxiv.org/abs/2003.14053). In the lab this attack recovered a digit almost exactly. Two repairs exist, and they do different jobs.

### Differential privacy: limit what one example can reveal

DP-SGD ([Abadi et al., 2016](https://dl.acm.org/doi/10.1145/2976749.2978318)) changes each training step in two ways:

1. **Clipping.** The gradient of each example is cut to a maximum length, so no example can have a large effect.
2. **Noise.** Random noise is added to the sum, in proportion to that length.

The result is a promise with a number, called epsilon. The trained model would look almost the same if any one example were missing. A smaller epsilon is a stronger promise and needs more noise.

In the lab, [clipping and noise stopped the image attack](https://github.com/waynehacking8/federated-learning-lab#headline-results). Training with an epsilon of about 2 reached 90.6% accuracy, on evenly mixed data. Without privacy, the lab got 98.6% on the same kind of split, in fewer rounds. The epsilon comes from research code and not from a certified tool, so do not copy it for a real system.

The promise covers one example. A person with a thousand examples on their phone needs [a promise for the whole client](https://arxiv.org/abs/1710.06963), which takes a different way of clipping.

### Secure aggregation: hide the single update

With secure aggregation ([Bonawitz et al., 2017](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/)) each client adds a random mask to its update. The masks are built so that they cancel in the sum. The server learns the total and no single update.

The lab holds only the core idea of this, a small secret sharing example. The full protocol also has to survive clients that drop out in the middle.

### Why you may need both

| Who looks | Secure aggregation alone | Noise alone |
|---|---|---|
| The server, at one client's update | Sees only the sum | Sees it, with the client's noise in it |
| Anybody, at the finished model | No protection | Limited by epsilon |

Together they work better than apart. If the server sees only the sum, each client can [add a small share of the noise](https://arxiv.org/abs/2102.06387), and the shares add up to enough.

## When a client attacks

In one more test, 2 of 10 clients sent their update enlarged and with the sign reversed. FedAvg [lost more than 20 points](https://github.com/waynehacking8/federated-learning-lab#headline-results). The median and Krum stayed within 5 points of the clean result.

This repair collides with the one before. Krum has to compare single updates, and secure aggregation hides exactly those. A design has to say whom it trusts less, the server or the clients.

## Exercises

1. A hospital network trains with FedAvg. One hospital sees a very different mix of cases. What happens to the averaged model?
2. You have eight clients with very different data. A paper shows SCAFFOLD ahead of FedAvg with a hundred clients. What do you try first?
3. No raw data leaves the phones in your system. Name two ways a user's data can still come out.
4. The server is run by a company the clients do not trust, and the finished model will be public. Which repairs do you need?
5. A model trained with DP-SGD has good accuracy. Why does that not show that the privacy part works?

??? success "Answers"

    1. Its update pulls the average towards its own cases. The result can be worse for all the others, and for that hospital too.
    2. Plain FedAvg with enough rounds, then SCAFFOLD against it. In the lab, SCAFFOLD was 10 points worse with ten clients.
    3. Somebody can rebuild examples from an update. Somebody can also test the finished model for whether a certain example was in the training data.
    4. Both. Secure aggregation hides each update from the server. Differential privacy limits what the public model reveals.
    5. A bug that skips the clipping or the noise often makes accuracy better. The tests have to check the clipping and the noise directly.

## References

1. McMahan et al. [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html). AISTATS, 2017.
2. Li et al. [Federated Optimization in Heterogeneous Networks](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html). MLSys, 2020.
3. Karimireddy et al. [SCAFFOLD: Stochastic Controlled Averaging for Federated Learning](https://proceedings.mlr.press/v119/karimireddy20a.html). ICML, 2020.
4. Abadi et al. [Deep Learning with Differential Privacy](https://dl.acm.org/doi/10.1145/2976749.2978318). ACM CCS, 2016.
5. Bonawitz et al. [Practical Secure Aggregation for Privacy-Preserving Machine Learning](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/). ACM CCS, 2017.
6. [Federated Learning Lab](https://github.com/waynehacking8/federated-learning-lab), GitHub repository. Implementations, tests, and measured negative results discussed here.
7. Blanchard et al. [Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent](https://proceedings.neurips.cc/paper/2017/hash/f4b9ec30ad9f68f89b29639786cb62ef-Abstract.html). NeurIPS, 2017. The Krum paper.
8. McMahan et al. [Learning Differentially Private Recurrent Language Models](https://arxiv.org/abs/1710.06963). ICLR, 2018. Privacy for a whole client.
9. Kairouz, Liu and Steinke. [The Distributed Discrete Gaussian Mechanism for Federated Learning with Secure Aggregation](https://arxiv.org/abs/2102.06387). ICML, 2021.
10. Geiping et al. [Inverting Gradients](https://arxiv.org/abs/2003.14053). NeurIPS, 2020.
