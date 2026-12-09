# Hidden States Behind Closed Doors: Modeling Dual-Radar Elder Safety with Random Processes

*How Hidden Markov Models, three dependent sensor random variables, and second-order spectral processes turn noisy bedroom radar returns into calibrated safety beliefs.*

> Based on the InvisiGuard dual-radar retirement-home deployment report • Target audience: Students of Random Processes

---

## 1. The Midnight Bed-Transfer Dilemma: Sensing Without Cameras

Imagine an older resident getting into bed late at night in a retirement-home room. Because a bedroom demands privacy, there is no continuous RGB video feed watching the bed. Instead, a compact wall-mounted enclosure houses two radio-frequency sensors: a 60 GHz Texas Instruments IWR6843 millimetre-wave (mmWave) radar and a Novelda X4 ultra-wideband (UWB) impulse radar. As the resident sits on the mattress edge and flops onto the pillow, the mmWave sparse 3D point cloud drops abruptly in height, and an existing PointNet–LSTM activity classifier integrated into the edge pipeline flashes a momentary `Falling` label. At the exact same second, the UWB radar sees its strongest reflected range bin jump across the room and loses its clean periodic breathing lock because gross body movement swamps the tiny chest-wall oscillation.

If an automated alert system treats those three clues as independent votes, it fires a middle-of-the-night fall alarm for an ordinary bed transfer. Conversely, if a developer writes rigid hand-crafted rules—such as freezing the state whenever the two radars disagree on range by more than one metre, or overriding any low posture near a chair to `Sitting`—a genuine fall next to a bedside armchair can be silently masked. This exact tension appears throughout the InvisiGuard technical report, which documents months of continuous 24/7 operation across five anonymized rooms in the Cityview and Willowbend retirement homes [1].

From the perspective of a Random Processes course, InvisiGuard is a textbook laboratory for probabilistic state estimation. We cannot directly observe the resident's true physical state; instead, that state evolves over time as a latent random process while two distinct sensors emit noisy, correlated, and sometimes missing measurements. In this post, we use InvisiGuard's documented sensor physics and deployment heuristics as a concrete case study to explore three interconnected ideas: second-order Wide-Sense Stationary (WSS) processes in UWB respiration extraction, Hidden Markov Models (HMMs) for causal filtering and retrospective smoothing, and the danger of assuming conditional independence across three dependent sensor random variables.

---

## 2. Inside the UWB Range Bin: Respiration as a Second-Order Random Process

Before we can fuse sensors at the room level, we need to understand what the Novelda X4 UWB radar actually extracts from the air. In the deployed InvisiGuard pipeline, the X4 receiver samples reflected impulse energy across discrete distance slices called range bins at a slow-time sampling rate of $f_s = 17\text{ Hz}$ [1]. After subtracting a static room background profile to suppress walls and furniture, a stationary sleeping resident produces a subtle periodic modulation in the active chest-wall range bin.

Over a quiet 30-second window (which the deployed X4 engine advances every 15 seconds), we can model the detrended slow-time signal $Z[k]$ in the resident's range bin as a discrete-time random-phase harmonic process corrupted by additive zero-mean clutter noise $W[k]$:

$$Z[k] = A\cos\left(\frac{2\pi f_b k}{f_s} + \Theta\right) + W[k], \qquad \Theta \sim \text{Unif}[0, 2\pi)$$

Here $A > 0$ is the chest-wall displacement amplitude, $f_b$ is the resident's breathing frequency in Hz, and $\Theta$ is a random initial phase independent of the noise process $W[k]$, representing the arbitrary instant at which the 30-second observation window begins. Let us check the second-order statistics of $Z[k]$. Because $\Theta$ is uniformly distributed over $[0, 2\pi)$ and $\mathbb{E}[W[k]] = 0$, the ensemble mean is constant and zero: $\mathbb{E}[Z[k]] = 0$ for all $k$. Computing the autocorrelation function $R_{ZZ}[k + m, k] = \mathbb{E}[Z[k + m]Z[k]]$ via the cosine product-to-sum identity causes the double-frequency term in $(4\pi f_b k / f_s + 2\Theta)$ to average to zero, leaving a function of lag $m$ alone:

$$R_{ZZ}[m] = \frac{A^2}{2}\cos\left(\frac{2\pi f_b m}{f_s}\right) + R_{WW}[m]$$

$$S_{ZZ}(f) = \frac{A^2}{4}\left[\delta(f - f_b) + \delta(f + f_b)\right] + S_{WW}(f), \qquad |f| \le \frac{f_s}{2}$$

Because its mean is constant and its autocorrelation depends solely on the lag $m$, $Z[k]$ is locally Wide-Sense Stationary (WSS) during quiet rest. By the discrete-time Wiener–Khinchin theorem, transforming $R_{ZZ}[m]$ onto the fundamental Nyquist interval $[-f_s/2, f_s/2]$ (here $\pm 8.5\text{ Hz}$, well above physiological breathing frequencies) yields the Power Spectral Density (PSD) $S_{ZZ}(f)$, which concentrates signal power into sharp spectral lines at $\pm f_b$ [4]. This second-order structure explains the exact two-stage validation implemented in InvisiGuard's Novelda X4 code: first, the pipeline isolates candidate range bins whose PSD energy falls within the physiological breathing band $[0.15, 0.50]\text{ Hz}$ (corresponding to $9\text{--}30$ breaths per minute); second, it computes the empirical autocorrelation across lags to verify genuine periodicity rather than broadband noise [1].

Why does that autocorrelation gate fail when the resident moves? Macroscopic limb or torso motion injects high-energy, non-periodic transients into $W[k]$, violating stationarity and causing broadband spectral leakage across $[0.15, 0.50]\text{ Hz}$. Quiet breathing exhibits a clean decaying cosine oscillation in its sample autocorrelation, whereas abrupt movement destroys periodicity and triggers an autocorrelation rejection—a physical clue we will exploit inside our probabilistic sensor model.

---

## 3. Formulating Resident State as a Hidden Markov Model

Now let us step back from a single 30-second window and model the resident's physical activity over an entire night. Let $n \in \{0, 1, 2, \dots\}$ index discrete decision epochs spaced $\Delta t = 5$ seconds apart, matching a typical fused telemetry cycle. At each epoch $n$, the resident occupies one latent state $X_n$ in the finite state space $\mathcal{S} = \{\mathsf{U}, \mathsf{B}, \mathsf{F}\}$, where $\mathsf{U}$ denotes ordinary upright or seated activity (walking, standing, or sitting in a chair), $\mathsf{B}$ denotes settled bed rest, and $\mathsf{F}$ denotes an active fall or man-down event on the floor.

In a Hidden Markov Model, we specify a bivariate discrete-time stochastic process $\{(X_n, O_n) : n \ge 0\}$ governed by two conditional independence assumptions [2, 3]. First, the hidden state sequence $\{X_n\}$ forms a time-homogeneous, first-order Markov chain: given the present state $X_{n-1}$, the next state $X_n$ is conditionally independent of the entire earlier state and observation history. Second, given the current hidden state $X_n$, the current observation vector $O_n$ is conditionally independent of all other states and past observations. Crucially, while the latent chain $\{X_n\}$ is Markovian, the observed sensor stream $\{O_n\}$ is *not* a Markov process: marginalizing out the hidden state path creates statistical dependence across arbitrary lags of $O_{1:n}$, which is precisely why maintaining a recursive belief distribution over $X_n$ outperforms stateless frame-by-frame classifiers.

$$p_{ij} = P(X_n = j \mid X_{n-1} = i), \qquad P^{(m)} = P^m, \qquad \pi = \pi P$$

Table 1 defines an illustrative transition probability matrix $P = [p_{ij}]$ for our $\Delta t = 5\text{ s}$ epoch. Notice two physical structural choices. Every row sums to one, making $P$ row-stochastic. Furthermore, $p_{\mathsf{F}\mathsf{B}} = 0$ because a resident who has fallen onto the floor cannot teleport directly into bed rest without first passing through upright or assisted recovery $\mathsf{U}$. By the Chapman–Kolmogorov equations, the $m$-step transition probabilities are given by the matrix power $P^m$ [5]. Because every state can reach every other state in at most two steps ($\mathsf{F} \to \mathsf{U} \to \mathsf{B}$) and self-transitions $p_{ii} > 0$ make every state aperiodic, this finite-state Markov chain is irreducible, aperiodic, and therefore ergodic. Solving $\pi = \pi P$ yields a unique stationary distribution $\pi \approx [0.3314, 0.6628, 0.0058]$. In practice, the small transition hazards into $\mathsf{F}$ ($0.0005$ and $0.0001$ per 5-second step) act as risk-calibrated alert priors so the filter remains responsive to sudden falls without waiting hours for evidence to accumulate.

| Current State $X_{n-1}$ | Next: Upright/Seated ($\mathsf{U}$) | Next: Bed Rest ($\mathsf{B}$) | Next: Fall ($\mathsf{F}$) |
| :--- | :---: | :---: | :---: |
| Upright / Seated ($\mathsf{U}$) | 0.9595 | 0.0400 | 0.0005 |
| Bed Rest ($\mathsf{B}$) | 0.0199 | 0.9800 | 0.0001 |
| Fall / Man-Down ($\mathsf{F}$) | 0.0400 | 0.0000 | 0.9600 |

*Table 1: Time-homogeneous transition probability matrix $P$ for $\Delta t = 5\text{ s}$ epochs.*

---

## 4. Three Dependent Random Variables: When Two Radars Share One Physical Cause

Suppose that at epoch $n = 0$, the resident is standing beside the bed, so our filtered belief is $b_0 = [0.9000, 0.1000, 0.0000]$. Multiplying by the transition matrix $P$ gives the one-step prior prediction before seeing any new radar frames: $b_1^- = b_0 P = [0.86554, 0.13400, 0.00046]$. Notice that a fall before observing epoch $n = 1$ has a tiny prior probability of just $0.046\%$.

Now, at epoch $n = 1$, we observe three binary sensor random variables simultaneously: $O_1 = (M_1, U_1, Q_1)$. Here $M_1 = 1$ indicates that the TI mmWave PointNet–LSTM classifier flags a rapid vertical descent (`Falling`); $U_1 = 1$ indicates that the Novelda X4 active range bin shifts abruptly by more than $0.8\text{ m}$; and $Q_1 = 1$ indicates that the X4 autocorrelation breathing gate fails because broadband motion energy corrupts the $0.15\text{--}0.50\text{ Hz}$ spectrum. All three flags fire together: $O_1 = (1, 1, 1)$.

It is tempting—and dangerously wrong—to assume that because the TI mmWave chip and the Novelda UWB chip sit on separate circuit boards, their outputs are conditionally independent given the coarse state $X_1$. In reality, our coarse state $\mathsf{B}$ (bed rest) encompasses both lying quietly and flopping briskly onto a mattress. Conditioning on $M_1 = 1$ tells us that *an abrupt descent just occurred*, even if the true state is $\mathsf{U}$ or $\mathsf{B}$. Once an abrupt movement occurs, a UWB range-bin jump ($U_1 = 1$) and a breathing-band autocorrelation dropout ($Q_1 = 1$) become dramatically more likely than their unconditional state averages! To compute the exact joint emission likelihood $\ell_j(o_1) = P(M_1 = 1, U_1 = 1, Q_1 = 1 \mid X_1 = j)$, we must apply the probability chain rule:

$$\ell_j(1, 1, 1) = P(M_1 = 1 \mid X_1 = j)\, P(U_1 = 1 \mid M_1 = 1, X_1 = j)\, P(Q_1 = 1 \mid M_1 = 1, U_1 = 1, X_1 = j)$$

| Random Variable Factor (at $n = 1$) | Given $\mathsf{U}$ | Given $\mathsf{B}$ | Given $\mathsf{F}$ |
| :--- | :---: | :---: | :---: |
| mmWave descent flag, $P(M_1 = 1 \mid X_1)$ | 0.0200 | 0.0600 | 0.8500 |
| Marginal UWB range jump, $P(U_1 = 1 \mid X_1)$ | 0.0800 | 0.1200 | 0.8000 |
| Marginal UWB ACF dropout, $P(Q_1 = 1 \mid X_1)$ | 0.2500 | 0.2000 | 0.9000 |
| **Naive product (if cond. indep. assumed)** | **0.00040** | **0.00144** | **0.61200** |
| Conditional UWB jump, $P(U_1 = 1 \mid M_1 = 1, X_1)$ | 0.4000 | 0.6000 | 0.8200 |
| Conditional ACF dropout, $P(Q_1 = 1 \mid M_1 = 1, U_1 = 1, X_1)$ | 0.7500 | 0.8000 | 0.9200 |
| **Exact joint likelihood $\ell_j(1, 1, 1)$** | **0.00600** | **0.02880** | **0.64124** |

*Table 2: Marginal versus conditional factorizations for the three dependent sensor random variables $(M_1, U_1, Q_1)$.*

Under naive conditional independence, multiplying the three marginal probabilities in each column yields likelihoods of $0.00040$ for $\mathsf{U}$, $0.00144$ for $\mathsf{B}$, and $0.61200$ for $\mathsf{F}$. Applying Bayes' rule with prior $b_1^- = [0.86554, 0.13400, 0.00046]$ produces a naive fall posterior of $34.30\%$—high enough to trigger an immediate false alarm! Why did that happen? Because the naive model treated three correlated symptoms of a single brisk bed transfer as three independent miracles.

When we instead use the exact chain-rule factorization, the bed-entry likelihood rises twenty-fold from $0.00144$ to $0.02880$, and the upright likelihood rises fifteen-fold to $0.00600$. Multiplying by the same prior $b_1^-$ and normalizing yields $b_1 \approx [0.5556, 0.4129, 0.0316]$. The fall probability rises from $0.046\%$ to $3.16\%$—appropriately raising suspicion without hallucinating a confirmed emergency from one ambiguous 5-second transition.

---

## 5. Real-Time Bayesian Filtering vs. Deterministic Heuristics

In a real-time monitoring system, the edge mini-PC must update its belief causally at every 5-second epoch using only observations received up to time $n$. The HMM forward filter executes two crisp steps at every tick: first, a prediction step using the law of total probability across the Markov transition matrix $P$; second, a measurement update multiplying by the joint emission likelihood $\ell_j(o_n)$ and normalizing across the three states:

$$b_n^-(j) = \sum_{i \in \mathcal{S}} b_{n-1}(i)\, p_{ij}, \qquad b_n(j) = \frac{\ell_j(o_n)\, b_n^-(j)}{\sum_{k \in \mathcal{S}} \ell_k(o_n)\, b_n^-(k)}$$

Let us trace how this forward filter resolves two real-world scenarios that break deterministic rules in the InvisiGuard report [1]. Starting from our guarded epoch-1 belief $b_1 = [0.5556, 0.4129, 0.0316]$, the prediction for epoch $n = 2$ is $b_2^- = b_1 P \approx [0.5426, 0.4268, 0.0306]$. Now consider two diverging branches over epochs $n = 2$ and $n = 3$.

**Branch A (Routine Bed Transfer):** At epoch $n = 2$ (5 seconds later), the TI point cloud settles into a stationary low cluster directly over the mapped bed centroid, and the TI and UWB range estimates converge within $0.3\text{ m}$. That observation $o_2$ carries likelihoods $\ell(o_2) = [0.03, 0.82, 0.08]$. Bayes' update immediately shifts the filtered posterior to $b_2^{\text{bed}} \approx [0.0441, 0.9492, 0.0066]$—nearly $95\%$ bed rest. By epoch $n = 3$, the UWB 30-second autocorrelation window locks onto a steady $15\text{ BPM}$ respiration rhythm at the bed anchor ($\ell(o_3) = [0.02, 0.90, 0.04]$), driving the filtered posterior to $b_3^{\text{bed}} \approx [0.0015, 0.9982, 0.0003]$. The $3.16\%$ fall suspicion vanishes cleanly within ten seconds.

**Branch B (True Fall Beside a Chair):** Chapter 8 of the InvisiGuard report highlights a subtle hazard of deterministic furniture rules: if a resident collapses right next to an armchair, a hard spatial rule can override `LayFloor-Stationary` into `Sitting`, hiding a genuine emergency [1]. In our probabilistic filter, proximity to a chair is treated as a soft prior rather than a veto. Suppose at epochs $n = 2$ and $n = 3$ the point cloud remains motionless at floor height off the bed, yielding sustained floor-immobility likelihoods $\ell(o_2') = \ell(o_3') = [0.02, 0.03, 0.85]$. At $n = 2$, the fall posterior jumps to $b_2^{\text{fall}} \approx [0.2184, 0.2578, 0.5238]$ ($52.38\%$); by $n = 3$, just ten seconds after impact, it reaches $b_3^{\text{fall}} \approx [0.0107, 0.0178, 0.9715]$ ($97.15\%$), crossing an operational alert threshold and dispatching a high-QoS MQTT fall message.

The same probabilistic principle fixes InvisiGuard's *ghost-target freeze*. In the deployed code, if $|d_{\text{TI}} - d_{\text{UWB}}| > 1.0\text{ m}$, the system marks a multipath ghost target and freezes the previous activity label—which risks locking the system on `Sitting` if a real fall happens simultaneously with a wall reflection [1]. By introducing a latent multipath indicator or inflating the observation variance when the two ranges disagree, a ghost event simply flattens the likelihood ratio across states: the filter holds uncertainty honestly and lets subsequent consistent frames break the tie.

---

## 6. Looking Backward: Forward–Backward Smoothing, Viterbi Decoding, and the Cityview Case Study

Real-time alerting is strictly causal: at 2:00:05 AM, the edge computer only knows $O_{1:n}$. When an engineer inspects daily CSV logs the next morning, however, the full sequence $O_{1:T}$ is already on disk. This opens the door to *non-causal smoothing*, which computes the posterior marginal $\gamma_n(j) = P(X_n = j \mid O_{1:T})$ by combining our forward filtered belief $b_n(j)$ with a backward likelihood message $\beta_n(j) = P(O_{n+1:T} \mid X_n = j)$ (because $b_n(j) = \alpha_n(j) / P(O_{1:n})$ scales the joint forward variable $\alpha_n(j) = P(X_n = j, O_{1:n})$ by a state-independent factor, the scaling constant cancels upon normalization) [3]:

$$\beta_n(i) = \sum_{j \in \mathcal{S}} p_{ij}\, \ell_j(o_{n+1})\, \beta_{n+1}(j), \qquad \beta_T(i) = 1$$

$$\gamma_n(i) = \frac{b_n(i)\, \beta_n(i)}{\sum_{k \in \mathcal{S}} b_n(k)\, \beta_n(k)}$$

Let us run this backward pass on Branch A (our routine bed transfer) from $T = 3$ back to $n = 1$. Setting $\beta_3 = [1, 1, 1]^\top$ and propagating through $P$ and $\ell(o_3), \ell(o_2)$, the smoothed posterior at epoch $n = 1$ becomes $\gamma_1 \approx [0.0548, 0.9449, 0.0003]$. Retrospectively, the $3.16\%$ fall suspicion at $n = 1$ collapses to $0.03\%$, and the probability that the resident had already entered state $\mathsf{B}$ rises from $41.29\%$ to $94.49\%$!

It is worth distinguishing two retrospective goals that students often conflate. Forward–Backward smoothing produces the *Maximum Posterior Marginal* (MPM) state at each individual epoch $n$, whereas the *Viterbi algorithm* finds the single most likely joint trajectory $\arg\max_{x_{1:T}} P(X_{1:T} = x_{1:T} \mid O_{1:T})$ via dynamic programming [3]. Because our transition matrix forbids direct floor-to-bed jumps ($p_{\mathsf{F}\mathsf{B}} = 0$), Viterbi guarantees a physically valid state path with zero impossible jumps, whereas pointwise MPM smoothing could occasionally stitch together individually likely states across an impossible transition.

Retrospective smoothing also connects directly to InvisiGuard's longitudinal evidence. Chapter 9 of the report documents an anonymized incident at Cityview Retirement Home—anchored externally by a hospitalization reported by the resident's son-in-law—where earlier nights showed a stable breathing baseline near 20 breaths per minute, followed by an elevated overnight baseline, erratic clusters, and an acute spike before emergency intervention [1]. Crucially, the report emphasizes that this observation is hypothesis-generating engineering evidence rather than clinical validation or diagnosis. In stochastic-process terms, multi-night respiration monitoring illustrates *non-stationary parameter drift*: rather than keeping emission distributions fixed forever, future longitudinal models can smooth latent physiological baselines across nights and flag statistically meaningful departures from a resident's personalized stationary distribution.

---

## 7. When Memorylessness Breaks: Overlapping Windows, Informative Missingness, and Semi-Markov Dwell Times

Applying an HMM to real edge software immediately exposes three textbook assumptions that hardware pipelines violate:

- **Overlapping Sliding Windows:** Both sensors output overlapping windows. Novelda X4 computes breathing over a 30-second window stepped every 15 seconds ($50\%$ raw-sample overlap), while the TI PointNet–LSTM processes a 40-frame window stepped every 10 frames ($75\%$ overlap) [1]. Because consecutive emissions share raw radar samples, $O_n$ and $O_{n+1}$ are not conditionally independent given $X_n$ and $X_{n+1}$. Feeding overlapping outputs into a naive HMM double-counts the same physical evidence. Practical remedies include subsampling slow vital signs to non-overlapping epochs or explicitly adding an autoregressive correlation term between adjacent window residuals.
- **Informative Missingness (MCAR vs. MNAR):** Not all missing data are equal. When retirement-home Wi-Fi drops and `EnhancedMQTTClient` buffers telemetry to `message_buffer.json`, or when a Windows USB COM port resets, the dropout mechanism is *Missing Completely at Random* (MCAR) with respect to the resident's posture—so the filter simply propagates the prediction step $b_n^-$ without a measurement update [1]. By contrast, when the UWB autocorrelation gate rejects a breathing estimate during abrupt movement ($Q_n = 1$), that missingness is *Missing Not at Random* (MNAR): the absence of a BPM number carries positive evidence of motion or transition!
- **Geometric Sojourn Times vs. Hidden Semi-Markov Models (HSMMs):** In a standard time-homogeneous HMM, the sojourn (dwell) time $D_i$ spent consecutively in state $i$ follows a geometric distribution $P(D_i = k) = p_{ii}^{k-1}(1 - p_{ii})$ with mean $\mathbb{E}[D_i] = 1 / (1 - p_{ii})$. For our fall state $\mathsf{F}$ with $p_{\mathsf{F}\mathsf{F}} = 0.96$, the implied mean dwell time is 25 epochs (125 seconds), and the hazard of leaving is memoryless. Real sleep and real recovery are not memoryless: the probability of waking up rises after seven hours in bed, and InvisiGuard's Chapter 8 design proposes replacing a permanent manual fall latch with an automatic clear after 60 seconds of strong, sustained walking [1]. Modeling explicit duration distributions $p_i(d)$ upgrades the HMM to a *Hidden Semi-Markov Model* (HSMM), matching both physiology and safety-alert ergonomics.

---

## 8. Evaluating Probabilistic Detectors Under Extreme Class Imbalance

Suppose we replace InvisiGuard's deterministic rules with the calibrated HMM above. How should we evaluate whether it actually works in a retirement home? In 24/7 monitoring, true falls are extraordinarily rare—far rarer than $0.1\%$ of 5-second epochs. Under extreme class imbalance, window-level accuracy is nearly useless: a broken classifier that always predicts "no fall" achieves $99.99\%$ accuracy while missing every emergency.

Instead, a rigorous evaluation must measure three quantities on *room-level or session-level* holdout splits (never random splits of overlapping sliding windows, which leak near-identical frames across train and test sets) [1]:

- **Event-Level Sensitivity and Detection Latency:** What fraction of true falls cross the alert threshold, and how many seconds elapse between impact and MQTT dispatch?
- **False Alerts per Monitored Room-Day:** Caregivers experience alert fatigue from nuisance alarms, so operational false-positive rate per 24-hour room-day matters far more than per-window specificity.
- **Probability Calibration:** When the filter outputs $P(X_n = \mathsf{F} \mid O_{1:n}) \approx 0.10$ across many episodes, roughly $10\%$ of those episodes should actually be falls—verifiable via reliability diagrams and Brier scores.

Finally, real rooms are not always single-occupancy. When a caregiver, nurse, or family visitor enters, InvisiGuard's privacy-aware "digital curtain" concept aims to pause or adapt monitoring [1]. Here the Novelda X7 development branch points toward the next stochastic generalization: pairing dual-receiver baseband frames by timestamp and converting phase differences into Angle of Arrival (AoA) estimates, turning our single-resident Markov chain into a multi-target Bayesian tracking problem that can separate a visitor walking near the door from a resident resting in bed.

---

## 9. Takeaways for Random Processes Students

InvisiGuard's field deployment demonstrates that the hardest part of applied stochastic modeling is rarely memorizing Bayes' theorem—it is respecting the physical coupling inside your observation vector. Modeling $(M_n, U_n, Q_n)$ as three conditionally independent clues turned a routine 5-second bed transfer into a $34.30\%$ fall scare, whereas accounting for their shared physical cause via the chain rule kept belief at a sensible $3.16\%$ until subsequent epochs settled the question. Together, WSS autocorrelation analysis, causal forward filtering, backward smoothing, and semi-Markov dwell modeling form a unified probabilistic toolkit for turning noisy, real-world radar streams into trustworthy, privacy-preserving safety decisions.

---

## References

1. C. Zhao (supervised by M. Bolic), *Continuous Contactless Monitoring for Elder Safety: A Multi-Sensor UWB and TI mmWave Radar System for Vital Signs, Fall Detection, Activity Recognition, and Field Deployment*, InvisiGuard R&D Technical Report, July 2026.
2. L. E. Baum and T. Petrie, "Statistical Inference for Probabilistic Functions of Finite State Markov Chains," *The Annals of Mathematical Statistics*, vol. 37, no. 6, pp. 1554–1563, 1966.
3. L. R. Rabiner, "A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition," *Proceedings of the IEEE*, vol. 77, no. 2, pp. 257–286, Feb. 1989.
4. A. Papoulis and S. U. Pillai, *Probability, Random Variables, and Stochastic Processes*, 4th ed. New York: McGraw-Hill, 2002.
5. R. G. Gallager, *Stochastic Processes: Theory for Applications*. Cambridge University Press, 2013.
6. S. Ahmed and S. H. Cho, "Machine Learning for Healthcare Radars: Recent Progresses in Human Vital Sign Measurement and Activity Recognition," *IEEE Communications Surveys & Tutorials*, vol. 26, no. 1, pp. 461–495, 2024.
