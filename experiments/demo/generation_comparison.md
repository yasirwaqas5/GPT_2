# Generation Strategy Comparison

**Prompt:** `The future of`

**Checkpoint:** `D:\Mini-GPT2\experiments\demo\checkpoints\best.pt`

| Strategy | Determinism | Output preview |
| --- | --- | --- |
| Greedy | deterministic | The future of surprises fortnight fortnight fortnight fortnight fortnight fortnight fortnight fortnight fortnight |
| Top-K (k=50) | stochastic | The future of modify Ez dorsalgoodCard jumped336 Jill LIFE go |
| Top-P (p=0.9) | stochastic | The future ofagihell happened league Legal computersEnjoyierrez attributes homosexual |
| Temperature 0.2 | stochastic | The future ofagihell and league Legal computersRemote finest attributes homosexual |
| Temperature 1.5 | stochastic | The future of Ninahell hp league Legal computersEnjoyierrez attributes homosexual |

## Full outputs

### Greedy

```
The future of surprises fortnight fortnight fortnight fortnight fortnight fortnight fortnight fortnight fortnight
```

### Top-K (k=50)

```
The future of modify Ez dorsalgoodCard jumped336 Jill LIFE go
```

### Top-P (p=0.9)

```
The future ofagihell happened league Legal computersEnjoyierrez attributes homosexual
```

### Temperature 0.2

```
The future ofagihell and league Legal computersRemote finest attributes homosexual
```

### Temperature 1.5

```
The future of Ninahell hp league Legal computersEnjoyierrez attributes homosexual
```

## How the strategies differ
- **Determinism:** Greedy always picks the highest-probability token, so it produces the same text every run. Sampling strategies are stochastic and only reproducible when the RNG seed is fixed.
- **Diversity:** Top-K and Top-P restrict sampling to a plausible subset, balancing variety against coherence. Greedy has zero diversity; high-temperature sampling has the most.
- **Repetition:** Greedy and low temperatures often fall into repetitive loops. Top-K / Top-P and higher temperatures break out of loops by keeping alternative tokens in play.
- **Creativity:** Nucleus (Top-P) sampling tends to read as the most 'creative-yet-coherent' because the candidate set adapts to the model's confidence. Temperature 1.5 is more surprising but less coherent.
- **Randomness:** Temperature scales how flat the distribution is before sampling: 0.2 is nearly greedy, 1.0 is the model's raw distribution, and 1.5 injects substantial randomness.
