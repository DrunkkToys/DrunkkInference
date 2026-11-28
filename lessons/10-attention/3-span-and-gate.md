# Step 3: the span and the gate, in one model

**After step 2.** Lesson 7 gave you the `psr` span. Steps 1 and 2 gave you the gate. This step
puts both in **one** 8M model and checks whether it beats each change alone. It doesn't, not yet.

First, what the span is and isn't. In `psr` the model doesn't think. The harness pastes two things
into the span before the model writes a token: the signature, copied from the prompt, and the code
of a similar training task. The model reads them. Nobody reasons.

**You learn:** why one small model keeps trading HumanEval for MBPP, and how to read that trade in
asserts instead of tasks. **Time:** about 20 minutes to read. Redoing it is one training, `psr` with
the gate on layer 0 at 6 epochs: about 7 hours.

## The bar

Lesson 7's `psr` at seed 42 scores 14 HumanEval and 56 MBPP. The bar: more than 16 on HumanEval and
more than 59 on MBPP, in the same run, with one model of the same size. Nothing else counts.

## The seesaw

The runs that came closest, one model each, seed 42:

| run | HumanEval | MBPP |
|---|:-:|:-:|
| `psr` + gate on layer 0 | **18** | 49 |
| `psr`, 6 epochs | 10 | **65** |
| `psr` + gate on layers 1 to 5 | 13 | 60 |
| `psr` | 14 | 56 |

Every time one goes up, the other goes down. You saw it in step 2.

Task counts hide it, though. A HumanEval task passes only if about 7 hidden asserts all pass. An
MBPP task needs 3. So count asserts instead: for each run, the hidden HumanEval asserts it passes
(of 1,073) and the MBPP asserts (of 1,500). Over the first 10 runs I scored on `psr`'s data:

- Spearman between the two: **−0.90** (p = 0.0003).
- The sum stays between **469 and 529**. Every one of the 10.

That's a budget. Every recipe spends the same room somewhere else.

## One model, both changes

The gate on layer 0 (HumanEval's side) and 6 epochs (MBPP's side), in one model.

My prediction, written before the run: against `psr` at 6 epochs, HumanEval up, MBPP down.

| | HumanEval | MBPP | asserts (HE hidden + MBPP) |
|---|:-:|:-:|:-:|
| `psr`, 6 epochs | 10 | 65 | 498 |
| `psr` + gate on layer 0, 6 epochs | 13 | **76** | **605** |

Wrong on MBPP: it went up, not down. 605 asserts is above the 529 of the first 10 runs. But
HumanEval stays at 13, under the bar. It gets almost as many hidden HumanEval asserts right as the
HumanEval winner (293 against 295), spread over more tasks: 82 tasks where it passes some asserts
and fails others. One seed.

## The other seeds

The two single changes, at more seeds:

| seed | gate on layer 0 | 6 epochs |
|:-:|:-:|:-:|
| 42 | 18 / 49 | 10 / 65 |
| 7 | 12 / 58 | **19 / 66** |
| 14 | 13 / 46 | 16 / 67 |
| 21 | 11 / 57 | — |

HumanEval / MBPP. One run clears both bars: `psr` at 6 epochs, seed 7. The same recipe at seed 14
misses HumanEval by one task. One seed out of two is not a result.

## Where it stands

No single 8M model in this course clears both bars at every seed. The goal is open. The
next run is the one in the table above, both changes in one model, at a second seed.

## Run it

Pack `psr` first if you haven't ([lesson 7](../07-think-span/README.md#your-experiment-psr)). Then:

```bash
uv run python -m theog.train --packed data/packed_psr --out runs/psr-gate1-6ep --preset laptop --epochs 6 \
    --batch-size 16 --accum 1 --lr 1e-3 --eval-every 1000 --eval-windows 200 --log-every 500 \
    --attn gate=1,gatemask=1
uv run python -m theog.evaluate --ckpt runs/psr-gate1-6ep/final.pt --tokenizer data/tokenizer.json \
    --design psr --dataset humaneval --out results/
uv run python -m theog.evaluate --ckpt runs/psr-gate1-6ep/final.pt --tokenizer data/tokenizer.json \
    --design psr --dataset mbpp500 --out results/
```

`gatemask=1` keeps the gate on layer 0 only (one bit per layer). Add `--seed 7` for a second seed.
Write your prediction before it runs.

## Try it

1. The combined model passes 293 hidden HumanEval asserts and 13 tasks. The HumanEval winner passes
   295 and 18. What does that tell you about where the combined model fails?
2. Why count asserts at all, when the bar is in tasks?
3. `psr` at 6 epochs cleared both bars at seed 7 and missed at seed 14. What would make you call it
   a result?

<details><summary>Answers</summary>

1. It's not short of right asserts. It spreads them: many tasks with some asserts passing, fewer
   with all of them. A task only counts when every assert passes.
2. Tasks are all-or-nothing, so they hide how close a run is. Asserts show the trade between the
   benchmarks: −0.90 over 10 runs. In tasks it looks like noise.
3. Lesson 6 and 7's rule: the same direction at more seeds, and a paired test against `psr` that
   passes when the seeds are pooled. Two seeds, one miss, isn't that.

</details>

That's the course. What's still open is in
[lesson 9's last section](../09-publish/README.md#where-to-go-from-here). Back to the
[start](../../README.md).
