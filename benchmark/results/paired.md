| Comparison | Correct (of 153) | Only A right / only B right | McNemar p | Confident wrong answers A vs B |
|---|---|---|---|---|
| qwen2.5-1.5b:full vs qwen2.5-1.5b:no_cls | 82 vs 78 | 8 / 4 | 0.388 | 35 vs 39 (10% fewer with A) |
| qwen2.5-1.5b:full vs qwen2.5-1.5b:no_ret | 82 vs 77 | 8 / 3 | 0.227 | 35 vs 44 (20% fewer with A) |
| qwen2.5-1.5b:full vs qwen2.5-1.5b:bare | 82 vs 73 | 15 / 6 | 0.078 | 35 vs 43 (19% fewer with A) |
| qwen2.5-3b:full vs qwen2.5-3b:no_cls | 96 vs 100 | 2 / 6 | 0.289 | 34 vs 34 (0% fewer with A) |
| qwen2.5-3b:full vs qwen2.5-3b:no_ret | 96 vs 105 | 3 / 12 | 0.035 | 34 vs 29 (17% more with A) |
| qwen2.5-3b:full vs qwen2.5-3b:bare | 96 vs 105 | 6 / 15 | 0.078 | 34 vs 32 (6% more with A) |
| gemini:full vs gemini:no_cls | 141 vs 142 | 3 / 4 | 1.000 | 7 vs 9 (22% fewer with A) |
| qwen2.5-3b:full vs qwen2.5-1.5b:full | 96 vs 82 | 24 / 10 | 0.024 | 34 vs 35 (3% fewer with A) |
| rules vs qwen2.5-3b:full | 149 vs 96 | 55 / 2 | 0.000 | 3 vs 34 (91% fewer with A) |
| gemini:full vs qwen2.5-3b:full | 141 vs 96 | 47 / 2 | 0.000 | 7 vs 34 (79% fewer with A) |
| rules vs gemini:full | 149 vs 141 | 10 / 2 | 0.039 | 3 vs 7 (57% fewer with A) |
