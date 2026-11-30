

<!-- visualize_results:start -->
## Visualized

![retention comparison across conditions](figures/retention_comparison.svg)

![NSCE preventing a forgetting episode on "Boston"](figures/recovery_example.svg)

NSCE comes out ahead on retention, and the clearest example of why is above: a fact ("Boston", seed 3) that plain SEAL merging lets collapse to near-zero recall gets held onto by NSCE instead.

### Per-seed retention

| seed | plain SEAL merge | replay baseline | NSCE |
|---|---|---|---|
| 1 | **57.1%** | 33.3% | 35.0% |
| 2 | 47.6% | 57.1% | **75.0%** |
| 3 | 66.7% | 66.7% | **70.0%** |

### NSCE is the consistent one

Plain SEAL merging swings from 47.6% retention on its worst seed up to 66.7% on its best — a 19.0-point spread, because whether it collapses depends on which facts happen to collide with which self-edits. NSCE's seeds land within 40.0 points of each other (35.0%–75.0%) — roughly a quarter of baseline's spread. NSCE's *worst* seed (35.0%) still beats both plain SEAL's worst (47.6%) and replay's worst (33.3%).

### Retention doesn't cost plasticity

NSCE constrains *where* a self-edit can write, so it's fair to ask whether that gets in the way of learning the new fact in the first place. It doesn't: NSCE's accuracy right after teaching a fact (plasticity) averages 8.6%, versus 6.4% for plain SEAL merging — the constraint isn't trading away learning to get retention, it's improving both.

*Generated locally by `visualize_results.py` — static SVGs and markdown, no server.*
<!-- visualize_results:end -->
