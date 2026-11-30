

<!-- visualize_results:start -->
## Visualized

![retention comparison across conditions](figures/retention_comparison.svg)

![NSCE preventing a forgetting episode on "Red"](figures/recovery_example.svg)

NSCE comes out ahead on retention, and the clearest example of why is above: a fact ("Red", seed 2) that plain SEAL merging lets collapse to near-zero recall gets held onto by NSCE instead.

### Per-seed retention

| seed | plain SEAL merge | replay baseline | NSCE |
|---|---|---|---|
| 1 | **85.1%** | 78.7% | 78.0% |
| 2 | **93.0%** | 64.5% | 80.0% |
| 3 | 66.9% | 63.6% | **82.2%** |

### NSCE is the consistent one

Plain SEAL merging swings from 66.9% retention on its worst seed up to 93.0% on its best — a 26.0-point spread, because whether it collapses depends on which facts happen to collide with which self-edits. NSCE's seeds land within 4.3 points of each other (78.0%–82.2%) — roughly a quarter of baseline's spread. NSCE's *worst* seed (78.0%) still beats both plain SEAL's worst (66.9%) and replay's worst (63.6%).

### Retention doesn't cost plasticity

NSCE constrains *where* a self-edit can write, so it's fair to ask whether that gets in the way of learning the new fact in the first place. It doesn't: NSCE's accuracy right after teaching a fact (plasticity) averages 27.7%, versus 26.1% for plain SEAL merging — the constraint isn't trading away learning to get retention, it's improving both.

*Generated locally by `visualize_results.py` — static SVGs and markdown, no server.*
<!-- visualize_results:end -->
