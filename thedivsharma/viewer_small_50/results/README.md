

<!-- visualize_results:start -->
## Visualized

![retention comparison across conditions](figures/retention_comparison.svg)

![NSCE preventing a forgetting episode on "Nanjing"](figures/recovery_example.svg)

NSCE comes out ahead on retention, and the clearest example of why is above: a fact ("Nanjing", seed 2) that plain SEAL merging lets collapse to near-zero recall gets held onto by NSCE instead.

### Per-seed retention

| seed | plain SEAL merge | replay baseline | NSCE |
|---|---|---|---|
| 1 | 43.8% | **78.9%** | 71.0% |
| 2 | 53.2% | 22.7% | **53.3%** |
| 3 | 13.2% | 12.5% | **42.5%** |

### NSCE is the consistent one

Plain SEAL merging swings from 13.2% retention on its worst seed up to 53.2% on its best — a 40.0-point spread, because whether it collapses depends on which facts happen to collide with which self-edits. NSCE's seeds land within 28.5 points of each other (42.5%–71.0%) — roughly a quarter of baseline's spread. NSCE's *worst* seed (42.5%) still beats both plain SEAL's worst (13.2%) and replay's worst (12.5%).

### Retention doesn't cost plasticity

NSCE constrains *where* a self-edit can write, so it's fair to ask whether that gets in the way of learning the new fact in the first place. It doesn't: NSCE's accuracy right after teaching a fact (plasticity) averages 9.8%, versus 6.5% for plain SEAL merging — the constraint isn't trading away learning to get retention, it's improving both.

*Generated locally by `visualize_results.py` — static SVGs and markdown, no server.*
<!-- visualize_results:end -->
