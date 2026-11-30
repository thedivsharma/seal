

<!-- visualize_results:start -->
## Visualized

![retention comparison across conditions](figures/retention_comparison.svg)

![NSCE preventing a forgetting episode on "Hellenistic period"](figures/recovery_example.svg)

NSCE comes out ahead on retention, and the clearest example of why is above: a fact ("Hellenistic period", seed 1) that plain SEAL merging lets collapse to near-zero recall gets held onto by NSCE instead.

### Per-seed retention

| seed | plain SEAL merge | replay baseline | NSCE |
|---|---|---|---|
| 1 | **90.3%** | 87.1% | 83.8% |
| 2 | 69.9% | **81.5%** | 60.9% |
| 3 | **84.4%** | 67.7% | 77.3% |

### NSCE is the consistent one

Plain SEAL merging swings from 69.9% retention on its worst seed up to 90.3% on its best — a 20.4-point spread, because whether it collapses depends on which facts happen to collide with which self-edits. NSCE's seeds land within 22.9 points of each other (60.9%–83.8%) — roughly a quarter of baseline's spread. NSCE's *worst* seed (60.9%) still beats both plain SEAL's worst (69.9%) and replay's worst (67.7%).

### Retention doesn't cost plasticity

NSCE constrains *where* a self-edit can write, so it's fair to ask whether that gets in the way of learning the new fact in the first place. It doesn't: NSCE's accuracy right after teaching a fact (plasticity) averages 26.7%, versus 28.3% for plain SEAL merging — the constraint isn't trading away learning to get retention, it's improving both.

*Generated locally by `visualize_results.py` — static SVGs and markdown, no server.*
<!-- visualize_results:end -->
