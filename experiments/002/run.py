"""
2026/11/12 Tim Thursday meeting and 11/15 Fulvio
- Changed bacteria speed, petri dish size.
- Added LIF neuron
TODO: add a predator? add a population mechanism?
- Debug population, LIF steady state, FN initiation

- Tuning
"""
from utils import configs, experiments

lif_config = configs.LeakyIntegrateFire(
    k1=7,
    k2=20
)

fn_config = configs.FitzhughNagumo(tau_v=0.0025, tau_w=0.25, m=2.7373053, k=12,
                                         w0=0.09100281, perturb=False)
if_cfg = configs.InterfaceConfig(random=True, speed_um_per_s=25, angle_rad_per_s=20, cross_talk=False)

def test_lif_neuron_works():
    """Run the LIF neuron test."""
    fig, _ = experiments.test_neuron_works(lif_config)
    fig.show()

def demo_lif_behavior():
    """Print:
    - LIF neuron spike duration
    - LIF neuron config
    """
    experiments.demo_neuron_behavior(lif_config)


def test_lif_pop_chemotaxis_works():
    experiments.test_pop_chemotaxis_works(lif_config, if_cfg)

def test_fn_pop_chemotaxis_works():
    experiments.test_pop_chemotaxis_works(fn_config, if_cfg)

def main():
    # test_lif_neuron_works()
    test_lif_pop_chemotaxis_works()
    # test_fn_pop_chemotaxis_works()


if __name__ == "__main__":
    main()
