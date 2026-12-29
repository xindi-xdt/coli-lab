import json
from dataclasses import asdict, dataclass
from pathlib import Path


def save_configs(output_path, **named_configs):
    """Save named dataclass configurations as readable JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config_data = {
        name: asdict(config)
        for name, config in named_configs.items()
    }
    output_path.write_text(
        json.dumps(config_data, indent=2) + '\n',
        encoding='utf-8',
    )
    return output_path


@dataclass(kw_only=True)
class MotorConfig:
    n: int = 1


@dataclass(kw_only=True)
class FitzhughNagumo(MotorConfig):
    name = 'FN'
    tau_v: float
    tau_w: float
    m: float
    k: float
    w0: float
    perturb: bool = False


@dataclass(kw_only=True)
class FixedLIF(MotorConfig):
    k: float
    threshold: float
    dur_fire: float
    reset: float


@dataclass(kw_only=True)
class LeakyIntegrateFire(MotorConfig):
    name = 'LIF'
    k1: float
    k2: float
    reset: float = -2
    v_threshold: float = 0
    v_eqm: float = -1
    vs_threshold: float = 0.05
    # i_syn: float= 0


@dataclass(kw_only=True)
class TimeConfig:
    t: float = 10
    dt: float = 0.001
    unit: str = "s"
    # dt_record: float=0.001


@dataclass(kw_only=True)
class OptimizerConfig:
    N: int

class AdaptiveIntegrateFire(OptimizerConfig):
    c: float = 1
    m: int = 6
    i_st: float = 0.5
    k1: float = 1.85
    k2: float = 25
    v_reset: float = -2
    v_th: float = 0
    v_eqm: float = 0.33
    vs_th: float = 0.05

@dataclass(kw_only=True)
class AIF1(AdaptiveIntegrateFire):
    pass


@dataclass(kw_only=True)
class AIF2(AdaptiveIntegrateFire):
    pass


@dataclass(kw_only=True)
class AIF3(AdaptiveIntegrateFire):
    pass


@dataclass(kw_only=True)
class BacteriaConfig(OptimizerConfig):
    c: float
    n: int
    i_st: float


@dataclass(kw_only=True)
class GradientDescent(OptimizerConfig):
    lr: float
    d_step: float


@dataclass(kw_only=True)
class PopulationConfig:
    n: int


@dataclass(kw_only=True)
class InputConfig:
    base: float
    amp: float
    start: float
    end: float = -1
    noise_sd: float = 0  # Noise follows N(0, noise_sd)
    noise_type: str | None  # = ['color', 'white']


@dataclass(kw_only=True)
class Pulse(InputConfig):
    stop: float


@dataclass(kw_only=True)
class EnvironmentConfig:
    r_um: float = 50
    s_max: float

@dataclass(kw_only=True)
class Sigmoid(EnvironmentConfig):
    k: float  # Steepness \in (0, 1)
    k_attractant: float


@dataclass(kw_only=True)
class Hotpot(EnvironmentConfig):
    k: float  # Steepness \in (0, 1)
    k_attractant: float


@dataclass(kw_only=True)
class Linear(EnvironmentConfig):
    pass


@dataclass(kw_only=True)
class DotAndSlab(EnvironmentConfig):
    pass


@dataclass(kw_only=True)
class Axial(EnvironmentConfig):
    """S(x) = offset + slope * x - curvature * x² / 2, with x in µm."""

    offset: float
    slope: float = 0.0
    curvature: float = 0.0


@dataclass(kw_only=True)
class SpikeAndSlab(EnvironmentConfig):
    """Two peaks centred on the x axis. Heights are absolute concentrations."""

    base: float
    local_x: float
    local_radius: float
    local_height: float
    global_x: float
    global_radius: float


@dataclass(kw_only=True)
class Gaussian(EnvironmentConfig):
    width: float  # Standard deviation as a fraction of the environment radius.


@dataclass(kw_only=True)
class Quadratic(EnvironmentConfig):
    pass


@dataclass(kw_only=True)
class Saddle(EnvironmentConfig):
    k: float  # Distance to the 0 and 1 contours as a fraction of the radius.


@dataclass(kw_only=True)
class InterfaceConfig:
    random_c0: bool
    speed_um_per_s: float
    random_hd_sign: bool
    cross_talk: bool = False
    noise: bool = False
    noise_sd: float = 0.05  # Absolute concentration SD per 1D sensor reading.


@dataclass(kw_only=True)
class GdInterfaceConfig:
    random_c0: bool
    # speed_um_per_s: float
    # angle_rad_per_s: float
    # random_hd_sign: bool
    # cross_talk: bool = False


@dataclass(kw_only=True)
class RecordConfig:
    dt: float
    metric: str | None


# Try not to use these
# env_config = EnvironmentConfig(r_um=50, s_max=1)
#
# fn_motor_config = FitzhughNagumo(tau_v=0.0025, tau_w=0.25, m=2.7373053, k=12,
#                                  w0=0.09100281)
# fn_motor_config2 = FitzhughNagumo(
#     tau_v=0.0025,
#     tau_w=0.0925 * 2.5,
#     m=1.375,
#     k=12,
#     w0=0.09100281,
# )
#
# fn_motor_config3 = FitzhughNagumo(
#     tau_v=0.0025,
#     tau_w=0.0925 * 2.5,
#     m=2,
#     k=12,
#     w0=0.09100281,
# )
# fn_bacteria_config = BacteriaConfig(N=1, c=1, n=6, i_st=0.5)

# lif_motor_config = LeakyIntegrateFire(motor_type='LIF', k=1, threshold=1, dur_fire=0.1, reset=-1)


def main():
    # print(isinstance(lif_motor_config, FixedLIF))
    pass


if __name__ == '__main__':
    main()
