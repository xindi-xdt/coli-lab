from pathlib import Path

import matplotlib.pyplot as plt

if __package__:
    from .. import analyses, configs
else:
    import sys

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from utils import analysis, configs, graphics

# 5/11/26 T meeting configs
path_artifacts = Path(__file__).resolve().parent / 'artifacts'


def save_figure(fig, name):
    """Save a demo figure in this experiment's artifacts directory."""
    path_artifacts.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_artifacts / f'{name}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

if_config = configs.InterfaceConfig(random=False, speed_um_per_s=25, angle_deg_per_s=1000)
fn_motor_config = configs.FitzhughNagumo(tau_v=0.0025, tau_w=0.25, m=2.7373053, k=12,
                                         w0=0.09100281, perturb=False)

flif_motor_config = configs.FixedLIF(k=2.25, threshold=1, dur_fire=0.1, reset=0.86)

bacteria_config = configs.BacteriaConfig(c=1, n=6, a_st=0.5)

env_config = configs.EnvironmentConfig(r_um=200, s_max=1)


def demo_phase():
    for ic in [0.5, 1]:
        motor_config = fn_motor_config
        time_config = configs.TimeConfig(t=20, dt=0.001, unit='s')
        fig = graphics.plot_phase_diagram(motor_config, time_config, input_current=ic)
        save_figure(fig, f'phase_ic={ic:g}')


def demo_freq_input_fn():
    motor_config = fn_motor_config
    time_config = configs.TimeConfig(t=10, dt=0.001, unit='s')
    # 1. Colored noise
    input_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0.1,
                                    noise_type='color')  # TODO: noise_sd=0.1 to 0.2
    # 2. White noise
    # input_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0.005, noise_type='white')
    fig0, fig1, fig2, fig3 = graphics.plot_frequency_input_curve(motor_config, time_config, input_cfg)
    figures = {
        'voltage': fig0,
        'motor_output': fig1,
        'frequency': fig2,
        'tumble_probability': fig3,
    }
    for plot, fig in figures.items():
        save_figure(fig, f'freq_input_fn_plot={plot}')


def demo_freq_input_flif():
    m_cfg = flif_motor_config
    t_cfg = configs.TimeConfig(t=10, dt=0.001, unit='s')
    # Colored noise
    i_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0, noise_type=None)  # TODO: noise_sd=0.1 to 0.2
    # White noise
    # input_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0.005, noise_type='white')
    fig0, fig1, fig2, fig3 = graphics.plot_frequency_input_curve(m_cfg, t_cfg, i_cfg)
    figures = {
        'voltage': fig0,
        'motor_output': fig1,
        'frequency': fig2,
        'tumble_probability': fig3,
    }
    for plot, fig in figures.items():
        save_figure(fig, f'freq_input_flif_plot={plot}')


def demo_bcw_fn():
    time_config = configs.TimeConfig(t=20, dt=0.001, unit='s')
    input_config = configs.InputConfig(start=0, base=0, amp=1.2, noise_sd=0.1, noise_type='color')
    fig1 = analysis.bcw_input_curve(fn_motor_config, time_config, input_config)
    save_figure(fig1, 'bcw_fn')


def demo_bcw_flif():
    time_config = configs.TimeConfig(t=20, dt=0.001, unit='s')
    input_config = configs.InputConfig(start=0, base=0, amp=1.2, noise_sd=0.1, noise_type='color')

    fig1 = analysis.bcw_input_curve(flif_motor_config, time_config, input_config)
    save_figure(fig1, 'bcw_flif')



### Chemotaxis

def demo_chemo_fn():
    motor_config = fn_motor_config
    time_config = configs.TimeConfig(t=60, dt=0.001, unit='s')
    chemo_fig0, chemo_fig = analysis.chemotaxis_skim(bacteria_config, motor_config, env_config, time_config, if_config)
    save_figure(chemo_fig0, 'chemo_fn_plot=trajectory')
    save_figure(chemo_fig, 'chemo_fn_plot=signals')


def demo_chemo_flif():
    motor_config = flif_motor_config
    time_config = configs.TimeConfig(t=60, dt=0.001, unit='s')
    chemo_fig0, chemo_fig = analysis.chemotaxis_skim(bacteria_config, motor_config, env_config, time_config, if_config)
    save_figure(chemo_fig0, 'chemo_flif_plot=trajectory')
    save_figure(chemo_fig, 'chemo_flif_plot=signals')


def demo_single_input_response():
    time_config = configs.TimeConfig(t=10, dt=0.001, unit='s')
    # TODO: bacteria's S cannot be 0, then a cannot recover - why is that?
    # Input configs
    pulse_pos = configs.InputConfig(start=1, base=0.5, amp=0.9, end=1.1, noise_sd=0, noise_type=None)
    pulse_neg = configs.InputConfig(start=1, base=0.5, amp=0.1, end=1.1, noise_sd=0, noise_type=None)
    step_pos = configs.InputConfig(start=1, base=0.5, amp=0.9, end=-1, noise_sd=0, noise_type=None)
    step_neg = configs.InputConfig(start=1, base=0.5, amp=0.1, end=-1, noise_sd=0, noise_type=None)
    input_configs = {
        'pulse_pos': pulse_pos,
        'pulse_neg': pulse_neg,
        'step_pos': step_pos,
        'step_neg': step_neg,
    }

    for input_name, input_config in input_configs.items():
        fig1 = analysis.input_response(
            bacteria_config, fn_motor_config,
            time_config, input_config,
        )
        fig1.show()
        save_figure(fig1, f'single_input_response_input={input_name}')


def demo_pop_flif():
    m_cfg = flif_motor_config
    pop_pulse_fig = analysis.pop_pulse_response(m_cfg)
    pop_step_fig = analysis.pop_step_response(m_cfg)
    save_figure(pop_pulse_fig, 'pop_flif_response=pulse')
    save_figure(pop_step_fig, 'pop_flif_response=step')


def demo_pop_fn():
    m_cfg = fn_motor_config
    pop_pulse_fig = analysis.pop_pulse_response(m_cfg)
    pop_step_fig = analysis.pop_step_response(m_cfg)

    save_figure(pop_pulse_fig, 'pop_fn_response=pulse')
    save_figure(pop_step_fig, 'pop_fn_response=step')


if __name__ == '__main__':
    # Phase diagram
    # demo_phase()

    # CW bias curve
    # demo_bcw_fn()
    # demo_bcw_flif()

    # Frequency input curve
    # demo_freq_input_flif()
    # demo_freq_input_fn()

    # Single response
    demo_single_input_response()

    # Population response
    # demo_pop_fn()
    # demo_pop_flif()

    # Chemotaxis
    # demo_chemo_fn()
    # demo_chemo_flif()
