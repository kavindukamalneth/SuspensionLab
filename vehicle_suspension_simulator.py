"""Interactive passive quarter-car suspension simulator.

Run: python vehicle_suspension_simulator.py
Dependencies: numpy, scipy, matplotlib
All displacements are relative to static equilibrium, in SI units.
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

T = np.linspace(0, 5, 1501)


def road(t, height=0.05, duration=0.3):
    """Smooth raised-cosine road bump beginning at t = 0.5 s."""
    phase = (np.asarray(t) - 0.5) / duration
    return np.where((phase >= 0) & (phase <= 1),
                    height * (1 - np.cos(2 * np.pi * phase)) / 2, 0.0)


def simulate(ms=300, mu=40, ks=15000, cs=1500, kt=200000,
             height=0.05, duration=0.3):
    """Solve the two-DOF model and return displacements and body acceleration."""
    def derivatives(t, y):
        zs, vs, zu, vu = y
        force = ks * (zs - zu) + cs * (vs - vu)
        return [vs, -force / ms, vu,
                (force - kt * (zu - road(t, height, duration))) / mu]

    sol = solve_ivp(derivatives, (T[0], T[-1]), [0, 0, 0, 0],
                    t_eval=T, max_step=0.01, rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    zs, vs, zu, vu = sol.y
    zr = road(T, height, duration)
    acceleration = -(ks * (zs - zu) + cs * (vs - vu)) / ms
    return zs, zu, zr, acceleration


def metrics(zs, zu, zr, acceleration):
    return (np.sqrt(np.mean(acceleration ** 2)),
            np.max(np.abs(zs - zu)), np.max(np.abs(zu - zr)))


def main():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.36, hspace=0.18)
    fig.suptitle('Vehicle suspension simulator | Passive quarter-car model', fontsize=15)
    zs, zu, zr, acc = simulate()
    lines = [ax1.plot(T, z * 1000, label=label)[0]
             for z, label in [(zr, 'Road'), (zu, 'Wheel'), (zs, 'Body')]]
    ax1.set_ylabel('Displacement (mm)')
    ax1.legend(loc='upper right', ncol=3)
    acc_line, = ax2.plot(T, acc, label='Body acceleration')
    ax2.set_ylabel('Acceleration (m/s²)')
    ax2.set_xlabel('Time (s)')
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25)
        ax.set_xlim(T[0], T[-1])
    status = fig.text(0.12, 0.305, '', fontsize=10)
    specs = [
        ('Body mass (kg)', 150, 500, 300, 10),
        ('Spring (N/m)', 5000, 35000, 15000, 500),
        ('Damping (Ns/m)', 0, 4000, 1500, 100),
        ('Bump height (mm)', 0, 100, 50, 5),
        ('Bump duration (s)', 0.1, 1.0, 0.3, 0.05),
    ]
    sliders = []
    for i, (label, lo, hi, default, step) in enumerate(specs):
        ax = fig.add_axes([0.27, 0.25 - i * 0.045, 0.59, 0.025])
        sliders.append(Slider(ax, label, lo, hi, valinit=default, valstep=step))

    def update(_=None):
        ms, ks, cs, height_mm, duration = [s.val for s in sliders]
        zs, zu, zr, acc = simulate(ms=ms, ks=ks, cs=cs,
                                   height=height_mm / 1000, duration=duration)
        for line, z in zip(lines, (zr, zu, zs)):
            line.set_ydata(z * 1000)
        acc_line.set_ydata(acc)
        for ax in (ax1, ax2):
            ax.relim()
            ax.autoscale_view(scalex=False)
        rms, travel, tire = metrics(zs, zu, zr, acc)
        status.set_text(f'5 s RMS body acceleration: {rms:.2f} m/s²  |  '
                        f'Peak suspension travel: {travel*1000:.1f} mm\n'
                        f'Peak dynamic tire deflection: {tire*1000:.1f} mm')
        fig.canvas.draw_idle()

    for slider in sliders:
        slider.on_changed(update)
    reset_ax = fig.add_axes([0.88, 0.04, 0.08, 0.05])
    reset = Button(reset_ax, 'Reset')
    reset.on_clicked(lambda _: [s.reset() for s in sliders])
    update()
    plt.show()


if __name__ == '__main__':
    main()
