"""Procedural airliner: lofting, cabin, engine sound, 6-DOF, blueprint."""
import wave
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BG, GRID, CYAN = "#0a1a2f", "#1e3a5f", "cyan"


@dataclass
class FuselageSection:
    station_x: float
    diameter: float
    height: float
    cabin_width: float
    cabin_height: float
    frame_spacing: float = 0.5
    stringer_count: int = 48
    skin_thickness: float = 0.002


def fuselage_radius(x):
    """Ogive nose, constant barrel and tail cone."""
    nose = 1.9 * np.sqrt(np.clip(x / 4.0, 0, 1))
    tail = 1.9 * (1 - np.clip((x - 30.0) / 8.0, 0, 1) ** 1.6)
    return np.where(x < 4, nose, np.where(x <= 30, 1.9, tail))


def loft_fuselage(length=38.0, n_sections=200):
    xs = np.linspace(0, length, n_sections)
    return [FuselageSection(x, 2 * r, 2 * r, max(2 * r - 0.28, 0),
                            max(2 * r - 1.6, 0))
            for x, r in zip(xs, fuselage_radius(xs))]


def cross_section(rx, ry, n=128):
    t = np.linspace(0, 2 * np.pi, n)
    c, s = np.cos(t), np.sin(t)
    return (rx * np.sign(c) * np.abs(c) ** 0.8,
            ry * np.sign(s) * np.abs(s) ** 0.8)


@dataclass
class CabinConfig:
    seat_pitch: float = 0.81
    seat_width: float = 0.46
    aisle_width: float = 0.55
    rows: int = 30
    seats_per_row: int = 6
    galley_length: float = 3.0
    lavatory_count: int = 4
    overhead_bin_depth: float = 0.55
    bin_capacity_volume: float = 0.08
    first_row_x: float = 5.7


def seat_offsets(cfg):
    half = cfg.seats_per_row // 2
    right = [cfg.aisle_width / 2 + cfg.seat_width * (i + 0.5)
             for i in range(half)]
    return [-y for y in reversed(right)] + right


def generate_cabin_seats(cfg=CabinConfig()):
    return [{"row": row + 1, "seat": letter,
             "pos": (cfg.first_row_x + row * cfg.seat_pitch, y, -0.35)}
            for row in range(cfg.rows)
            for letter, y in zip("ABCDEF", seat_offsets(cfg))]


@dataclass
class TurbofanSound:
    n1_rpm: float = 5200
    n2_rpm: float = 14000
    bypass_ratio: float = 9.0
    sample_rate: int = 48000
    duration: float = 5.0


def synth_engine_sound(cfg, seed=1):
    rng = np.random.default_rng(seed)
    n = int(cfg.sample_rate * cfg.duration)
    t = np.arange(n) / cfg.sample_rate
    fan = 2 * np.pi * cfg.n1_rpm / 60 * 24 * t
    core = 2 * np.pi * cfg.n2_rpm / 60 * 18 * t
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    spectrum[0] = 0
    pink = np.fft.irfft(spectrum, n)
    pink /= np.abs(pink).max()
    white = rng.uniform(-1, 1, n)
    signal = (0.4 * np.sin(fan) + 0.15 * np.sin(2 * fan)
              + 0.25 * np.sin(core) + 0.15 * white + 0.35 * pink)
    signal *= np.minimum(t / 1.5, 1.0)
    return 0.9 * signal / np.abs(signal).max()


def save_wav(path, signal, rate):
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((signal * 32767).astype("<i2").tobytes())


@dataclass
class AircraftPhysics:
    mass: float = 65000
    wing_area: float = 124
    wing_span: float = 35.8
    cl_alpha: float = 5.5
    cd0: float = 0.02
    aspect_ratio: float = 10.3
    thrust_max: float = 240000
    inertia: tuple = (2.1e6, 5.4e6, 6.9e6)

    def lift_drag(self, alpha, speed):
        q_dyn = 0.5 * 1.225 * speed ** 2
        cl = float(np.clip(self.cl_alpha * alpha, -1.4, 1.6))
        cd = self.cd0 + cl ** 2 / (np.pi * self.aspect_ratio * 0.85)
        return q_dyn * self.wing_area * cl, q_dyn * self.wing_area * cd

    def flight_dynamics(self, state, controls, dt):
        """One Euler step in body axes (x forward, y right, z down)."""
        u, v, w, p, q, r, phi, theta, psi, x, y, z = state
        throttle, elevator, aileron, rudder = controls
        g, speed = 9.81, max(np.sqrt(u * u + v * v + w * w), 1.0)
        alpha = np.arctan2(w, u)
        beta = np.arcsin(np.clip(v / speed, -1, 1))
        lift, drag = self.lift_drag(alpha, speed)
        qs = 0.5 * 1.225 * speed ** 2 * self.wing_area
        chord = self.wing_area / self.wing_span
        span2 = self.wing_span / (2 * speed)
        fx = (throttle * self.thrust_max - drag * np.cos(alpha)
              + lift * np.sin(alpha))
        fy = -0.8 * qs * beta
        fz = -drag * np.sin(alpha) - lift * np.cos(alpha)
        du = fx / self.mass - g * np.sin(theta) + r * v - q * w
        dv = fy / self.mass + g * np.cos(theta) * np.sin(phi) + p * w - r * u
        dw = fz / self.mass + g * np.cos(theta) * np.cos(phi) + q * u - p * v
        roll = qs * self.wing_span * (0.08 * aileron - 0.45 * p * span2
                                      - 0.1 * beta)
        pitch = qs * chord * (0.127 - 1.2 * alpha - 1.1 * elevator
                              - 20 * q * chord / (2 * speed))
        yaw = qs * self.wing_span * (0.12 * beta - 0.08 * rudder
                                     - 0.2 * r * span2)
        ix, iy, iz = self.inertia
        dp = (roll + (iy - iz) * q * r) / ix
        dq = (pitch + (iz - ix) * p * r) / iy
        dr = (yaw + (ix - iy) * p * q) / iz
        turn = q * np.sin(phi) + r * np.cos(phi)
        dphi = p + turn * np.tan(theta)
        dtheta = q * np.cos(phi) - r * np.sin(phi)
        dpsi = turn / np.cos(theta)
        cf, sf = np.cos(phi), np.sin(phi)
        ct, st = np.cos(theta), np.sin(theta)
        cp, sp = np.cos(psi), np.sin(psi)
        dx = (u * ct * cp + v * (sf * st * cp - cf * sp)
              + w * (cf * st * cp + sf * sp))
        dy = (u * ct * sp + v * (sf * st * sp + cf * cp)
              + w * (cf * st * sp - sf * cp))
        dz = -u * st + v * sf * ct + w * cf * ct
        rates = np.array([du, dv, dw, dp, dq, dr,
                          dphi, dtheta, dpsi, dx, dy, dz])
        return np.asarray(state, dtype=float) + rates * dt


def draw_blueprint(path="aircraft_blueprint.png"):
    cfg = CabinConfig()
    sections = loft_fuselage()
    x = np.array([s.station_x for s in sections])
    r = np.array([s.diameter / 2 for s in sections])
    seats = generate_cabin_seats(cfg)
    fig, axes = plt.subplot_mosaic([["top", "side"], ["sec", "cab"],
                                    ["front", "front"]],
                                   figsize=(18, 16), facecolor=BG)
    titles = ["TOP VIEW", "SIDE VIEW", "FRAME CROSS-SECTION",
              "CABIN LAYOUT (3-3, 30 ROWS)", "FRONT VIEW"]
    for ax, title in zip(axes.values(), titles):
        ax.set_facecolor(BG)
        ax.set_title(title, color="white", fontweight="bold")
        ax.grid(color=GRID)
        ax.tick_params(colors="white")
        ax.set_xlabel("m", color="white")
        for spine in ax.spines.values():
            spine.set_color(GRID)
    top, side, sec, cab, front = axes.values()

    top.fill_between(x, -r, r, color=CYAN, alpha=0.3)
    top.plot(x, r, CYAN, x, -r, CYAN)
    for k in (-1, 1):
        top.plot([13, 22, 24, 19], [k * 1.9, k * 17.9, k * 17.9, k * 1.9],
                 CYAN)
        top.plot([31, 36, 37.5, 35.5], [k * 1.1, k * 6.2, k * 6.2, k * 0.7],
                 CYAN)
        top.plot([13.5, 17.5, 17.5, 13.5, 13.5],
                 [k * 4.8, k * 4.8, k * 6.6, k * 6.6, k * 4.8], "w")

    side.fill_between(x, -r * 0.9, r * 0.9, color=CYAN, alpha=0.3)
    side.plot(x, r * 0.9, CYAN, x, -r * 0.9, CYAN)
    side.plot([30, 35.5, 37.8, 36], [1.6, 7.6, 7.6, 0.6], CYAN)
    side.plot([13.5, 17.5, 17.5, 13.5, 13.5],
              [-1.2, -1.2, -3, -3, -1.2], "w")
    side.scatter([s["pos"][0] for s in seats[::6]], [0.35] * cfg.rows,
                 s=6, c="white")

    for scale, style in ((1.0, "w-"), (0.93, "c--")):
        sec.plot(*cross_section(1.9 * scale, 1.9 * scale), style)
    floor = -0.75
    sec.plot([-1.7, 1.7], [floor, floor], CYAN)
    for y in seat_offsets(cfg):
        half = cfg.seat_width * 0.43
        sec.plot([y - half, y - half, y + half, y + half],
                 [floor, -0.3, -0.3, floor], "yellow")
        sec.plot([y - half, y - half, y + half, y + half],
                 [-0.3, 0.35, 0.35, -0.3], "yellow")
    for k in (-1, 1):
        edge, depth = k * 1.55, cfg.overhead_bin_depth
        sec.plot([edge, edge - k * depth, edge - k * depth, k * 1.3],
                 [0.65, 0.75, 1.1, 1.2], CYAN)
    for angle in np.linspace(0, 2 * np.pi, 48, endpoint=False):
        px = 1.86 * np.sign(np.cos(angle)) * abs(np.cos(angle)) ** 0.8
        py = 1.86 * np.sign(np.sin(angle)) * abs(np.sin(angle)) ** 0.8
        sec.plot(px, py, "w.", ms=3)

    cab.plot(x, r, CYAN, x, -r, CYAN)
    cab.scatter([s["pos"][0] for s in seats], [s["pos"][1] for s in seats],
                marker="s", s=16, c="yellow")
    for letter, y in zip("ABCDEF", seat_offsets(cfg)):
        cab.text(4.95, y, letter, color="white", fontsize=7, va="center")
    half_galley = cfg.galley_length / 2
    for start in (3.4, 30.1):
        cab.add_patch(plt.Rectangle((start, -0.3), half_galley, 0.6,
                                    fill=False, ec="white"))
        cab.text(start + 0.75, 0, "GAL", color="white", ha="center",
                 va="center", fontsize=8)
    lavs = [(3.6, 0.5), (3.6, -1.4), (30.2, 0.5), (30.2, -1.4)]
    for lx, ly in lavs[:cfg.lavatory_count]:
        cab.add_patch(plt.Rectangle((lx, ly), 1.0, 0.9, fill=False,
                                    ec=CYAN))
        cab.text(lx + 0.5, ly + 0.45, "LAV", color=CYAN, ha="center",
                 va="center", fontsize=7)

    front.plot(*cross_section(1.9, 1.9), CYAN)
    front.plot([0, 0], [1.9, 7.6], CYAN)
    for k in (-1, 1):
        front.plot([k * 1.8, k * 17.9], [-0.8, 0.6], CYAN)
        front.plot([k * 0.8, k * 6.2], [0.5, 1.0], CYAN)
        front.add_patch(plt.Circle((k * 5.7, -1.6), 1.0, fill=False,
                                   ec="white"))
        front.plot([k * 3.8, k * 3.8], [-1.0, -3.4], "w")
        front.add_patch(plt.Circle((k * 3.8, -3.4), 0.55, fill=False,
                                   ec="white"))

    for ax in (top, side, sec, front):
        ax.set_aspect("equal", adjustable="datalim")
    cab.set_ylim(-3, 3)
    fig.suptitle("NARROW-BODY AIRLINER  |  L 38.0 m  |  Ø 3.8 m  |  "
                 f"{len(seats)} SEATS", color=CYAN, fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)


def main():
    draw_blueprint()
    config = TurbofanSound()
    sound = synth_engine_sound(config)
    save_wav("engine_sound.wav", sound, config.sample_rate)
    print(f"Sound: shape={sound.shape}, peak={np.abs(sound).max():.2f}")
    plane = AircraftPhysics()
    trim = 0.106  # level-flight angle of attack at 120 m/s
    state = np.array([120 * np.cos(trim), 0, 120 * np.sin(trim), 0, 0, 0,
                      0, trim, 0, 0, 0, -3000.0])
    for _ in range(3000):
        state = plane.flight_dynamics(state, (0.147, 0, 0, 0), 0.01)
    print(f"After 30 s: speed={np.linalg.norm(state[:3]):.1f} m/s, "
          f"altitude={-state[11]:.0f} m")
    print("Blueprint saved → aircraft_blueprint.png")


if __name__ == "__main__":
    main()
