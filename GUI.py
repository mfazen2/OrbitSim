import math
import sys

import cupy as cp  # noqa: F401  (kept for callers importing GUI internals)
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QFormLayout, QHBoxLayout,
    QLineEdit, QLabel, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
    QMessageBox, QCheckBox, QGroupBox, QScrollArea, QSizePolicy
)
from PyQt6.QtGui import QDoubleValidator

from main import (
    Simulation,
    SimulationRenderer,
    PRESET_NAMES,
    SPAWN_SHAPES,
    DEFAULT_PRESIM_STEPS,
    DEFAULT_PRESIM_SUBSTEPS,
)


class SimulationControlUI(QWidget):
    def __init__(self, simulation, renderer=None):
        super().__init__()
        self.sim = simulation
        self.renderer = renderer
        self._last_action = "Ready."
        self.setWindowTitle("N-Body Simulation Controls")
        self.init_ui()
        self._sync_controls_from_sim()
        if self.renderer is not None:
            self.renderer.on_selection_changed = self._on_selection_changed
            self.renderer.stats_callback = self._on_renderer_stats
            self._on_selection_changed(self.renderer.selected_index)
        else:
            self._on_selection_changed(None)
        self._update_status()

    # -- UI construction ----------------------------------------------------
    def init_ui(self):
        outer = QVBoxLayout()
        content = QWidget()
        layout = QVBoxLayout(content)

        # --- Simulation controls ---
        sim_group = QGroupBox("Simulation")
        sim_layout = QVBoxLayout()

        button_row = QHBoxLayout()
        self.pause_button = QPushButton("Pause")
        self.pause_button.clicked.connect(self._toggle_pause)
        self.step_button = QPushButton("Single Step")
        self.step_button.clicked.connect(self._single_step)
        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self._reset_simulation)
        button_row.addWidget(self.pause_button)
        button_row.addWidget(self.step_button)
        button_row.addWidget(self.reset_button)
        sim_layout.addLayout(button_row)

        sim_form = QFormLayout()
        self.timestep_spin = QDoubleSpinBox()
        self.timestep_spin.setDecimals(3)
        self.timestep_spin.setRange(0.001, 1e6)
        self.timestep_spin.setSingleStep(1.0)
        self.timestep_spin.valueChanged.connect(self._on_timestep_changed)

        self.gravity_input = QLineEdit()
        self.gravity_input.setToolTip("Gravitational constant G")
        self.gravity_input.editingFinished.connect(self._on_gravity_changed)

        self.close_smoothing_spin = QDoubleSpinBox()
        self.close_smoothing_spin.setDecimals(1)
        self.close_smoothing_spin.setRange(0.0, 1000.0)
        self.close_smoothing_spin.setSingleStep(5.0)
        self.close_smoothing_spin.setSuffix(" units")
        self.close_smoothing_spin.setToolTip(
            "Gravitational softening length for close approaches"
        )
        self.close_smoothing_spin.valueChanged.connect(
            self._on_close_smoothing_changed
        )

        self.close_damping_spin = QDoubleSpinBox()
        self.close_damping_spin.setDecimals(3)
        self.close_damping_spin.setRange(0.0, 1.0)
        self.close_damping_spin.setSingleStep(0.005)
        self.close_damping_spin.setToolTip(
            "Pairwise velocity drag rate during extremely close approaches"
        )
        self.close_damping_spin.valueChanged.connect(
            self._on_close_damping_changed
        )

        self.time_scale_spin = QDoubleSpinBox()
        self.time_scale_spin.setDecimals(2)
        self.time_scale_spin.setRange(0.1, 10.0)
        self.time_scale_spin.setSingleStep(0.1)
        self.time_scale_spin.setValue(1.0)
        self.time_scale_spin.setSuffix("x")
        self.time_scale_spin.valueChanged.connect(self._on_time_scale_changed)

        self.collision_checkbox = QCheckBox(
            "Enable Collision Merging (spatial hash)"
        )
        self.collision_checkbox.toggled.connect(self._on_collision_toggled)

        sim_form.addRow(QLabel("Timestep:"), self.timestep_spin)
        sim_form.addRow(QLabel("Gravitational Constant:"), self.gravity_input)
        sim_form.addRow(
            QLabel("Close-Approach Smoothing:"), self.close_smoothing_spin
        )
        sim_form.addRow(
            QLabel("Close-Approach Damping:"), self.close_damping_spin
        )
        sim_form.addRow(QLabel("Time Scale:"), self.time_scale_spin)
        sim_form.addRow(self.collision_checkbox)
        sim_layout.addLayout(sim_form)
        sim_group.setLayout(sim_layout)
        layout.addWidget(sim_group)

        # --- Scenario browser ---
        scenario_group = QGroupBox("Scenario")
        scenario_layout = QFormLayout()
        self.scenario_combo = QComboBox()
        self.scenario_combo.addItems(list(PRESET_NAMES))
        self.load_scenario_button = QPushButton("Load Scenario")
        self.load_scenario_button.clicked.connect(self._load_scenario)
        scenario_layout.addRow(QLabel("Scenario:"), self.scenario_combo)
        scenario_layout.addRow(self.load_scenario_button)
        scenario_group.setLayout(scenario_layout)
        layout.addWidget(scenario_group)

        # --- High-accuracy pre-simulation ---
        presim_group = QGroupBox("Pre-Simulation (High Accuracy)")
        presim_layout = QVBoxLayout()
        presim_form = QFormLayout()

        self.presim_checkbox = QCheckBox(
            "Pre-simulate scenario on load/reset"
        )
        self.presim_checkbox.setToolTip(
            "Advance loaded/reset systems with a finer internal timestep "
            "before the interactive simulation begins"
        )
        self.presim_checkbox.toggled.connect(self._on_presim_toggled)

        self.presim_steps_spin = QSpinBox()
        self.presim_steps_spin.setRange(1, 100000)
        self.presim_steps_spin.setValue(DEFAULT_PRESIM_STEPS)
        self.presim_steps_spin.setSuffix(" steps")
        self.presim_steps_spin.setToolTip(
            "Number of logical timesteps to pre-simulate"
        )
        self.presim_steps_spin.valueChanged.connect(
            self._on_presim_steps_changed
        )

        self.presim_substeps_spin = QSpinBox()
        self.presim_substeps_spin.setRange(1, 128)
        self.presim_substeps_spin.setValue(DEFAULT_PRESIM_SUBSTEPS)
        self.presim_substeps_spin.setSuffix("x substeps")
        self.presim_substeps_spin.setToolTip(
            "Internal substeps per timestep (higher = more accurate)"
        )
        self.presim_substeps_spin.valueChanged.connect(
            self._on_presim_substeps_changed
        )

        self.presim_now_button = QPushButton("Pre-Simulate Current")
        self.presim_now_button.clicked.connect(self._pre_simulate_now)

        presim_form.addRow(self.presim_checkbox)
        presim_form.addRow(QLabel("Pre-sim Steps:"), self.presim_steps_spin)
        presim_form.addRow(
            QLabel("Accuracy Substeps:"), self.presim_substeps_spin
        )
        presim_layout.addLayout(presim_form)
        presim_layout.addWidget(self.presim_now_button)
        presim_group.setLayout(presim_layout)
        layout.addWidget(presim_group)

        # --- Insert objects ---
        insert_group = QGroupBox("Insert Objects")
        form_layout = QFormLayout()

        self.num_objects_input = QSpinBox()
        self.num_objects_input.setMinimum(1)
        self.num_objects_input.setMaximum(10000)
        self.num_objects_input.setValue(10)

        self.mass_input = QLineEdit("1.0")
        self.mass_input.setValidator(
            QDoubleValidator(0.0001, 1e9, 6, self)
        )

        self.velocity_input = QLineEdit("0,0,0")
        self.velocity_input.setPlaceholderText("vx, vy, vz")

        self.orbit_mode = QComboBox()
        self.orbit_mode.addItems(["Random Velocity", "Circular Orbit Velocity"])

        self.spawn_shape_combo = QComboBox()
        self.spawn_shape_combo.addItems(list(SPAWN_SHAPES))

        self.inner_radius_spin = QDoubleSpinBox()
        self.inner_radius_spin.setDecimals(1)
        self.inner_radius_spin.setRange(0.0, 1e7)
        self.inner_radius_spin.setSingleStep(100.0)
        self.inner_radius_spin.setValue(3000.0)

        self.outer_radius_spin = QDoubleSpinBox()
        self.outer_radius_spin.setDecimals(1)
        self.outer_radius_spin.setRange(0.1, 1e7)
        self.outer_radius_spin.setSingleStep(100.0)
        self.outer_radius_spin.setValue(5000.0)

        self.inclination_spin = QDoubleSpinBox()
        self.inclination_spin.setDecimals(1)
        self.inclination_spin.setRange(-180.0, 180.0)
        self.inclination_spin.setSingleStep(5.0)
        self.inclination_spin.setValue(0.0)
        self.inclination_spin.setSuffix(" deg")

        self.insert_button = QPushButton("Insert Objects")
        self.insert_button.clicked.connect(self.handle_insert)

        form_layout.addRow(QLabel("Number of Objects:"), self.num_objects_input)
        form_layout.addRow(QLabel("Mass (for new objects):"), self.mass_input)
        form_layout.addRow(QLabel("Velocity (vx,vy,vz):"), self.velocity_input)
        form_layout.addRow(QLabel("Orbit Velocity Mode:"), self.orbit_mode)
        form_layout.addRow(QLabel("Spawn Shape:"), self.spawn_shape_combo)
        form_layout.addRow(QLabel("Inner Radius:"), self.inner_radius_spin)
        form_layout.addRow(QLabel("Outer Radius:"), self.outer_radius_spin)
        form_layout.addRow(
            QLabel("Orbital Plane Inclination:"), self.inclination_spin
        )
        form_layout.addRow(self.insert_button)
        insert_group.setLayout(form_layout)
        layout.addWidget(insert_group)

        # --- Camera controls ---
        camera_group = QGroupBox("Camera")
        camera_layout = QVBoxLayout()
        camera_form = QFormLayout()

        self.follow_checkbox = QCheckBox("Follow Central Body")
        self.follow_checkbox.setChecked(True)
        self.follow_checkbox.toggled.connect(self._on_follow_toggled)

        camera_buttons = QHBoxLayout()
        self.focus_central_button = QPushButton("Focus Central")
        self.focus_central_button.clicked.connect(self._focus_central)
        self.focus_selected_button = QPushButton("Focus Selected")
        self.focus_selected_button.clicked.connect(self._focus_selected)
        self.reset_camera_button = QPushButton("Reset Camera")
        self.reset_camera_button.clicked.connect(self._reset_camera)
        camera_buttons.addWidget(self.focus_central_button)
        camera_buttons.addWidget(self.focus_selected_button)
        camera_buttons.addWidget(self.reset_camera_button)
        camera_layout.addWidget(self.follow_checkbox)
        camera_layout.addLayout(camera_buttons)

        self.rotation_sens_spin = QDoubleSpinBox()
        self.rotation_sens_spin.setDecimals(2)
        self.rotation_sens_spin.setRange(0.1, 5.0)
        self.rotation_sens_spin.setSingleStep(0.1)
        self.rotation_sens_spin.setValue(1.0)
        self.rotation_sens_spin.setSuffix("x")
        self.rotation_sens_spin.valueChanged.connect(
            self._on_rotation_sensitivity_changed
        )

        self.zoom_sens_spin = QDoubleSpinBox()
        self.zoom_sens_spin.setDecimals(2)
        self.zoom_sens_spin.setRange(0.1, 5.0)
        self.zoom_sens_spin.setSingleStep(0.1)
        self.zoom_sens_spin.setValue(1.0)
        self.zoom_sens_spin.setSuffix("x")
        self.zoom_sens_spin.valueChanged.connect(
            self._on_zoom_sensitivity_changed
        )

        camera_form.addRow(QLabel("Rotation Sensitivity:"), self.rotation_sens_spin)
        camera_form.addRow(QLabel("Zoom Sensitivity:"), self.zoom_sens_spin)
        camera_layout.addLayout(camera_form)
        camera_group.setLayout(camera_layout)
        layout.addWidget(camera_group)

        # --- Visuals ---
        visuals_group = QGroupBox("Visuals")
        visuals_form = QFormLayout()

        self.trail_checkbox = QCheckBox("Show Selected Body Orbit Trail")
        self.trail_checkbox.setChecked(True)
        self.trail_checkbox.toggled.connect(self._on_trail_toggled)

        self.velocity_vectors_checkbox = QCheckBox("Show Velocity Vectors")
        self.velocity_vectors_checkbox.setChecked(False)
        self.velocity_vectors_checkbox.toggled.connect(
            self._on_velocity_vectors_toggled
        )

        self.glow_checkbox = QCheckBox("Glow for Massive Bodies")
        self.glow_checkbox.setChecked(True)
        self.glow_checkbox.toggled.connect(self._on_glow_toggled)

        self.marker_scale_spin = QDoubleSpinBox()
        self.marker_scale_spin.setDecimals(2)
        self.marker_scale_spin.setRange(0.25, 5.0)
        self.marker_scale_spin.setSingleStep(0.25)
        self.marker_scale_spin.setValue(1.0)
        self.marker_scale_spin.setSuffix("x")
        self.marker_scale_spin.valueChanged.connect(
            self._on_marker_scale_changed
        )

        visuals_form.addRow(self.trail_checkbox)
        visuals_form.addRow(self.velocity_vectors_checkbox)
        visuals_form.addRow(self.glow_checkbox)
        visuals_form.addRow(QLabel("Marker Size Scale:"), self.marker_scale_spin)
        visuals_group.setLayout(visuals_form)
        layout.addWidget(visuals_group)

        # --- Selected body inspector ---
        inspector_group = QGroupBox("Selected Body")
        inspector_layout = QVBoxLayout()
        self.inspector_label = QLabel("Click a body in the view to select it.")
        self.inspector_label.setWordWrap(True)
        inspector_layout.addWidget(self.inspector_label)
        inspector_group.setLayout(inspector_layout)
        layout.addWidget(inspector_group)

        # --- HUD and status ---
        hud_group = QGroupBox("Performance / Status")
        hud_layout = QVBoxLayout()
        self.hud_label = QLabel(
            "FPS: --  |  Physics: -- ms  |  Transfer: -- ms  |  Render: -- ms"
        )
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        hud_layout.addWidget(self.hud_label)
        hud_layout.addWidget(self.status_label)
        hud_group.setLayout(hud_layout)
        layout.addWidget(hud_group)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        self.setLayout(outer)

    # -- status / sync ------------------------------------------------------
    def _update_status(self):
        self.status_label.setText(
            f"Bodies in simulation: {self.sim.positions.shape[0]}  |  "
            f"Alive: {self.sim.alive_count}  |  Merges: {self.sim.merge_count}  |  "
            f"{self._last_action}"
        )

    def _sync_controls_from_sim(self):
        self.timestep_spin.blockSignals(True)
        self.timestep_spin.setValue(float(self.sim.timestep))
        self.timestep_spin.blockSignals(False)

        self.gravity_input.setText(f"{self.sim.G:.6g}")

        self.close_smoothing_spin.blockSignals(True)
        self.close_smoothing_spin.setValue(float(self.sim.close_smoothing))
        self.close_smoothing_spin.blockSignals(False)

        self.close_damping_spin.blockSignals(True)
        self.close_damping_spin.setValue(float(self.sim.close_damping))
        self.close_damping_spin.blockSignals(False)

        self.collision_checkbox.blockSignals(True)
        self.collision_checkbox.setChecked(bool(self.sim.collision_enabled))
        self.collision_checkbox.blockSignals(False)

        self.presim_checkbox.blockSignals(True)
        self.presim_checkbox.setChecked(
            bool(getattr(self.sim, "pre_simulate_enabled", False))
        )
        self.presim_checkbox.blockSignals(False)

        self.presim_steps_spin.blockSignals(True)
        self.presim_steps_spin.setValue(
            max(1, int(getattr(self.sim, "pre_simulate_steps", DEFAULT_PRESIM_STEPS)))
        )
        self.presim_steps_spin.blockSignals(False)

        self.presim_substeps_spin.blockSignals(True)
        self.presim_substeps_spin.setValue(
            max(
                1,
                int(
                    getattr(
                        self.sim,
                        "pre_simulate_substeps",
                        DEFAULT_PRESIM_SUBSTEPS,
                    )
                ),
            )
        )
        self.presim_substeps_spin.blockSignals(False)

        self.pause_button.setText(
            "Resume" if (self.renderer and self.renderer.paused) else "Pause"
        )

    # -- simulation control handlers ---------------------------------------
    def _on_timestep_changed(self, value):
        self.sim.timestep = float(value)
        self._last_action = f"Timestep set to {value:g}."
        self._update_status()

    def _on_gravity_changed(self):
        text = self.gravity_input.text().strip()
        try:
            value = float(text)
            if not math.isfinite(value) or value < 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(
                self,
                "Input Error",
                "Gravitational constant must be a finite non-negative number.",
            )
            self.gravity_input.setText(f"{self.sim.G:.6g}")
            return
        self.sim.G = value
        self.gravity_input.setText(f"{self.sim.G:.6g}")
        self._last_action = f"Gravitational constant set to {value:g}."
        self._update_status()

    def _on_close_smoothing_changed(self, value):
        self.sim.close_smoothing = float(value)
        self._last_action = f"Close-approach smoothing set to {value:g}."
        self._update_status()

    def _on_close_damping_changed(self, value):
        self.sim.close_damping = float(value)
        self._last_action = f"Close-approach damping set to {value:g}."
        self._update_status()

    def _on_presim_toggled(self, checked):
        self.sim.pre_simulate_enabled = bool(checked)
        self._last_action = (
            "High-accuracy pre-simulation enabled."
            if checked
            else "High-accuracy pre-simulation disabled."
        )
        self._update_status()

    def _on_presim_steps_changed(self, value):
        self.sim.pre_simulate_steps = max(1, int(value))
        self._last_action = f"Pre-simulation steps set to {int(value)}."
        self._update_status()

    def _on_presim_substeps_changed(self, value):
        self.sim.pre_simulate_substeps = max(1, int(value))
        self._last_action = f"Pre-simulation substeps set to {int(value)}x."
        self._update_status()

    def _pre_simulate_now(self):
        try:
            steps = int(self.presim_steps_spin.value())
            substeps = int(self.presim_substeps_spin.value())
            self.sim.pre_simulate(steps=steps, substeps=substeps)
        except Exception as e:
            QMessageBox.critical(self, "Pre-Simulation Error", str(e))
            return
        if self.renderer is not None:
            self.renderer.on_simulation_reset()
        self._sync_controls_from_sim()
        self._last_action = (
            f"Pre-simulated {steps} steps at {substeps}x substeps "
            f"(dt={self.sim.timestep / substeps:g})."
        )
        self._update_status()

    def _on_time_scale_changed(self, value):
        if self.renderer is not None:
            self.renderer.set_time_scale(float(value))
            self._last_action = f"Time scale set to {value:g}x."
            self._update_status()

    def _toggle_pause(self):
        if self.renderer is None:
            return
        self.renderer.paused = not self.renderer.paused
        self.pause_button.setText("Resume" if self.renderer.paused else "Pause")
        self._last_action = "Paused." if self.renderer.paused else "Resumed."
        self._update_status()

    def _single_step(self):
        if self.renderer is None:
            return
        self.renderer.single_step()
        self._last_action = "Single step requested."
        self._update_status()

    def _reset_simulation(self):
        try:
            self.sim.reset()
        except Exception as e:
            QMessageBox.critical(self, "Reset Error", str(e))
            return
        if self.renderer is not None:
            self.renderer.on_simulation_reset()
        self._sync_controls_from_sim()
        self._last_action = (
            f"Reset scenario '{self.sim.current_preset}'."
            if self.sim.current_preset
            else "Simulation reset."
        )
        if self.sim.pre_simulate_enabled and self.sim.pre_simulate_steps > 0:
            self._last_action += (
                f" Pre-simulated {self.sim.pre_simulate_steps} steps at "
                f"{self.sim.pre_simulate_substeps}x substeps."
            )
        self._update_status()

    def _on_collision_toggled(self, checked):
        self.sim.collision_enabled = bool(checked)
        self._last_action = (
            "Collision merging enabled." if checked
            else "Collision merging disabled."
        )
        self._update_status()

    def _load_scenario(self):
        name = self.scenario_combo.currentText()
        try:
            self.sim.load_preset(name)
        except Exception as e:
            QMessageBox.critical(self, "Scenario Error", str(e))
            return
        if self.renderer is not None:
            self.renderer.on_simulation_reset()
        self._sync_controls_from_sim()
        self._last_action = f"Loaded scenario '{name}'."
        if self.sim.pre_simulate_enabled and self.sim.pre_simulate_steps > 0:
            self._last_action += (
                f" Pre-simulated {self.sim.pre_simulate_steps} steps at "
                f"{self.sim.pre_simulate_substeps}x substeps."
            )
        self._update_status()

    # -- insertion ----------------------------------------------------------
    def handle_insert(self):
        try:
            num = int(self.num_objects_input.value())
            mass = float(self.mass_input.text().strip())
            if not math.isfinite(mass) or mass <= 0:
                raise ValueError("Mass must be a positive finite number")

            vel_text = self.velocity_input.text()
            velocity_parts = [v.strip() for v in vel_text.split(",")]
            if len(velocity_parts) != 3:
                raise ValueError(
                    "Velocity must be 3 float components separated by commas"
                )
            velocity = tuple(float(v) for v in velocity_parts)
            if not all(math.isfinite(v) for v in velocity):
                raise ValueError("Velocity components must be finite numbers")

            inner_radius = float(self.inner_radius_spin.value())
            outer_radius = float(self.outer_radius_spin.value())
            if inner_radius < 0 or outer_radius <= inner_radius:
                raise ValueError(
                    "Spawn radii must satisfy 0 <= inner radius < outer radius"
                )
            inclination = float(self.inclination_spin.value())
        except Exception as e:
            QMessageBox.critical(self, "Input Error", str(e))
            return

        try:
            self.insert_objects(
                num,
                mass,
                velocity,
                self.orbit_mode.currentText(),
                spawn_shape=self.spawn_shape_combo.currentText(),
                inner_radius=inner_radius,
                outer_radius=outer_radius,
                inclination=inclination,
            )
        except Exception as e:
            QMessageBox.critical(self, "Insertion Error", str(e))

    def insert_objects(
        self,
        num,
        mass,
        velocity,
        mode,
        spawn_shape="Shell",
        inner_radius=3000.0,
        outer_radius=5000.0,
        inclination=0.0,
    ):
        self.sim.insert_objects(
            num,
            mass,
            velocity,
            mode,
            spawn_shape=spawn_shape,
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            inclination=inclination,
        )
        self._last_action = (
            f"Inserted {num} objects (mass {mass:g}, {mode}, {spawn_shape})."
        )
        self._update_status()
        print(
            f"Inserted {num} objects with mass {mass} in mode '{mode}' "
            f"shape '{spawn_shape}'."
        )

    # -- camera handlers ----------------------------------------------------
    def _on_follow_toggled(self, checked):
        if self.renderer is not None:
            self.renderer.follow_central = bool(checked)
            self._last_action = (
                "Camera following central body." if checked
                else "Camera follow disabled."
            )
            self._update_status()

    def _focus_central(self):
        if self.renderer is not None:
            self.renderer.focus_central()

    def _focus_selected(self):
        if self.renderer is None or self.renderer.selected_index is None:
            return
        if self.follow_checkbox.isChecked():
            self.follow_checkbox.setChecked(False)
        self.renderer.focus_selected()

    def _reset_camera(self):
        if self.renderer is not None:
            self.renderer.reset_camera()

    def _on_rotation_sensitivity_changed(self, value):
        if self.renderer is not None:
            self.renderer.set_rotation_sensitivity(float(value))

    def _on_zoom_sensitivity_changed(self, value):
        if self.renderer is not None:
            self.renderer.set_zoom_sensitivity(float(value))

    # -- visual handlers ----------------------------------------------------
    def _on_trail_toggled(self, checked):
        if self.renderer is not None:
            self.renderer.show_trails = bool(checked)
            self.renderer._update_selection_visuals()

    def _on_velocity_vectors_toggled(self, checked):
        if self.renderer is not None:
            self.renderer.show_velocity_vectors = bool(checked)

    def _on_glow_toggled(self, checked):
        if self.renderer is not None:
            self.renderer.show_glow = bool(checked)

    def _on_marker_scale_changed(self, value):
        if self.renderer is not None:
            self.renderer.marker_size_scale = float(value)

    # -- renderer callbacks -------------------------------------------------
    def _on_selection_changed(self, index):
        if index is None or self.renderer is None:
            self.inspector_label.setText("Click a body in the view to select it.")
            self.focus_selected_button.setEnabled(False)
            return

        try:
            pos = self.renderer.host_pos_arr[index]
            vel = self.sim.velocities[index].get()
            mass = float(self.sim.masses[index].get().item())
            radius = float(self.sim.radii[index].get().item())
            alive = float(self.sim.alive[index].get().item()) > 0.5
            self.inspector_label.setText(
                f"Index: {index}\n"
                f"Mass: {mass:.6g}\n"
                f"Radius: {radius:.2f}\n"
                f"Alive: {'yes' if alive else 'no'}\n"
                f"Position: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})\n"
                f"Velocity: ({vel[0]:.3e}, {vel[1]:.3e}, {vel[2]:.3e})"
            )
            self.focus_selected_button.setEnabled(True)
        except Exception as e:
            self.inspector_label.setText(f"Selected body unavailable: {e}")
            self.focus_selected_button.setEnabled(False)

    def _on_renderer_stats(self, stats):
        self.hud_label.setText(
            f"FPS: {stats['fps']:.1f}  |  "
            f"Physics: {stats['physics_ms']:.2f} ms  |  "
            f"Transfer: {stats['transfer_ms']:.2f} ms  |  "
            f"Render: {stats['render_ms']:.2f} ms  |  "
            f"Steps/frame: {stats['steps']}"
        )
        self._update_status()


class SimulationWindow(QWidget):
    """Unified window with the VisPy viewport and a collapsible side panel."""

    def __init__(self, simulation, renderer):
        super().__init__()
        self.sim = simulation
        self.renderer = renderer
        self.setWindowTitle("OrbitSim")
        self.resize(1400, 900)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        canvas_widget = renderer.canvas.native
        canvas_widget.setMinimumSize(480, 360)
        layout.addWidget(canvas_widget, 1)

        self.toggle_button = QPushButton("›")
        self.toggle_button.setFixedWidth(26)
        self.toggle_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        )
        self.toggle_button.setToolTip("Hide controls panel")
        self.toggle_button.setAccessibleName("Toggle controls panel")
        self.toggle_button.clicked.connect(self.toggle_controls)
        layout.addWidget(self.toggle_button)

        self.controls = SimulationControlUI(simulation, renderer)
        self.controls.setMinimumWidth(340)
        self.controls.setMaximumWidth(420)
        layout.addWidget(self.controls)
        self.setLayout(layout)

    def toggle_controls(self):
        if self.controls.isVisible():
            self.controls.hide()
            self.toggle_button.setText("‹")
            self.toggle_button.setToolTip("Show controls panel")
        else:
            self.controls.show()
            self.toggle_button.setText("›")
            self.toggle_button.setToolTip("Hide controls panel")


if __name__ == "__main__":
    from vispy import app

    qt_app = QApplication(sys.argv)
    app.use_app("pyqt6")

    sim = Simulation(n_bodies=1000)
    renderer = SimulationRenderer(sim)
    window = SimulationWindow(sim, renderer)
    window.show()

    timer = app.Timer(interval=0.016, connect=renderer.update, start=True)
    sys.exit(qt_app.exec())
