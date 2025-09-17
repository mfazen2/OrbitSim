import sys
import cupy as cp
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QFormLayout, QLineEdit, QLabel,
    QPushButton, QComboBox, QSpinBox, QMessageBox
)
from PyQt6.QtGui import QDoubleValidator
from PyQt6.QtCore import Qt
from main import *

# Assuming your existing simulation variables and functions exist and imported:
# positions, velocities, masses, radii, alive, n_alive, initialize_orbits, get_orthonorm

class SimulationControlUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("N-Body Simulation Controls")
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        form_layout = QFormLayout()

        # Number of objects
        self.num_objects_input = QSpinBox()
        self.num_objects_input.setMinimum(1)
        self.num_objects_input.setMaximum(10000)
        self.num_objects_input.setValue(10)

        # Mass input
        self.mass_input = QLineEdit("1.0")
        self.mass_input.setValidator(QDoubleValidator(0.0001, 1e9, 6))

        # Velocity input (vx, vy, vz)
        self.velocity_input = QLineEdit("0,0,0")
        self.velocity_input.setPlaceholderText("vx, vy, vz")

        # Orbit velocity mode
        self.orbit_mode = QComboBox()
        self.orbit_mode.addItems(["Random Velocity", "Circular Orbit Velocity"])

        # Insert button
        self.insert_button = QPushButton("Insert Objects")
        self.insert_button.clicked.connect(self.handle_insert)

        form_layout.addRow(QLabel("Number of Objects:"), self.num_objects_input)
        form_layout.addRow(QLabel("Mass (for new objects):"), self.mass_input)
        form_layout.addRow(QLabel("Velocity (vx,vy,vz):"), self.velocity_input)
        form_layout.addRow(QLabel("Orbit Velocity Mode:"), self.orbit_mode)

        layout.addLayout(form_layout)
        layout.addWidget(self.insert_button)
        self.setLayout(layout)

    def handle_insert(self):
        # Validate inputs
        try:
            num = self.num_objects_input.value()
            mass = float(self.mass_input.text())
            vel_text = self.velocity_input.text()
            velocity = tuple(float(v.strip()) for v in vel_text.split(','))
            if len(velocity) != 3:
                raise ValueError("Velocity must be 3 float components separated by commas")
        except Exception as e:
            QMessageBox.critical(self, "Input Error", str(e))
            return

        # Call insertion logic
        self.insert_objects(num, mass, velocity, self.orbit_mode.currentText())

    def insert_objects(self, num, mass, velocity, mode):
        global positions, velocities, masses, radii, alive, n_alive

        n_existing = positions.shape[0]
        n_total = n_existing + num

        # Expand arrays to accommodate new objects
        positions_new = cp.zeros((n_total, 3), dtype=cp.float32)
        velocities_new = cp.zeros((n_total, 3), dtype=cp.float32)
        masses_new = cp.zeros(n_total, dtype=cp.float32)
        radii_new = cp.zeros(n_total, dtype=cp.float32)
        alive_new = cp.zeros(n_total, dtype=cp.float32)

        # Copy existing data
        positions_new[:n_existing] = positions
        velocities_new[:n_existing] = velocities
        masses_new[:n_existing] = masses
        radii_new[:n_existing] = radii
        alive_new[:n_existing] = alive

        # Insert new objects at the end
        start_idx = n_existing
        end_idx = n_total

        for i in range(start_idx, end_idx):
            # Assign random positions around the origin or you may want a custom spawn method
            # Here, spread randomly within a sphere radius 5000
            pos = cp.random.randn(3).astype(cp.float32)
            pos /= cp.linalg.norm(pos)
            pos *= cp.random.uniform(3000, 5000)
            positions_new[i] = pos

            masses_new[i] = mass
            alive_new[i] = 1

            if mode == "Random Velocity":
                vel = cp.array([velocity[0], velocity[1], velocity[2]], dtype=cp.float32)
                # Add small random noise
                vel += cp.random.randn(3).astype(cp.float32) * 0.001
                velocities_new[i] = vel
            elif mode == "Circular Orbit Velocity":
                # Compute orbit velocity for this position around central mass at index 0
                r_vec = positions_new[i] - positions_new[0]
                r_mag = cp.linalg.norm(r_vec)
                if r_mag == 0:
                    velocities_new[i] = cp.array([0, 0, 0], dtype=cp.float32)
                else:
                    orbital_speed = cp.sqrt(6.674e-11 * masses_new[0] / r_mag)
                    tang_x, tang_y, _ = get_orthonorm(r_vec)
                    velocities_new[i] = orbital_speed * tang_x
            else:
                velocities_new[i] = cp.array([velocity[0], velocity[1], velocity[2]], dtype=cp.float32)

            radii_new[i] = cp.log1p(mass * 100) * 7.5  # same radius calculation as before

        # Update global arrays
        positions = positions_new
        velocities = velocities_new
        masses = masses_new
        radii = radii_new
        alive = alive_new
        n_alive[0] += num

        # Run orbit initializer on all objects (optional)
        initialize_orbits(positions, velocities, masses, central_index=0)

        # Re-run corrector kernel to fix collisions/distances on new state (optional)
        threads_per_block = 64
        blocks_per_grid = (positions.shape[0] + threads_per_block - 1) // threads_per_block
        corrector[blocks_per_grid, threads_per_block](positions, radii)

        print(f"Inserted {num} objects with mass {mass} in mode '{mode}'.")

# --- At the bottom of your script where you initialize your simulation and app ---

if __name__ == "__main__":
    from vispy import app, scene

    # Initialize your existing simulation variables here:
    # positions, velocities, masses, radii, alive, n_alive, initialize_orbits, get_orthonorm, corrector
    # (Ensure they match types and global names used in the UI class above.)

    # Example dummy initialization (replace with your actual init)
    n_bodies = 1000
    positions = cp.random.randn(n_bodies, 3).astype(cp.float32) * 4500
    velocities = cp.random.randn(n_bodies, 3).astype(cp.float32) * 0.0025
    masses = cp.random.rand(n_bodies).astype(cp.float32)
    masses[0] = 256  # central mass
    radii = masses * 10
    radii[1:] = cp.log1p(masses[1:] * 100) * 7.5
    radii[0] = radii[0] * 0.25
    alive = cp.ones(n_bodies, dtype=cp.float32)
    n_alive = cp.array([n_bodies], dtype=cp.int32)

    initialize_orbits(positions, velocities, masses, central_index=0)

    # Set up vispy canvas
    canvas = scene.SceneCanvas(keys='interactive', bgcolor='black')
    view = canvas.central_widget.add_view()
    view.camera = 'turntable'
    scatter = scene.visuals.Markers(parent=view.scene, scaling='scene')

    # Setup PyQt6 app and UI
    qt_app = QApplication(sys.argv)
    window = SimulationControlUI()
    window.show()
    canvas.show()

    # Your existing vispy update timer and simulation logic should integrate seamlessly here

    sys.exit(qt_app.exec())
