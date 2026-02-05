import sys
import numpy as np
import can
from typing import List
from scipy.spatial.transform import Rotation as R

import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.opengl import GLMeshItem, MeshData, GLViewWidget, GLGridItem, GLLinePlotItem

from PyQt6.QtGui import QPainter, QColor
from PyQt6.QtCore import QPointF

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QVector3D
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QLineEdit, QPushButton, QSplitter
)

# Parameters
scale = 2.5
lenths = [5.62, 5.62, 10.83, 5.165, 5.165, 1.654, 2.48]
lenths = [x * scale for x in lenths]
gear_ratios: List[float] = [13.5 / 2, 150 / 2, 150 / 2, 20.5, 24.86, 24.86]
joint_ranges: List[list[int]] = [[-180,180],[-180,180],[-180,180],[-180,180],[-180,180],[-180,180]] #joint_ranges[n][min(0)/max(1)] = [[min1,max1],...[minn,maxn]]
invert_direction: List[int] = [1, 1, -1, 1, 1, 1]
initial_positions: List[int] = [0] * 6
last_positions: List[float] = [0] * 6

def calculate_crc(data: List[int]) -> int:
    return sum(data) & 0xFF

def convert_to_can_message(axis_id: int, speed: int, position: float, gear_ratio: float,
                           invert_direction: bool = False) -> str:
    can_id = format(axis_id, "02X")
    speed_hex = format(speed, "04X")
    rel_position = int((position * gear_ratio - initial_positions[axis_id - 1]) * 100)
    rel_position_hex = format(rel_position & 0xFFFFFF, "06X")
    last_positions[axis_id - 1] = position * gear_ratio
    return can_id + "F5" + speed_hex + "02" + rel_position_hex

def send_can_message(bus: can.interface.Bus, message: str) -> None:
    try:
        msg = can.Message(arbitration_id=int(message[:2], 16),
                          data=[int(message[i:i + 2], 16) for i in range(2, len(message), 2)], is_extended_id=False)
        bus.send(msg)
        print(f"Sent: arbitration_id=0x{msg.arbitration_id:X}, data={msg.data}") 
        print(f"Error sending message to robot: {e}")
    except can.CanError as e:
        print(f"Error sending message to robot: {e}")

def apply_roll(item, dx, dz, dy):
    # Convert angles to radians
    Rx = np.radians(dx)  # Pitch angle
    Rz = np.radians(dz)    # Yaw angle

    # Compute roll axis (local Z rotated by pitch and yaw)
    roll_axis_x = np.sin(Rz) * np.sin(Rx)
    roll_axis_y = -np.cos(Rz) * np.sin(Rx)
    roll_axis_z = np.cos(Rx)
    item.rotate(dy, roll_axis_x, roll_axis_y, roll_axis_z)

def apply_roll2(item, dx, dz, dy1, dy2, view, x, y, z):
    # Create combined rotation matrix: yaw (Z) -> pitch (X) -> intermediate roll (local Z)
    r_yaw = R.from_euler('z', dz, degrees=True)
    r_pitch = R.from_euler('x', dx, degrees=True)
    r_local_roll = R.from_euler('z', dy1, degrees=True)

    # Apply in proper order: yaw → pitch → roll
    combined_rotation = r_yaw * r_pitch * r_local_roll

    # Final roll axis is the rotated Z axis after those combined rotations
    roll_axis = combined_rotation.apply([1, 0, 0])

    # Apply the final roll (dy2 degrees) around that axis
    item.rotate(dy2, *roll_axis)



def create_rz_joint(view, x, y, z, dx=0, dy1=0, dy2=0, dz=0, sr=0, h=11.25):
    # Logical dimensions
    base_cube_height = 10.0  # Constant reference cube
    cylinder_height = 1.25
    total_logical_height = base_cube_height + cylinder_height

    # Actual height to stretch cube to
    cube_actual_height = h - cylinder_height
    cube_scale_factor = cube_actual_height / base_cube_height

    # Build base 10x10x10 cube centered at origin (local frame origin)
    verts = np.array([[-5, -5, -5], [5, -5, -5], [5, 5, -5], [-5, 5, -5],
                      [-5, -5, 5], [5, -5, 5], [5, 5, 5], [-5, 5, 5]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    colors = np.array([[0, 1, 1, 1]] * len(faces))
    meshdata = MeshData(vertexes=verts, faces=faces, faceColors=colors)
    cube = GLMeshItem(meshdata=meshdata, smooth=False, drawEdges=True, drawFaces=True)

    # Stretch cube UP
    cube.scale(1, 1, cube_scale_factor)
    cube.translate(0, 0, (cube_actual_height - base_cube_height) / 2)  # Raise top face

    # Build cylinder on top
    side_data = MeshData.cylinder(rows=1, cols=40, radius=[5, 5], length=cylinder_height)
    side_verts = side_data.vertexes()
    side_faces = side_data.faces()

    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    x_vals = 5 * np.cos(angle)
    y_vals = 5 * np.sin(angle)
    bottom_ring = np.column_stack((x_vals, y_vals, np.zeros_like(x_vals)))
    top_ring = np.column_stack((x_vals, y_vals, np.full_like(x_vals, cylinder_height)))
    bottom_center = np.array([[0, 0, 0]])
    top_center = np.array([[0, 0, cylinder_height]])
    all_verts = np.vstack((side_verts, bottom_ring, top_ring, bottom_center, top_center))

    start_bottom = len(side_verts)
    start_top = start_bottom + 40
    idx_bottom_center = start_top + 40
    idx_top_center = idx_bottom_center + 1

    bottom_faces = [[idx_bottom_center, start_bottom + (i + 1) % 40, start_bottom + i] for i in range(40)]
    top_faces = [[idx_top_center, start_top + i, start_top + (i + 1) % 40] for i in range(40)]
    all_faces = np.vstack((side_faces, bottom_faces, top_faces)).astype(int)

    meshdata_cyl = MeshData(vertexes=all_verts, faces=all_faces)
    cylinder = GLMeshItem(meshdata=meshdata_cyl, smooth=True, drawEdges=True, drawFaces=True, color=(1, 0, 0, 1))

    # Place cylinder on top cube
    cylinder.translate(0, 0, h - 5 - cylinder_height)

    # Apply Slider Rotation to cylinder
    cylinder.rotate(sr, 0, 0, 1)  #around Z-axis

    # Apply rotations around local frame origin
    joint_items = [cube, cylinder]
    for item in joint_items:
        item.rotate(dx, 1, 0, 0)  # global X
        item.rotate(dz, 0, 0, 1)  # global Z
        apply_roll(item, dx, dz, dy1) # local Z
        apply_roll2(item, dx, dz, dy1, dy2, view, x, y, z) # local X
        item.translate(x, y, z)  # translation
        view.addItem(item)


def create_rx_joint(view, x, y, z, dx=0, dy1=0, dy2=0, dz=0, sr=0, h=11.25):

    base_cube_height = 10.0
    cylinder_height = 1.25
    cube_actual_height = h - cylinder_height
    cube_scale_factor = cube_actual_height / base_cube_height

    # Cube creation
    verts = np.array([[-5, -5, -5], [5, -5, -5], [5, 5, -5], [-5, 5, -5],
                      [-5, -5, 5], [5, -5, 5], [5, 5, 5], [-5, 5, 5]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    colors = np.array([[0, 1, 1, 1]] * len(faces))
    meshdata = MeshData(vertexes=verts, faces=faces, faceColors=colors)
    cube = GLMeshItem(meshdata=meshdata, smooth=False, drawEdges=True, drawFaces=True)
    cube.scale(1, 1, cube_scale_factor)
    cube.translate(0, 0, (cube_actual_height - base_cube_height) / 2)

    # Cylinder creation
    side_data = MeshData.cylinder(rows=1, cols=40, radius=[5, 5], length=cylinder_height)
    side_verts = side_data.vertexes()
    side_faces = side_data.faces()
    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    x_vals = 5 * np.cos(angle)
    y_vals = 5 * np.sin(angle)
    bottom_ring = np.column_stack((x_vals, y_vals, np.zeros_like(x_vals)))
    top_ring = np.column_stack((x_vals, y_vals, np.full_like(x_vals, cylinder_height)))
    bottom_center = np.array([[0, 0, 0]])
    top_center = np.array([[0, 0, cylinder_height]])
    all_verts = np.vstack((side_verts, bottom_ring, top_ring, bottom_center, top_center))

    start_bottom = len(side_verts)
    start_top = start_bottom + 40
    idx_bottom_center = start_top + 40
    idx_top_center = idx_bottom_center + 1
    bottom_faces = [[idx_bottom_center, start_bottom + (i + 1) % 40, start_bottom + i] for i in range(40)]
    top_faces = [[idx_top_center, start_top + i, start_top + (i + 1) % 40] for i in range(40)]
    all_faces = np.vstack((side_faces, bottom_faces, top_faces)).astype(int)
    meshdata_cyl = MeshData(vertexes=all_verts, faces=all_faces)
    cylinder = GLMeshItem(meshdata=meshdata_cyl, smooth=True, drawEdges=True, drawFaces=True, color=(1, 0, 0, 1))

    # Rotate cylinder to align with X-axis
    cylinder.rotate(90, 0, 1, 0)
    cylinder.rotate(sr, 1, 0, 0)  # Apply Slider Rotation
    cylinder.translate(5.25, 0, h - 1.25)

    # Apply base frame rotations and translation to both cube and cylinder
    joint_items = [cube, cylinder]
    for item in joint_items:
        item.rotate(dx, 1, 0, 0)  # Rotate around X
        item.rotate(dz, 0, 0, 1)  # Rotate around Z
        apply_roll(item, dx, dz, dy1)
        apply_roll2(item, dx, dz, dy1, dy2, view, x, y, z) # local X
        item.translate(x, y, z)   # Translate to (x, y, z)
        view.addItem(item)

def create_gripper_joint(view, x, y, z, dx=0, dy1=0, dy2=0, dy3=0, dz=0, sr=0, h=11.25):
    # Build base of gripper just like the cube in create_rz_joint
    # ...

    # === Compute local axis system (just like apply_roll2) ===
    Rx = np.radians(dx)
    Rz = np.radians(dz)
    RLz = np.radians(dy1)
    RLx = np.radians(dy2)

    # Combined rotation: Z (yaw) → X (pitch) → local Z → local X
    r_combined = R.from_euler('z', Rz) * R.from_euler('x', Rx) * R.from_euler('z', RLz) * R.from_euler('x', RLx)
    roll_axis = r_combined.apply([0, 0, 1])

    # === Base cube of gripper (height = 2.5) ===
    cube_height = 2.5
    verts = np.array([
        [-5, -5, -cube_height/2], [5, -5, -cube_height/2], [5, 5, -cube_height/2], [-5, 5, -cube_height/2],
        [-5, -5, cube_height/2],  [5, -5, cube_height/2],  [5, 5, cube_height/2],  [-5, 5, cube_height/2]
    ])
    faces = np.array([
        [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]
    ])
    colors = np.array([[1, 1, 0, 1]] * len(faces))
    meshdata = MeshData(vertexes=verts, faces=faces, faceColors=colors)
    cube = GLMeshItem(meshdata=meshdata, smooth=False, drawEdges=True, drawFaces=True)

    # === Compute prong spread, respecting cube size ===
    prong_height = h-cube_height
    prong_width = 1
    prong_depth = 2
    base_top_z = cube_height / 2  # To anchor prongs to cube top

    spread = (10-2*prong_width)/100/2 * sr + 0.5  # Max safe range

    def create_prong(offset_x):
        verts = np.array([
            [-prong_width / 2, -prong_depth / 2, base_top_z],
            [ prong_width / 2, -prong_depth / 2, base_top_z],
            [ prong_width / 2,  prong_depth / 2, base_top_z],
            [-prong_width / 2,  prong_depth / 2, base_top_z],
            [-prong_width / 2, -prong_depth / 2, base_top_z + prong_height],
            [ prong_width / 2, -prong_depth / 2, base_top_z + prong_height],
            [ prong_width / 2,  prong_depth / 2, base_top_z + prong_height],
            [-prong_width / 2,  prong_depth / 2, base_top_z + prong_height],
        ])
        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ])
        colors = np.array([[1, 0, 1, 1]] * len(faces))
        meshdata = MeshData(vertexes=verts, faces=faces, faceColors=colors)
        item = GLMeshItem(meshdata=meshdata, smooth=False, drawEdges=True, drawFaces=True)
        item.translate(offset_x, 0, 0)
        return item

    prong_left = create_prong( -spread)
    prong_right = create_prong( spread)


    # === Rotate and translate entire gripper ===
    gripper_items = [cube, prong_left, prong_right]

    for item in gripper_items:
        item.rotate(dx, 1, 0, 0)
        item.rotate(dz, 0, 0, 1)
        apply_roll(item, dx, dz, dy1)
        apply_roll2(item, dx, dz, dy1, dy2, view, x, y, z)
        item.rotate(dy3, *roll_axis)
        item.translate(x, y, z) 
        view.addItem(item)

def create_end_effector(view, x, y, z, dx, dz, size):
    base_size = 1.0*size
    height = 1.5*size
    apex_x = height / 2
    base_x = -height / 2

    vertices = np.array([
        [-base_size, base_x, -base_size],
        [base_size, base_x, -base_size],
        [base_size, base_x, base_size],
        [-base_size, base_x, base_size],
        [0, apex_x, 0]
    ])

    faces = np.array([
        [0, 1, 4],  # side
        [1, 2, 4],  # side
        [2, 3, 4],  # side
        [3, 0, 4],  # side
        [0, 1, 2],  # base (bottom)
        [0, 2, 3]   # base (bottom)
    ])

    # Colors for each face
    colors = np.array([
        [1.0, 0.0, 1.0, 1], 
        [1.0, 1.0, 0.0, 1],
        [1.0, 0.0, 1.0, 1],  
        [1.0, 1.0, 0.0, 1], 
        [1.0, 1.0, 0.0, 1], 
        [1.0, 1.0, 0.0, 1]  
    ])

    mesh = MeshData(vertexes=vertices, faces=faces, faceColors=colors)
    pyramid = GLMeshItem(meshdata=mesh,
                         smooth=False,
                         drawEdges=True,
                         edgeColor=(0, 0, 0, 1))
    pyramid.setGLOptions('opaque')

    pyramid.rotate(dx, 1, 0, 0)
    pyramid.rotate(dz, 0, 0, 1)
    pyramid.translate(x, y, z)
    view.addItem(pyramid)


class MyGLViewWidget(GLViewWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.last_pos = None
        self.panning = False
        self.rotating = False

        # Optional: initial camera settings
        self.setCameraPosition(distance=200, elevation=20, azimuth=45)

    def cameraDirection(self):
        # Vector pointing from camera to center
        distance = self.opts['distance']
        elevation = np.radians(self.opts['elevation'])
        azimuth = np.radians(self.opts['azimuth'])

        x = -distance * np.cos(elevation) * np.sin(azimuth)
        y = distance * np.cos(elevation) * np.cos(azimuth)
        z = distance * np.sin(elevation)

        forward = QVector3D(x, y, z).normalized()
        return forward

    def cameraRight(self):
        forward = self.cameraDirection()
        world_up = QVector3D(0, 0, 1)
        right = QVector3D.crossProduct(forward, world_up).normalized()
        return right

    def cameraUp(self):
        forward = self.cameraDirection()
        right = self.cameraRight()
        up = QVector3D.crossProduct(right, forward).normalized()
        return up

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.RightButton:
            self.panning = True
            self.last_pos = ev.position().toPoint()
        elif ev.button() == Qt.MouseButton.LeftButton:
            self.rotating = True
            self.last_pos = ev.position().toPoint()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.RightButton:
            self.panning = False
        elif ev.button() == Qt.MouseButton.LeftButton:
            self.rotating = False

    def mouseMoveEvent(self, ev):
        if not self.last_pos:
            return

        new_pos = ev.position().toPoint()
        dx = new_pos.x() - self.last_pos.x()
        dy = new_pos.y() - self.last_pos.y()
        self.last_pos = new_pos

        if self.panning:
            speed = 0.1  # Tweak to your liking

            # Get current azimuth (horizontal angle) and elevation (vertical angle)
            azimuth = np.radians(self.opts['azimuth'])

            # Build a 2D "strafe" (right) and "forward" direction vector in the ground plane
            right = np.array([np.cos(azimuth), np.sin(azimuth), 0])
            forward = np.array([-np.sin(azimuth), np.cos(azimuth), 0])  # Perpendicular to right

            move_vec = -(dy * right + dx * forward) * speed

            center = self.opts['center']
            new_center = pg.Vector(center.x() + move_vec[0],
                                center.y() + move_vec[1],
                                center.z() + move_vec[2])
            self.opts['center'] = new_center
            self.update()
        elif self.rotating:
            # Existing camera rotation logic
            self.orbit(-dx, dy)
            self.update()

class RobotControlApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Robo GUI2")
        self.setGeometry(100, 100, 1200, 700)

        self.motor_sliders = []
        self.motor_inputs = []

        main_layout = QVBoxLayout()
        speed_layout = QHBoxLayout()
        self.speed_input = QLineEdit("6000")
        speed_layout.addWidget(QLabel("Speed:"))
        speed_layout.addWidget(self.speed_input)
        main_layout.addLayout(speed_layout)

        control_layout = QVBoxLayout()
        motorNames = ["X", "Y", "Z", "A", "B", "C"]
        for i in range(6):
            h_layout = QHBoxLayout()
            label = QLabel(f"Joint {motorNames[i]}:")
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(-180, 180)
            slider.setValue(0)
            slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            slider.setTickInterval(20)
            line_edit = QLineEdit("0")
            line_edit.setFixedWidth(60)
            slider.valueChanged.connect(lambda val, le=line_edit: le.setText(str(val)))
            line_edit.textChanged.connect(lambda text, s=slider: self.update_slider_from_text(text, s))
            self.motor_sliders.append(slider)
            self.motor_inputs.append(line_edit)
            h_layout.addWidget(label)
            h_layout.addWidget(slider)
            h_layout.addWidget(line_edit)
            control_layout.addLayout(h_layout)

        #gripper stuff:
        # Gripper controls
        gripper_layout = QHBoxLayout()
        gripper_label = QLabel("Gripper:")
        gripper_slider = QSlider(Qt.Orientation.Horizontal)
        gripper_slider.setRange(0, 100)
        gripper_slider.setValue(100)
        gripper_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        gripper_slider.setTickInterval(10)

        gripper_input = QLineEdit("0")
        gripper_input.setFixedWidth(60)

        # Sync slider and textbox
        gripper_slider.valueChanged.connect(lambda val: gripper_input.setText(str(val)))
        gripper_input.textChanged.connect(lambda text: self.update_slider_from_text(text, gripper_slider))

        # Open and Close buttons
        open_btn = QPushButton("Open")
        open_btn.setFixedWidth(50)
        open_btn.clicked.connect(lambda: gripper_slider.setValue(100))

        close_btn = QPushButton("Close")
        close_btn.setFixedWidth(50)
        close_btn.clicked.connect(lambda: gripper_slider.setValue(0))

        gripper_layout.addWidget(gripper_label)
        gripper_layout.addWidget(gripper_slider)
        gripper_layout.addWidget(gripper_input)
        gripper_layout.addWidget(open_btn)
        gripper_layout.addWidget(close_btn)

        control_layout.addLayout(gripper_layout)

        # Optional: store for later use if needed
        self.gripper_slider = gripper_slider
        self.gripper_input = gripper_input


        button_layout = QHBoxLayout()
        self.home_button = QPushButton("Home")
        self.go_to_zero_button = QPushButton("Go to 0")
        self.reset_button = QPushButton("Reset")
        self.send_button = QPushButton("Send to Robot")
        button_layout.addWidget(self.home_button)
        button_layout.addWidget(self.go_to_zero_button)
        button_layout.addWidget(self.reset_button)
        control_layout.addLayout(button_layout)
        control_layout.addWidget(self.send_button)

        self.home_button.clicked.connect(self.home_motor)
        self.go_to_zero_button.clicked.connect(self.go_to_zero)
        self.reset_button.clicked.connect(self.reset_all)
        self.send_button.clicked.connect(self.send_to_robot)

        self.gl_view = MyGLViewWidget()


        self.gl_view.setMinimumSize(800, 600)
        self.gl_view.setCameraPosition(distance=200, elevation=20, azimuth=45)

        # Axes and grid
        axis_len = 100
        self.axis_x = gl.GLLinePlotItem(pos=np.array([[-axis_len, 0, 0], [axis_len, 0, 0]]), color=(1, 0, 0, 1))
        self.axis_y = gl.GLLinePlotItem(pos=np.array([[0, -axis_len, 0], [0, axis_len, 0]]), color=(0, 1, 0, 1))
        self.axis_z = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [0, 0, axis_len]]), color=(0, 0, 1, 1))
        self.axis_x.setDepthValue(-1)
        self.axis_y.setDepthValue(-1)
        self.axis_z.setDepthValue(-1)
        self.gl_view.addItem(self.axis_x)
        self.gl_view.addItem(self.axis_y)
        self.gl_view.addItem(self.axis_z)

        spacing = 10
        grid_size = 100
        for i in range(-grid_size, grid_size + spacing, spacing):
            if i != 0:
                grid_line_x = gl.GLLinePlotItem(pos=np.array([[i, -grid_size, 0], [i, grid_size, 0]]), color=(0.5, 0.5, 0.5, 1))
                grid_line_y = gl.GLLinePlotItem(pos=np.array([[-grid_size, i, 0], [grid_size, i, 0]]), color=(0.5, 0.5, 0.5, 1))
                grid_line_x.setDepthValue(-2)
                grid_line_y.setDepthValue(-2)
                self.gl_view.addItem(grid_line_x)
                self.gl_view.addItem(grid_line_y)
        
        # --- End Effector Panel ---
        end_effector_layout = QVBoxLayout()
        end_effector_layout.setContentsMargins(5, 5, 5, 5)  # Tight margins
        end_effector_layout.setSpacing(4)  # Reduced space between widgets
        end_effector_layout.setAlignment(Qt.AlignmentFlag.AlignTop)  # Push everything to top

        # Title
        title_label = QLabel("<b>End Effector Control</b>")
        title_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        end_effector_layout.addWidget(title_label)

        # Position Inputs
        position_layout = QHBoxLayout()
        position_layout.setSpacing(2)
        self.ee_x_input = QLineEdit("0")
        self.ee_y_input = QLineEdit("30")
        self.ee_z_input = QLineEdit("20")
        self.ee_x_input.textChanged.connect(self.update_end_effector_textbox)
        self.ee_y_input.textChanged.connect(self.update_end_effector_textbox)
        self.ee_z_input.textChanged.connect(self.update_end_effector_textbox)

        for inp in [self.ee_x_input, self.ee_y_input, self.ee_z_input]:
            inp.setFixedWidth(50)
            inp.setAlignment(Qt.AlignmentFlag.AlignRight)
        position_layout.addWidget(QLabel("X:"))
        position_layout.addWidget(self.ee_x_input)
        position_layout.addWidget(QLabel("Y:"))
        position_layout.addWidget(self.ee_y_input)
        position_layout.addWidget(QLabel("Z:"))
        position_layout.addWidget(self.ee_z_input)
        end_effector_layout.addLayout(position_layout)

        # Orientation Inputs (Dx and Dz)
        orientation_layout = QHBoxLayout()
        orientation_layout.setSpacing(10)  # Space between Dx group and Dz group

        # Dx group
        dx_group = QHBoxLayout()
        dx_group.setSpacing(2)
        dx_label = QLabel("Dx:")
        self.ee_dx_input = QLineEdit("0")
        self.ee_dx_input.setFixedWidth(50)
        self.ee_dx_input.setAlignment(Qt.AlignmentFlag.AlignRight)
        dx_group.addWidget(dx_label)
        self.ee_dx_input.textChanged.connect(self.update_end_effector_textbox)
        dx_group.addWidget(self.ee_dx_input)

        # Dz group
        dz_group = QHBoxLayout()
        dz_group.setSpacing(2)
        dz_label = QLabel("Dz:")
        self.ee_dz_input = QLineEdit("0")
        self.ee_dz_input.setFixedWidth(50)
        self.ee_dz_input.setAlignment(Qt.AlignmentFlag.AlignRight)
        dz_group.addWidget(dz_label)
        self.ee_dz_input.textChanged.connect(self.update_end_effector_textbox)
        dz_group.addWidget(self.ee_dz_input)

        # Add both groups to the orientation layout with spacer
        orientation_layout.addLayout(dx_group)
        orientation_layout.addSpacing(10)  # Add some clean gap between groups
        orientation_layout.addLayout(dz_group)

        end_effector_layout.addLayout(orientation_layout)


        # Rotation Widget Placeholder
        from pyqtgraph.opengl import GLViewWidget, GLLinePlotItem
        from PyQt6.QtGui import QVector3D

        axis_length = 2

        class EndEffectorWidget(GLViewWidget):
            def __init__(self):
                super().__init__()

                self.setFixedSize(180, 180)
                self.setCameraPosition(distance=5)
                self.opts['center'] = QVector3D(0, 0, 0)

                self.active_axis = None  # Which axis ring is active on mouse interaction

                self.init_pyramid()       # Draw pyramid first for depth accuracy
                self.init_z_circle()
                self.init_x_circle()
                self.init_arrowheads()
                self.init_axes_x()
                self.init_axes_y()
                self.init_axes_z()

            # Your existing init methods remain unchanged
            def init_axes_x(self):
                x_axis = GLLinePlotItem(pos=np.array([[-axis_length, 0, 0], [axis_length, 0, 0]]),
                                        color=(1, 0, 0, 1), width=3, antialias=True, mode='lines')
                x_axis.setGLOptions('opaque')
                self.addItem(x_axis)

            def init_axes_y(self):
                y_axis = GLLinePlotItem(pos=np.array([[0, -axis_length, 0], [0, axis_length, 0]]),
                                        color=(0, 1, 0, 1), width=3, antialias=True, mode='lines')
                y_axis.setGLOptions('opaque')
                self.addItem(y_axis)

            def init_axes_z(self):
                z_axis = GLLinePlotItem(pos=np.array([[0, 0, -axis_length], [0, 0, axis_length]]),
                                        color=(0, 0, 1, 1), width=3, antialias=True, mode='lines')
                z_axis.setGLOptions('opaque')
                self.addItem(z_axis)

            def init_z_circle(self):
                num_points = 64
                radius = 1.8
                angles = np.linspace(0, 2 * np.pi, num_points)
                circle_points = np.column_stack((
                    radius * np.cos(angles),
                    radius * np.sin(angles),
                    np.zeros_like(angles)
                ))
                z_circle = GLLinePlotItem(pos=circle_points,
                                        color=(1, 1, 0, 1),
                                        width=2,
                                        antialias=True,
                                        mode='line_strip')
                z_circle.setGLOptions('opaque')
                self.addItem(z_circle)

            def init_x_circle(self):
                radius = 1.8
                num_points = 64
                theta = np.linspace(0, 2 * np.pi, num_points)
                y = radius * np.cos(theta)
                z = radius * np.sin(theta)
                x = np.zeros_like(y)
                points = np.vstack([x, y, z]).T
                x_circle = GLLinePlotItem(pos=points,
                                        color=(0, 1, 1, 1),
                                        width=2,
                                        antialias=True,
                                        mode='line_strip')
                x_circle.setGLOptions('opaque')
                self.addItem(x_circle)

            def init_pyramid(self):
                base_size = 1.0
                height = 1.5
                apex_x = height / 2
                base_x = -height / 2

                vertices = np.array([
                    [-base_size, base_x, -base_size],
                    [base_size, base_x, -base_size],
                    [base_size, base_x, base_size],
                    [-base_size, base_x, base_size],
                    [0, apex_x, 0]
                ])

                faces = np.array([
                    [0, 1, 4],
                    [1, 2, 4],
                    [2, 3, 4],
                    [3, 0, 4],
                    [0, 1, 2],
                    [0, 2, 3]
                ])

                mesh = MeshData(vertexes=vertices, faces=faces)
                self.pyramid = GLMeshItem(meshdata=mesh,
                                        smooth=False,
                                        color=(1, 0, 1, 1),  # Slight transparency for effect
                                        drawEdges=True,
                                        edgeColor=(0.5, 0.5, 0.5, 1))
                self.pyramid.setGLOptions('opaque')  # or 'translucent' if alpha < 1
                self.addItem(self.pyramid)

            def create_arrowhead_triangle(self, points, color):
                lines = []
                for i in range(len(points)):
                    start = points[i]
                    end = points[(i + 1) % len(points)]
                    lines.append(start)
                    lines.append(end)
                lines = np.array(lines)
                arrow = GLLinePlotItem(pos=lines,
                                    color=color,
                                    width=2,
                                    antialias=True,
                                    mode='lines')
                arrow.setGLOptions('opaque')
                return arrow

            def init_arrowheads(self):
                arrow_lenth = 0.2
                arrow_center = 1.8

                arrow_x_90 = [(arrow_center, -arrow_lenth/2, 0),
                            (arrow_center-arrow_lenth, arrow_lenth/2, 0),
                            (arrow_center+arrow_lenth, arrow_lenth/2, 0)]

                arrow_x_270 = [(-arrow_center, -arrow_lenth/2, 0),
                            (-arrow_center-arrow_lenth, arrow_lenth/2, 0),
                            (-arrow_center+arrow_lenth, arrow_lenth/2, 0)]

                arrow_z_90 = [(0, -arrow_lenth/2, arrow_center),
                            (0, arrow_lenth/2, arrow_center-arrow_lenth),
                            (0, arrow_lenth/2, arrow_center+arrow_lenth)]

                arrow_z_270 = [(0, -arrow_lenth/2, -arrow_center),
                            (0, arrow_lenth/2, -arrow_center-arrow_lenth),
                            (0, arrow_lenth/2, -arrow_center+arrow_lenth)]

                color_z = (0, 1, 1, 1)  # Cyan
                color_x = (1, 1, 0, 1)  # Yellow

                self.addItem(self.create_arrowhead_triangle(arrow_z_90, color_z))
                self.addItem(self.create_arrowhead_triangle(arrow_z_270, color_z))
                self.addItem(self.create_arrowhead_triangle(arrow_x_90, color_x))
                self.addItem(self.create_arrowhead_triangle(arrow_x_270, color_x))

            #Check if mouse clicks on ring
            def project_point(self, point_3d):
                """
                Project a 3D point into 2D viewport coordinates.
                Returns a QPointF(x, y) representing the point on screen.
                """
                # Use OpenGL's projection/modelview matrices or pyqtgraph's camera
                # We rely on self.cameraParams() for matrices, and viewport size.
                params = self.cameraParams()
                proj = params.get('projectionMatrix')
                view = params.get('viewMatrix')
                viewport = params.get('viewport')

                if proj is None or view is None or viewport is None:
                    return None  # Not ready yet

                # Convert point to homogeneous 4D vector
                vec = np.array([point_3d.x(), point_3d.y(), point_3d.z(), 1.0])

                # MVP multiplication
                clip_coords = proj @ view @ vec

                # Perspective divide
                if clip_coords[3] == 0:
                    return None

                ndc = clip_coords[:3] / clip_coords[3]  # Normalized device coords [-1,1]

                # Map to viewport coords
                x = (ndc[0] + 1) * viewport[2] / 2 + viewport[0]
                y = (1 - ndc[1]) * viewport[3] / 2 + viewport[1]  # Flip Y

                return QPointF(x, y)


            def near_ring(self, mouse_pos: QPointF, ring_points_3d: np.ndarray, threshold=10):
                """
                Check if mouse_pos (QPointF) is near the ring defined by ring_points_3d (Nx3 np array).
                Projects each 3D point to 2D and checks minimal distance.
                Returns True if min distance < threshold (pixels).
                """
                projected_points = []
                for p in ring_points_3d:
                    proj = self.project_point(QVector3D(*p))
                    if proj is None:
                        return False  # Cannot project, treat as no hit
                    projected_points.append(proj)

                distances = [((mouse_pos.x() - pt.x())**2 + (mouse_pos.y() - pt.y())**2)**0.5 for pt in projected_points]
                min_dist = min(distances) if distances else float('inf')

                return min_dist < threshold


            def near_x_ring(self, mouse_pos):
                # X ring points as defined in init_x_circle, reuse or reconstruct here
                radius = 1.8
                num_points = 64
                theta = np.linspace(0, 2 * np.pi, num_points)
                y = radius * np.cos(theta)
                z = radius * np.sin(theta)
                x = np.zeros_like(y)
                points = np.vstack([x, y, z]).T  # Nx3 array
                return self.near_ring(mouse_pos, points)


            def near_z_ring(self, mouse_pos):
                # Z ring points as defined in init_z_circle
                radius = 1.8
                num_points = 64
                angles = np.linspace(0, 2 * np.pi, num_points)
                x = radius * np.cos(angles)
                y = radius * np.sin(angles)
                z = np.zeros_like(angles)
                points = np.vstack([x, y, z]).T  # Nx3 array
                return self.near_ring(mouse_pos, points)

            def mousePressEvent(self, event):
                pos = event.localPos() if hasattr(event, 'localPos') else event.pos()
                
                if self.near_x_ring(pos):
                    print("X ring clicked!")
                elif self.near_z_ring(pos):
                    print("Z ring clicked!")
                else:
                    print("Clicked outside rings.")

                # Don't forget to call parent if you want default behavior too
                super().mousePressEvent(event)













        self.rotation_widget = EndEffectorWidget()
        end_effector_layout.addWidget(self.rotation_widget)

        # Container widget for layout
        ee_widget = QWidget()
        ee_widget.setLayout(end_effector_layout)



        splitter = QSplitter(Qt.Orientation.Horizontal)
        control_widget = QWidget()
        control_widget.setLayout(control_layout)
        splitter.addWidget(control_widget)
        gl_and_ee_splitter = QSplitter(Qt.Orientation.Horizontal)
        gl_and_ee_splitter.addWidget(self.gl_view)
        gl_and_ee_splitter.addWidget(ee_widget)
        splitter.addWidget(gl_and_ee_splitter)
        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

        # Display the model when the app starts
        self.update_visualization()

    def update_slider_from_text(self, text, slider):
        try:
            value = int(float(text))
            if slider.minimum() <= value <= slider.maximum():
                slider.setValue(value)
        except ValueError:
            pass
        self.update_visualization()


    def get_speed(self):
        try:
            return int(float(self.speed_input.text()))
        except ValueError:
            return 6000
        
    def run_IK(self, x, y, z, dx=0, dy=0, dz=0):
        ee_padding = 0 #adjust dist from gripper to ee
        leg1 = lenths[0] + lenths[1] + 5 #+- 5 cuz joint's cube is 10, half is 5
        leg2 = lenths[2]
        leg3 = lenths[3] + lenths[4]
        leg4 = lenths[5] + lenths[6] + ee_padding - 5 #^^
        sWrist_x = x - (leg4) * np.sin(np.radians(dz)) * np.cos(np.radians(dx))
        sWrist_y = y - (leg4) * np.cos(np.radians(dz)) * np.cos(np.radians(dx))
        sWrist_z = z - (leg4) * np.sin(np.radians(dx))

        ik_y = np.sqrt(sWrist_x**2 + sWrist_y**2) #2d IK
        ik_z = sWrist_z-leg1

        #Pos. IK
        IK_a0 = -np.degrees(np.arctan2(sWrist_x,sWrist_y))
        IK_a1 = np.degrees(np.arctan(ik_z/ik_y) + np.arccos(np.clip(((-(leg3**2)+leg2**2+ik_y**2+ik_z**2) / (np.sqrt((2*leg2*ik_y)**2 + (2*leg2*ik_z)**2))), -1.0, 1.0)))
        IK_a2 = np.degrees(
                    np.arctan2(
                        ik_z - leg2 * np.sin(np.radians(IK_a1)),
                        ik_y - leg2 * np.cos(np.radians(IK_a1))
                    )
                ) - IK_a1 + (
                    180 if (
                        ik_y < np.sqrt(
                            (leg2 * np.cos(np.radians(IK_a0)) * np.cos(np.radians(IK_a1)))**2 +
                            (leg2 * np.sin(np.radians(IK_a0)) * np.cos(np.radians(IK_a1)))**2
                        ) and np.sqrt(
                            (x - leg2 * np.cos(np.radians(IK_a0)) * np.cos(np.radians(IK_a1)))**2 +
                            (y - leg2 * np.sin(np.radians(IK_a0)) * np.cos(np.radians(IK_a1)))**2
                        ) < np.sqrt(
                            (leg2 * np.cos(np.radians(IK_a0)) * np.cos(np.radians(IK_a1)))**2 +
                            (leg2 * np.sin(np.radians(IK_a0)) * np.cos(np.radians(IK_a1)))**2
                        )
                    ) else 0
                )
        
        #account fr bend
        IK_a1 -= 90 #p1

        #sWrist dir
        sWrist_dz = np.radians(IK_a0)
        sWrist_dx = np.radians(IK_a1+IK_a2)

        # Orth. IK
        A = np.cos(sWrist_dz) * (x - sWrist_x) + np.sin(sWrist_dz) * (y - sWrist_y)
        B = ( np.cos(sWrist_dx) * np.sin(sWrist_dz) * (x - sWrist_x) 
            - np.cos(sWrist_dx) * np.cos(sWrist_dz) * (y - sWrist_y) 
            - np.sin(sWrist_dx) * (z - sWrist_z))
        IK_a3 = np.degrees(np.arctan2(A, B))

        # Input point
        P = np.array([x, y, z])
        orth_dir = np.radians(IK_a3)
        # Plane origin
        O = np.array([sWrist_x, sWrist_y, sWrist_z])
        # Compute local Y axis (v) vector:
        v = np.array([
            -np.cos(sWrist_dz)*np.sin(orth_dir) - np.sin(sWrist_dz)*np.cos(sWrist_dx)*np.cos(orth_dir),
            -np.sin(sWrist_dz)*np.sin(orth_dir) + np.cos(sWrist_dz)*np.cos(sWrist_dx)*np.cos(orth_dir),
            np.sin(sWrist_dx)*np.cos(orth_dir)
        ])
        # Compute local Z axis (u) vector:
        u = np.array([
            np.sin(sWrist_dz)*np.sin(sWrist_dx),
        -np.cos(sWrist_dz)*np.sin(sWrist_dx),
            np.cos(sWrist_dx)
        ])
        # Vector from plane origin to the point:
        p = P - O
        # Project onto the local plane axes:
        p_U = np.dot(p, u)  # Along local Z axis
        p_V = np.dot(p, v)  # Along local Y axis
        # Compute angle in plane (radians):
        IK_a4 = -np.degrees(np.arctan2(p_V, p_U))
        IK_a5 = 0
                           
        IK_a2 += 90 #p2

        IK_angles = [IK_a0, IK_a1, IK_a2, IK_a3, IK_a4, IK_a5]
        for i, angle in enumerate(IK_angles):
            self.motor_sliders[i].setValue(int(round(angle)))

    def update_visualization(self):

        #keep axises + grid lines
        items_to_keep = {self.axis_x, self.axis_y, self.axis_z}
        for grid_line in self.gl_view.items:
            if isinstance(grid_line, gl.GLLinePlotItem):
                items_to_keep.add(grid_line)

        #clear old model
        for item in self.gl_view.items[:]:
            if item not in items_to_keep:
                self.gl_view.removeItem(item)

        #model
        angles = [slider.value() for slider in self.motor_sliders]
        angles[2] -= 90
        angles[5] += 90
        create_rz_joint(self.gl_view, x=0,                                                                                                                                                                       y=0,                                                                                                                                                                       z=5,                                                                                                                                                                                                        sr=angles[0], h=lenths[0])
        create_rx_joint(self.gl_view, x=0,                                                                                                                                                                       y=0,                                                                                                                                                                       z=5+lenths[0],                                                                                                                          dx=0,                                                 dz=angles[0], sr=angles[1], h=lenths[1])
        create_rx_joint(self.gl_view, x=0,                                                                                                                                                                       y=0,                                                                                                                                                                       z=5+lenths[0]+lenths[1],                                                                                                                dx=angles[1],                                         dz=angles[0], sr=angles[2], h=lenths[2])
        create_rz_joint(self.gl_view, x=lenths[2]*np.sin((angles[0])*np.pi/180)*np.sin((angles[1])*np.pi/180),                                                                                                   y=-lenths[2]*np.cos((angles[0])*np.pi/180)*np.sin((angles[1])*np.pi/180),                                                                                                   z=5+lenths[0]+lenths[1]+lenths[2]*np.cos((angles[1])*np.pi/180),                                                                       dx=angles[1]+angles[2],                               dz=angles[0], sr=angles[3], h=lenths[3])
        create_rx_joint(self.gl_view, x=lenths[2]*np.sin((angles[0])*np.pi/180)*np.sin((angles[1])*np.pi/180)+lenths[3]*np.sin(angles[0]*np.pi/180)*np.sin(angles[1]*np.pi/180+angles[2]*np.pi/180),             y=-lenths[2]*np.cos((angles[0])*np.pi/180)*np.sin((angles[1])*np.pi/180)-lenths[3]*np.cos(angles[0]*np.pi/180)*np.sin(angles[1]*np.pi/180+angles[2]*np.pi/180),             z=5+lenths[0]+lenths[1]+lenths[2]*np.cos((angles[1])*np.pi/180)+lenths[3]*np.cos(angles[1]*np.pi/180+angles[2]*np.pi/180),             dx=angles[1]+angles[2], dy1=angles[3],                dz=angles[0], sr=angles[4], h=lenths[4])
        create_rz_joint(self.gl_view, x=lenths[2]*np.sin((angles[0])*np.pi/180)*np.sin((angles[1])*np.pi/180)+(lenths[3]+lenths[4])*np.sin(angles[0]*np.pi/180)*np.sin(angles[1]*np.pi/180+angles[2]*np.pi/180), y=-lenths[2]*np.cos((angles[0])*np.pi/180)*np.sin((angles[1])*np.pi/180)-(lenths[3]+lenths[4])*np.cos(angles[0]*np.pi/180)*np.sin(angles[1]*np.pi/180+angles[2]*np.pi/180), z=5+lenths[0]+lenths[1]+lenths[2]*np.cos((angles[1])*np.pi/180)+(lenths[3]+lenths[4])*np.cos(angles[1]*np.pi/180+angles[2]*np.pi/180), dx=angles[1]+angles[2], dy1=angles[3], dy2=angles[4], dz=angles[0], sr=angles[5], h=lenths[5])



        #gipper 
        # Individual rotations
        r_dz = R.from_euler('z', angles[0], degrees=True)  # Base yaw
        r_dx = R.from_euler('x', angles[1] + angles[2], degrees=True)  # Shoulder + elbow pitch
        r_dy1 = R.from_euler('z', angles[3], degrees=True)  # Joint A (local Z)
        r_dy2 = R.from_euler('x', angles[4], degrees=True)  # Joint B (local X)

        # Combine them in correct order (right to left application)
        rot_to_gripper = r_dz * r_dx * r_dy1 * r_dy2


        # Start with the base position (up to Joint B)
        x_base = (
            lenths[2] * np.sin(np.radians(angles[0])) * np.sin(np.radians(angles[1])) +
            (lenths[3] + lenths[4]) * np.sin(np.radians(angles[0])) * np.sin(np.radians(angles[1] + angles[2]))
        )
        y_base = (
            -lenths[2] * np.cos(np.radians(angles[0])) * np.sin(np.radians(angles[1])) -
            (lenths[3] + lenths[4]) * np.cos(np.radians(angles[0])) * np.sin(np.radians(angles[1] + angles[2]))
        )
        z_base = (
            5 + lenths[0] + lenths[1] +
            lenths[2] * np.cos(np.radians(angles[1])) +
            (lenths[3] + lenths[4]) * np.cos(np.radians(angles[1] + angles[2]))
        )

        # Vector pointing from Joint B to Gripper (i.e., h along local Z)
        gripper_offset = np.array([0, 0, lenths[5]])
        offset_global = rot_to_gripper.apply(gripper_offset)
        offset = 0.375

        # Final position of gripper base
        x = x_base + offset_global[0] - offset*offset_global[0]
        y = y_base + offset_global[1] - offset*offset_global[1]
        z = z_base + offset_global[2] - offset*offset_global[2]

        create_gripper_joint(view=self.gl_view, x=x, y=y, z=z, dx=angles[1] + angles[2], dy1=angles[3], dy2=angles[4], dy3=angles[5], dz=angles[0], sr=self.gripper_slider.value(), h=lenths[6])
    
        create_end_effector(self.gl_view, float(self.ee_x_input.text()), float(self.ee_y_input.text()), float(self.ee_z_input.text()), float(self.ee_dx_input.text()), float(self.ee_dz_input.text()), 3)

        x = float(self.ee_x_input.text())
        y = float(self.ee_y_input.text())
        z = float(self.ee_z_input.text())
        dx = float(self.ee_dx_input.text())
        dz = float(self.ee_dz_input.text())

        create_end_effector(
            self.gl_view,
            x - (lenths[5] + lenths[6]-5) * np.sin(np.radians(dz)) * np.cos(np.radians(dx)),
            y - (lenths[5] + lenths[6]-5) * np.cos(np.radians(dz)) * np.cos(np.radians(dx)),
            z - (lenths[5] + lenths[6]-5) * np.sin(np.radians(dx)),
            dx, dz, 1.5
        )

    def send_to_robot(self):
        motor_positions = [slider.value() for slider in self.motor_sliders]

        motor_positions[0] = -motor_positions[0]
        motor_positions[1] = -motor_positions[1]
        motor_positions[2] = -motor_positions[2]
        motor_positions[4] = -motor_positions[4]

        B = motor_positions[4] / 2 * invert_direction[4]
        C = motor_positions[5] / 2 * invert_direction[5]
        motor_positions[4] = B-C
        motor_positions[5] = B+C


        speed = self.get_speed()
        robot_port = "COM3"
        bus = can.interface.Bus(interface="slcan", channel=robot_port, bitrate=500000)

        for axis_id, position in enumerate(motor_positions, start=1):
            gear_ratio = gear_ratios[axis_id - 1]
            invert_dir = invert_direction[axis_id - 1]
            if axis_id < 5:
                can_message = convert_to_can_message(axis_id, speed, position*invert_dir, gear_ratio, True)
            else:
                can_message = convert_to_can_message(axis_id, speed, position, gear_ratio, False)
            crc = calculate_crc([int(can_message[i: i + 2], 16) for i in range(0, len(can_message), 2)])
            can_message_with_crc = can_message + format(crc, "02X")
            send_can_message(bus, can_message_with_crc)

        bus.shutdown()

    def update_end_effector_textbox(self):
          # This will be called whenever the X, Y, or Z textbox is changed
            x = float(self.ee_x_input.text())
            y = float(self.ee_y_input.text())
            z = float(self.ee_z_input.text())
            dx = float(self.ee_dx_input.text())
            dz = float(self.ee_dz_input.text())
            self.run_IK(x, y, z, dx=dx, dz=dz)
            
            self.update_visualization()


    def home_motor(self):
        for i in range(6):
            self.motor_sliders[i].setValue(0)
        self.update_visualization()

    def go_to_zero(self):
        for i in range(6):
            self.motor_sliders[i].setValue(0)
        self.update_visualization()

    def reset_all(self):
        for i in range(6):
            self.motor_sliders[i].setValue(0)
        self.update_visualization()

app = QApplication(sys.argv)
window = RobotControlApp()
window.show()
sys.exit(app.exec())