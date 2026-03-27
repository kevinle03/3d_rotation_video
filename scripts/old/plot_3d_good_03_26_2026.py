import os
import pandas as pd
import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from scipy.integrate import cumulative_trapezoid

# Read the raw data
imu_data_path = '/home/let36/capstone/data/new.csv'
T = pd.read_csv(imu_data_path)

# Separate the acceleration data
T_acc = T.loc[T['data_type'] == 0, ['time_us', 'value_1', 'value_2', 'value_3']].copy()
T_acc = T_acc.dropna()

# Separate the rotation data
T_rot = T.loc[T['data_type'] == 1, ['time_us', 'value_1', 'value_2', 'value_3', 'value_4']].copy()
T_rot = T_rot.dropna()

# Clean and pre-process the data (Shift by start_time_acc as in MATLAB)
start_time_acc = T_acc['time_us'].iloc[0]
T_acc['time_us'] = T_acc['time_us'] - start_time_acc
T_rot['time_us'] = T_rot['time_us'] - start_time_acc

# 1. Filter T_acc to keep only rows within the time bounds of T_rot
timeMin = T_rot['time_us'].min()
timeMax = T_rot['time_us'].max()
T_acc_filtered = T_acc[(T_acc['time_us'] >= timeMin) & (T_acc['time_us'] <= timeMax)].copy()

# 2. Quaternion Interpolation (SLERP)
time_s_rot = T_rot['time_us'].values / 1e6
time_s_acc = T_acc_filtered['time_us'].values / 1e6

# MATLAB uses [w, x, y, z] -> [v1, v2, v3, v4]
# Scipy uses [x, y, z, w] -> [v2, v3, v4, v1]
quat_array = (T_rot[['value_2', 'value_3', 'value_4', 'value_1']]*np.array([1, 1, 1, 1])).values.copy()
rotations = R.from_quat(quat_array)

# Create Spherical Linear Interpolator and interpolate at acc timestamps
slerp = Slerp(time_s_rot, rotations)
interp_rotations = slerp(time_s_acc)

# 3. Get global acceleration
acc_local = T_acc_filtered[['value_1', 'value_2', 'value_3']].values.copy()
# Scipy's .apply() handles the local-to-global rotation (equivalent to MATLAB's quatrotate(quatconj(q), v))
acc_vec = interp_rotations.apply(acc_local)

# 4. Integrate to get velocity and position
# cumulative_trapezoid is the Python equivalent to MATLAB's cumtrapz
vel_vec = cumulative_trapezoid(acc_vec, time_s_acc, axis=0, initial=0)
pos_vec = cumulative_trapezoid(vel_vec, time_s_acc, axis=0, initial=0)

# --- 3D Animation Setup ---

# Paddle 3D model path
paddle_model_path = "/home/let36/capstone/3d_models/canoe_paddle.obj"
output_folder = "/home/let36/capstone/scripts/outputs"
os.makedirs(output_folder, exist_ok=True)
views = [[0,0,-1],[0,1,0],[0,0,1],[0,-1,0],[-1,0,0]]
up = [[-1,0,0],[-1,0,0],[-1,0,0],[-1,0,0],[0,0,1]]
for j in range(len(views)):
    video_name = os.path.splitext(imu_data_path.split('/')[-1])[0] + f"_view{j+1}.mp4"
    output_video_path = os.path.join(output_folder, video_name)

    # Read the 3D model using pyvista
    mesh = pv.read(paddle_model_path)
    mesh.scale(1/112.5, point=mesh.center, inplace=True)
    mesh.translate([-0.3, 0.0, 0.0], inplace=True)
    mesh.rotate_x(90, point=[0, 0, 0], inplace=True)
    mesh.rotate_z(180, point=[0, 0, 0], inplace=True)
    original_points = mesh.points.copy()

    # initial_rotation = rotations[0].inv()
    # original_points = initial_rotation.apply(original_points)

    # pivot_point = np.array([0.4, 0, 0])
    # original_points -= pivot_point

    pl = pv.Plotter(off_screen=True)
    pl.open_movie(output_video_path, framerate=100) # Framerate might need adjusting depending on sensor hz
    pl.add_mesh(mesh)
    pl.show(auto_close=False)

    # # Print the min/max X, Y, and Z coordinates
    # print(f"Mesh Bounds: {mesh.bounds}")
    # # Print the geometric center of the paddle
    # print(f"Mesh Center: {mesh.center}")

    # # Create a large horizontal plane for the water
    # # Adjust 'center' Z-coordinate to match your desired "water level"
    # default_center = np.array([0.9732440000000004, 0, 0])
    # calibrated_center = interp_rotations[0].apply(default_center)
    # default_direction = np.array([1, 0, 0])
    # calibrated_direction = interp_rotations[0].apply(default_direction)
    # water_level = 0.0  
    # water_surface = pv.Plane(
    #     center=calibrated_center,
    #     direction=calibrated_direction, # Normal vector (pointing up)
    #     i_size=5, # Width of the water surface
    #     j_size=5,  # Length of the water surface
    #     i_resolution=100,
    #     j_resolution=100
    # )
    # # Add the water to the plotter
    # pl.add_mesh(
    #     water_surface, 
    #     color="cyan", 
    #     opacity=0.8, 
    #     show_edges=False,
    #     specular=1.0,      # Adds "shininess" from light sources
    #     specular_power=50, # Sharpness of the highlights
    #     pbr=True,          # Enables Physically Based Rendering (requires PyVista 0.32+)
    #     metallic=0.2,      # Slight metallic hint for reflections
    #     roughness=0.1,     # Low roughness = glass-like/water-like 
    #     name="water"
    # )
    # x = water_surface.points[:, 0]
    # y = water_surface.points[:, 1]
    # z_noise = 0.1 * np.sin(0.5 * x) + 0.1 * np.cos(0.5 * y)
    # water_surface.points[:, 2] += z_noise
    # pl.add_mesh(
    #     water_surface, 
    #     color="dodgerblue", 
    #     opacity=0.6, 
    #     specular=1.0,      # Adds "shininess" from light sources
    #     specular_power=50, # Sharpness of the highlights
    #     pbr=True,          # Enables Physically Based Rendering (requires PyVista 0.32+)
    #     metallic=0.2,      # Slight metallic hint for reflections
    #     roughness=0.1,     # Low roughness = glass-like/water-like
    #     name="water"
    # )

    default_up = np.array(up[j])
    calibrated_up = interp_rotations[0].apply(default_up)
    pl.camera.up = calibrated_up
    distance = 10
    default_position = distance * np.array(views[j])
    calibrated_position = interp_rotations[0].apply(default_position)
    pl.camera.position = calibrated_position

    # pl.camera.focal_point = (0, 0, 0)
    pl.camera.focal_point = mesh.center
    pl.camera.zoom(2)

    # smoothing = 0  # Lower = smoother/slower, Higher = snappier
    # camera_offset = np.array([-10, 10, 10]) # Distance from the paddle
    # curr_cam_pos = np.array(pl.camera.position)
    # curr_focal_pt = np.array(pl.camera.focal_point)

    pl.add_axes()

    # pl.write_frame()
    # Update scalars/positions on each frame
    num_frames = len(time_s_acc)
    for i in range(num_frames):
        # current_rot = interp_rotations[i]
        current_rot = rotations[i]
        current_pos = pos_vec[i]
        
        # current_rot = R.from_quat(np.array([0,0,0.707,0.707]))

        # Apply rotation, then translation
        mesh.points = current_rot.apply(original_points) #+ current_pos
        
        pl.add_text(f'Time: {time_s_acc[i]:.2f}s', name='time-label')

        # target_focal_pt = mesh.center
        # target_cam_pos = target_focal_pt + current_rot.apply(camera_offset)

        # # LERP: Move a small percentage toward the target
        # curr_cam_pos = curr_cam_pos + smoothing * (target_cam_pos - curr_cam_pos)
        # curr_focal_pt = curr_focal_pt + smoothing * (target_focal_pt - curr_focal_pt)

        # # Apply to PyVista camera
        # pl.camera.position = curr_cam_pos
        # pl.camera.focal_point = curr_focal_pt

        # water_surface.points = pv.Plane(
        #     center=(mesh.center[0], mesh.center[1], water_level),
        #     direction=(1, 0, 0),
        #     i_size=50, 
        #     j_size=50).points

        # time_offset = time_s_acc[i]
        # # Shift the wave pattern based on time
        # water_surface.points[:, 2] = z_noise * np.sin(time_offset)

        pl.write_frame()

    pl.close()
    print(f"Video saved to: {output_video_path}")