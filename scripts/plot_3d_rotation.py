import os
import pandas as pd
import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation as R

# path to the IMU data CSV file
imu_data_path = '/home/let36/capstone/data/fast_15_strokes.csv'
# import the data to a pandas dataframe
T = pd.read_csv(imu_data_path)
# keep only the rotation data and remove acceleration data
T_rot = T.loc[T['data_type'] == 1, ['time_us', 'value_1', 'value_2', 'value_3', 'value_4']].copy()
# remove rows with NaN values in the rotation data
T_rot = T_rot.dropna()
# subtract all timestamps by the first timestamp to start from time zero
start_time_rot = T_rot['time_us'].iloc[0]
T_rot['time_us'] = T_rot['time_us'] - start_time_rot
# convert from microseconds to seconds
time_s_rot = T_rot['time_us'].values / 1e6
# MATLAB uses [w, x, y, z]
# Scipy uses [x, y, z, w]
# we have to rearrange our values to match scipy's format
quat_array = T_rot[['value_2', 'value_3', 'value_4', 'value_1']].values.copy()
# Create a Rotation object from the quaternion array
rotations = R.from_quat(quat_array)
# path to the paddle's 3D model
paddle_model_path = "/home/let36/capstone/3d_models/canoe_paddle.obj"
# path to the output folder for the videos
output_folder = "/home/let36/capstone/scripts/outputs"
# if folder doesn't exist, create it
os.makedirs(output_folder, exist_ok=True)
# we want to create 5 videos with different views around the paddle
views = [[0,0,-1],[0,-1,0],[0,0,1],[0,1,0],[-1,0,0]] # camera positions for the 5 views (back, right, front, left, top)
up = [[-1,0,0],[-1,0,0],[-1,0,0],[-1,0,0],[0,0,1]] # up direction for the camera for each view (back, right, front, left, top)
for j in range(len(views)):
    # name the video based on the original IMU data file name and the view number
    video_name = os.path.splitext(imu_data_path.split('/')[-1])[0] + f"_view{j+1}.mp4"
    # create the full path to the output video
    output_video_path = os.path.join(output_folder, video_name)
    # Read the model's 3D model using pyvista
    mesh = pv.read(paddle_model_path)
    # scale it down to match the real paddle size (the model is 112.5 times larger than the real paddle)
    mesh.scale(1/112.5, point=mesh.center, inplace=True)
    # translate the model so that the location where we place the IMU on the real paddle is at the origin
    mesh.translate([-0.3, 0.0, 0.0], inplace=True)
    # rotate the model so that the paddle's starting orientation matches the IMU's starting orientation
    mesh.rotate_x(90, point=[0, 0, 0], inplace=True)
    mesh.rotate_z(180, point=[0, 0, 0], inplace=True)
    # save the original points of the mesh so that we can apply the rotations to them on each frame
    original_points = mesh.points.copy()
    # create a pyvista plotter and set it up for off-screen rendering to create a video
    pl = pv.Plotter(off_screen=True)
    # open a new video file to write the frames to
    pl.open_movie(output_video_path, framerate=100) # Framerate might need adjusting depending on sensor hz
    # add the paddle mesh to the plotter
    pl.add_mesh(mesh)
    # we calibrate the camera's up direction and position based on the first rotation to ensure the video starts with the correct orientation
    default_up = np.array(up[j]) # default up direction for the current view
    calibrated_up = rotations[0].apply(default_up) # apply the first rotation to the default up direction to get the calibrated up direction
    pl.camera.up = calibrated_up # set the camera's up direction to the calibrated up direction
    distance = 20 # distance of the camera from the origin
    default_position = distance * np.array(views[j]) # default camera position for the current view
    calibrated_position = rotations[0].apply(default_position) # apply the first rotation to the default camera position to get the calibrated camera position
    pl.camera.position = calibrated_position # set the camera's position to the calibrated position
    # set the camera's focal point to the center of the paddle mesh so that it points directly at the paddle
    pl.camera.focal_point = mesh.center
    # zoom in the camera to get a closer view of the paddle
    pl.camera.zoom(4)
    # note: at a regular camera distance and normal zoom, the paddle goes out of frame.
    # by placing the camera at a high distance (20) and then zooming in, it seems to fix this.
    # show the x, y, z axes for reference
    pl.add_axes()
    # iterate through every data point and apply the rotation to the original paddle mesh
    num_frames = len(time_s_rot) # number of frames equal the length of the rotation data (one fram for every rotation data point)
    for i in range(num_frames):
        # get the current rotation
        current_rot = rotations[i]\
        # apply the current rotation to the original points of the mesh and update the mesh points
        mesh.points = current_rot.apply(original_points)
        # add a text label showing the time in seconds for the current frame
        pl.add_text(f'Time: {time_s_rot[i]:.2f}s', name='time-label')
        # write the current frame to the video
        pl.write_frame()
    # close the video file
    pl.close()
    # print a message indicating the video is created
    print(f"Video saved to: {output_video_path}")