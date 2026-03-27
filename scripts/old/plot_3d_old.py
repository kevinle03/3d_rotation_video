import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pyvista as pv
import pandas as pd

# read the raw data
T = pd.read_csv('/home/let36/capstone/data/slow_fast_slow_fast_5each.csv')

# separate the acceleration data
# .loc[] is used to filter rows and select specific columns simultaneously
T_acc = T.loc[T['data_type'] == 0, ['time_us', 'value_1', 'value_2', 'value_3']].copy()
T_acc = T_acc.dropna() # in case we have NaN values

# separate the rotation data
T_rot = T.loc[T['data_type'] == 1, ['time_us', 'value_1', 'value_2', 'value_3', 'value_4']].copy()
T_rot = T_rot.dropna() # in case we have NaN values

# clean and pre-process the data
# .iloc[0] extracts the single value at the 0th index (first row) of the column
start_time = T['time_us'].iloc[0]

# shift so that the first row has time 0
T_acc['time_us'] = T_acc['time_us'] - start_time
T_rot['time_us'] = T_rot['time_us'] - start_time

# paddle 3d model path
paddle_model_path = "/home/let36/capstone/3d_models/canoe_paddle.obj"
# where to save output video
output_folder = "/home/let36/capstone/scripts/outputs"
output_video_path = os.path.join(output_folder, "3d_video.mp4")

# Create the output folder if it doesn't already exist
os.makedirs(output_folder, exist_ok=True)

# read the 3d model using pyvista
mesh = pv.read(paddle_model_path)

# We will apply translations relative to this starting position.
original_points = mesh.points.copy()

pl = pv.Plotter(off_screen=True)
# Open a movie file
pl.open_movie(output_video_path, framerate=100)

# Add initial mesh
pl.add_mesh(mesh)

pl.show(auto_close=False)  # only necessary for an off-screen movie

# Run through each frame
pl.write_frame()  # write initial data

# Update scalars on each frame
for i in range(1000):
    mesh.points = original_points + i/10
    pl.add_text(f'Iteration: {i}', name='time-label')
    pl.write_frame()  # Write this frame

# Be sure to close the plotter when finished
pl.close()

print(f"Video saved to: {output_video_path}")