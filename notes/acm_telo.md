# Configurations
## 1 rover, 4 drones, and 4 POIs
python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/41_4uavhallway/D-Indirect-Timestep/trial_0/gen_0/test/team_0_joint_traj.csv --output outfigs/2025_10_17/alpha/41_4uavhallway/D-Indirect-Timestep/trial_0/gen_0/test/team_0_join_traj_edit.svg --num-steps 0 --use-image --dpi 1000 --yticks 0 20 --xticks 0 20 40 60 80 --xlabel "X Position" --ylabel "Y Position" --figsize 6 2 --axes-position 0.1 0.25 0.85 0.7

## 2 rovers, 8 drones, and 8 POIs
python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/43_4uavhallway_times_2uavs/D-Indirect-Timestep/trial_0/gen_0/test/team_0_joint_traj.csv --output outfigs/2025_10_17/alpha/43_4uavhallway_times_2uavs/D-Indirect-Timestep/trial_0/gen_0/test/team_0_join_traj_edit.svg --num-steps 0 --xticks 0 20 40 60 80 --yticks 0 40 --ylabel "Y Position" --xlabel "X Position" --figsize 6 3.5 --axes-position 0.1 0.25 0.85 0.7

# Joint Trajectories
## 1 rover, 1 drone, 1 POI. Joint Trajectory. Generation 0
python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/36_fix_sweep/1x1/D-Indirect-Timestep/trial_48/gen_0/test/team_0_joint_traj.csv --use-image --no-grid --dpi 1000 --num-steps 16 --xlim 10 30 --ylim 5 35 --yticks 5 35 --xticks 10 30 --xlabel "X Position" --ylabel "Y Position" --fig 3 4 --axes-position 0.2 0.15 0.8 0.8 --output outfigs/2025_10_17/alpha/36_fix_sweep/1x1/D-Indirect-Timestep/trial_48/gen_0/test/team_0_joint_traj_manual.svg

python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/36_fix_sweep/1x1/D-Indirect-Timestep/trial_48/gen_0/test/team_0_joint_traj.csv --use-image --dpi 1000 --num-steps 16 --xlim 10 30 --ylim 5 30 --yticks 5 10 15 20 25 30 --xticks 10 15 20 25 30 --xlabel "X Position" --ylabel "Y Position" --fig 2 3 --axes-position 0.3 0.15 0.65 0.8 --output outfigs/2025_10_17/alpha/36_fix_sweep/1x1/D-Indirect-Timestep/trial_48/gen_0/test/team_0_joint_traj_manual_2.svg

## 1 rover, 1 drone, 1 POI. Joint Trajectory. Generation 1000
python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/36_fix_sweep/1x1/D-Indirect-Timestep/trial_48/gen_1000/test/team_0_joint_traj.csv --use-image --no-grid --dpi 1000 --xlim 10 30 --ylim 5 35 --yticks 5 35 --xticks 10 30 --xlabel "X Position" --ylabel "Y Position" --fig 3 4 --axes-position 0.2 0.15 0.8 0.8 --num-steps 35 --output outfigs/2025_10_17/alpha/36_fix_sweep/1x1/D-Indirect-Timestep/trial_48/gen_1000/test/team_0_joint_traj_manual.svg

python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/36_fix_sweep/1x1/D-Indirect-Timestep/trial_48/gen_0/test/team_0_joint_traj.csv --use-image --dpi 1000 --num-steps 16 --xlim 10 30 --ylim 5 35 --yticks 5 10 15 20 25 30 35 --xticks 10 15 20 25 30 --xlabel "X Position" --ylabel "Y Position" --fig 3 4 --axes-position 0.2 0.15 0.8 0.8 --output outfigs/2025_10_17/alpha/36_fix_sweep/1x1/D-Indirect-Timestep/trial_48/gen_0/test/team_0_joint_traj_manual_2.svg

## 4 rovers, 4 drones, 4 POIs. Joint Trajectory. Generation 1000
python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/36_fix_sweep/2x2/D-Indirect-Timestep/trial_0/gen_1000/test/team_0_joint_traj.csv --use-image --no-grid --dpi 1000 --xlabel "X Position" --ylabel "Y Position" --fig 4 4 --num-steps 35 --output outfigs/2025_10_17/alpha/36_fix_sweep/2x2/D-Indirect-Timestep/trial_0/gen_1000/test/team_0_joint_traj_manual.svg

## 16 rovers, 16 drones, 16 POIs. Joint Trajectory. Generation 1000
python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/36_fix_sweep/4x4/D-Indirect-Timestep/trial_44/gen_1000/test/team_0_joint_traj.csv --xlim 50 150 --ylim 0 100 --xlabel "X Position" --ylabel "Y Position" --no-grid --xticks 50 150 --yticks 0 100 --dpi 1000 --use-image --fig 4 4 --axes-position 0.2 0.15 0.75 0.75 --output outfigs/2025_10_17/alpha/36_fix_sweep/4x4/D-Indirect-Timestep/trial_44/gen_1000/test/team_0_joint_traj.svg

python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/36_fix_sweep/4x4/D-Indirect-Timestep/trial_44/gen_1000/test/team_0_joint_traj.csv --xlim 50 150 --ylim 0 100 --xlabel "X Position" --ylabel "Y Position" --xticks 50 75 100 125 150 --yticks 0 25 50 75 100 --dpi 1000 --use-image --fig 4 4 --axes-position 0.2 0.15 0.75 0.75 --output outfigs/2025_10_17/alpha/36_fix_sweep/4x4/D-Indirect-Timestep/trial_44/gen_1000/test/team_0_joint_traj_2.svg

## 1 rover, 4 drones, 4 POIs. Joint Trajectory. Generation 5000
python tools/plot/single_joint_trajectory.py results/2025_10_17/alpha/41_4uavhallway/D-Indirect-Timestep/trial_2/gen_5000/test/team_0_joint_traj.csv --output outfigs/2025_10_17/alpha/41_4uavhallway/D-Indirect-Timestep/trial_2/gen_5000/test/team_0_joint_traj_edit.svg --use-image --dpi 1000 --yticks 0 20 --xticks 0 20 40 60 80 --xlabel "X Position" --ylabel "Y Position" --figsize 6 2 --axes-position 0.1 0.25 0.85 0.7 --xlim -1 81 --ylim
-1 21