from pathlib import Path
from typing import Tuple

def fix_header(header: str) -> str:
    header = remove_trailing_underscores(header=header)
    header = fix_labels(header=header)
    return header

def extract_number(entry: str) -> int:
    items = entry.split('_')
    for item in items:
        if item.isdigit():
            return int(item)
    # Return -1 as an error code.
    return -1

def extract_rollout_and_agent_num(entry: str) -> Tuple[int, int]:
    # Technically not exactly the agent number
    # It is the rover or uav number
    # So it might be uav 2, but have a higher agent number accounting for rovers
    items = entry.split('_')
    agent = -1
    rollout = -1
    for prev_item, item in zip(items[:-1], items[1:]):
        if item.isdigit():
            if 'team' in prev_item or 'rollout' in prev_item:
                rollout = int(item)
            if 'rover' in prev_item or 'uav' in prev_item:
                agent = int(item)
    return rollout, agent

def fix_labels(header: str):
    num_rovers = count_rovers(header)
    num_uavs = count_uavs(header)
    num_agents = num_rovers + num_uavs

    count_agents = 0

    started_collapsed_team_entries = False
    finished_collapsed_team_entries = False

    # Ignore \n characters at the end
    entry_list = header[:-1].split(',')
    new_entry_list = []
    for entry in entry_list:
        new_entry = entry
        if started_collapsed_team_entries and not finished_collapsed_team_entries:
            num = extract_number(entry)
            if 'rover' in entry:
                new_entry = 'collapsed_rover_'+str(num)
            elif 'uav' in entry:
                new_entry = 'collapsed_uav_'+str(num)
            count_agents += 1
        if not finished_collapsed_team_entries and 'team' in entry:
            new_entry = 'collapsed_team_fitness'
            started_collapsed_team_entries = True
        if finished_collapsed_team_entries:
            if 'rover' in entry:
                rollout_num, agent_num = extract_rollout_and_agent_num(entry)
                new_entry = 'rollout_'+str(rollout_num)+'_rover_'+str(agent_num)
            elif 'uav' in entry:
                rollout_num, agent_num = extract_rollout_and_agent_num(entry)
                new_entry = 'rollout_'+str(rollout_num)+'_uav_'+str(agent_num)
            elif 'team' in entry:
                count_agents = 0
                num = extract_number(entry)
                new_entry = 'rollout_'+str(num)+'_team_fitness'
        if count_agents >= num_agents and not finished_collapsed_team_entries:
            finished_collapsed_team_entries = True
        new_entry_list.append(new_entry)
    # Add \n back in
    new_entry_list[-1] += '\n'
    return ','.join(new_entry_list)

def count_uavs(header: str):
    entry_list = header.split(',')
    num_uavs = 0
    for entry in entry_list:
        if 'uav' in entry:
            num_uavs += 1
        elif num_uavs > 0:
            break
    return num_uavs

def count_rovers(header: str):
    entry_list = header.split(',')
    num_rovers = 0
    for entry in entry_list:
        if 'rover' in entry:
            num_rovers += 1
        elif num_rovers > 0:
            break
    return num_rovers

def remove_trailing_underscores(header: str):
    # Split into a list (ignoring last two character because they are for a newline \n)
    entry_list = header[:-1].split(',')
    new_entry_list = []
    # Remove any trailing underscores
    for entry in entry_list:
        reverse_entry = list(reversed(entry))
        new_entry = ''
        found_trailing_underscores = False
        for char_ind, char in enumerate(reverse_entry):
            # Determine whether there are trailing underscores
            if char_ind == 0 and char == '_':
                found_trailing_underscores = True
            elif found_trailing_underscores and char != '_':
                found_trailing_underscores = False
            # If not, then add the character
            if not found_trailing_underscores:
                new_entry =  char + new_entry
        new_entry_list.append(new_entry)
    # Add back in newline
    new_entry_list[-1]+='\n'
    return ','.join(new_entry_list)

def fix_csv(csv_dir: Path, out_dir: Path):
    """Make a set of common fixes to old fitness.csv files

    1) Fix header
    2) Insert missing commas between floating point entries

    For commas,
    You know a comma is missing if there are two '.' characters in one floating point number
    So...
    Split the line into a list seperated by commas
    Go into each element. Check if it is correct or needs fixing
    Add either the element itself or the fixed element to a new list
    This new list will be what we write out to the new csv
    """

    with open(csv_dir, 'r') as file:
        # List of strings. Each string is a line in the file
        lines = file.readlines()

    new_lines = []
    for i, line in enumerate(lines):
        # First line is the header. Use helper functon for header.
        if i == 0:
            new_lines.append(fix_header(header=line))
        # Otherwise get to work
        else:
            # Check if the final character in the line is a \n by itself
            if line[-2:] == ',\n':
                # Get rid of that comma
                line = line[:-2]+'\n'

            new_line_list = []
            list_line = line.split(',')
            for num in list_line:
                # If this number has an appropriate amount of
                # '.' characters, leave it.
                if num.count('.') <= 1:
                    new_line_list.append(num)
                # Otherwise, there are too many '.' characters. Fix it.
                else:
                    dot_inds = [i for i, c in enumerate(num) if c == '.']
                    second_ind = dot_inds[1]
                    new_nums = [num[:second_ind-1], num[second_ind-1:]]
                    new_line_list+=new_nums
            new_line = ','.join(new_line_list)
            new_lines.append(new_line)

    # Write it all out
    with open(out_dir, 'w') as file:
        for new_line in new_lines:
            file.write(new_line)