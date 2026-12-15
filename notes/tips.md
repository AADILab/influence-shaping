# tar

To compress
```
tar -cvzf archive_name.tar.gz file_or_directory
```
To extract
```
tar -xvzf archive_name.tar.gz
```
# ssh

To close a frozen ssh session

Press the following keys
1. Enter
2. ~ (tilde)
3. . (period)

To send a keep-alive to keep ssh from timing out
```
ssh -o ServerAliveInterval=60 myname@myhost.com
```

# rsync

rsync is a tool for copying files around in linux. It can be used to copy files across machines.


Example:
```
rsync redback redback_no_checkpoints -avr --exclude **pkl --dry-run
```

# squeue

```
squeue
```

List all jobs on the system's queue
```
squeue -u gonzaeve
```

List all of my jobs on the queue
```
squeue --Format=jobid,partition,name:50,state,timeused,timeleft,nodelist
```

List all jobs in the queue according to the specified format
```
squeue --Format=jobid,partition,name:50,state,timeused,timeleft,nodelist -u gonzaeve | grep \*\*australia\*\*
```

Search all jobs (up to 50 characters in the name) for jobs that match the given regex expression
```
squeue --Format=jobid,partition,name:50,state:20,timeused,timeleft,nodelist -u gonzaeve | grep RUNNING | wc -l
```

Tell me how many of my jobs are currently running
```
squeue --Format=jobid,partition,name:50,state:20,timeused,timeleft,nodelist -u gonzaeve | grep PENDING | wc -l
```

Tell me how many of my jobs are still pending
```
squeue -w cn-v-[1-8] --Format=jobid:10,partition:10,name:70,state:10,timeused:10,timeleft:12,nodelist:10
```