#!/bin/bash
# Re-queue every job in jobs_v1.txt + jobs_cologne.txt whose run has not finished (run.json with rc 0).
cd /home/claude/trace
ATT=(Genuine ConstPos ConstPosOffset RandomPos RandomPosOffset ConstSpeed ConstSpeedOffset RandomSpeed RandomSpeedOffset EventualStop Disruptive DataReplay StaleMessages DoS DoSRandom DoSDisruptive GridSybil DataReplaySybil DoSRandomSybil DoSDisruptiveSybil)
: > tools/jobs_todo.txt
cat tools/jobs_v1.txt tools/jobs_cologne.txt | while read city a seed _ start _ dur; do
  d=runs/$city/${ATT[$a]}_${start}_${dur}_s${seed}
  if [ -f $d/run.json ] && grep -q '"rc": 0' $d/run.json; then continue; fi
  rm -rf $d
  echo "$city $a $seed --start $start --dur $dur" >> tools/jobs_todo.txt
done
wc -l < tools/jobs_todo.txt
setsid nohup sh -c "cat tools/jobs_todo.txt | xargs -P ${1:-4} -L 1 sh -c 'python3 -I /home/claude/trace/tools/run_one.py \$0 \"\$@\" >> /home/claude/trace/logs/batch_resume.jsonl 2>&1'" > logs/batch_resume.out 2>&1 < /dev/null &
