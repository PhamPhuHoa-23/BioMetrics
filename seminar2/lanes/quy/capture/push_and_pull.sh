#!/bin/zsh
# Push a built kernel once, wait for it to end, download its output.  zsh push_and_pull.sh {smoke|diag|arms}
K=~/miniconda3/envs/biometrics/bin/kaggle
B=~/working_space/.work/biometrics
S=nguyenlamphuquy/bm-quy-cap-$1
until $K datasets status nguyenlamphuquy/bm-quy-boxes 2>&1 | grep -qi ready; do sleep 10; done
$K kernels push -p $B/stage_cap_$1 2>&1 | tee $B/push_$1.log
grep -qi "successfully pushed" $B/push_$1.log || { echo "PUSH FAILED"; exit 1; }
sleep 60
while true; do
  st=$($K kernels status $S 2>&1)
  echo "$st" | grep -qE "COMPLETE|ERROR|CANCEL" && break
  sleep 60
done
echo "$st"
mkdir -p $B/out_cap_$1 && $K kernels output $S -p $B/out_cap_$1 > /dev/null 2>&1
ls $B/out_cap_$1
