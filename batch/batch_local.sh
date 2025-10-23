CODE_DIR=code
CONFIG_DIR=configs

# Clean results repo and wandb
# ./clean.sh 

FROM=0
TO=0

for i in $(seq $FROM $TO)
do
    echo "Running experiment $i"

    ## SHALLOW
    python ${CODE_DIR}/main.py \
           @${CONFIG_DIR}/exp.txt \
           @${CONFIG_DIR}/net.txt \
           --dataset '../../wl_data/swf/CEA-Curie-2011-2.1-cln.swf' \
           --exp_index $i \
           --save --render \
           --results_path "./results/exp/" \
           -vvv

     echo "Experiment $i done."
done
