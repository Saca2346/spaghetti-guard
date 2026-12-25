for s in 7 2026; do python3 train_quant.py mobilenetv2_035 60 $s > out/log_mbv2_s$s.txt 2>&1; done
for s in 42 7 2026; do python3 train_quant.py std_cnn 40 $s > out/log_std_s$s.txt 2>&1; done
echo ALLDONE >> out/run.log
